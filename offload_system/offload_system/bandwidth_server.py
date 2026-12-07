#!/usr/bin/env python3

import copy
import os
import sys
import threading
import time
from typing import Tuple

import rclpy
from rclpy.node import Node
import torch

NEUR_UTILS_PATH = "/home/ubuntu/Program/distributed_offload_ws/src/neur_utils"
MODEL_PATH = "/home/ubuntu/Program/distributed_offload_ws/src/neur_utils/models/alexnet-catvsdog_flatten.pth"

DEFAULT_NODE_ID = "orin_1"
DEFAULT_SERVER_IP = "192.168.1.100"
DEFAULT_BANDWIDTH_PORT = 9922
COMPLETED_TASK_TTL_SEC = 300.0
RESERVATION_TIMEOUT_SEC = 20.0

if NEUR_UTILS_PATH not in sys.path:
    sys.path.insert(0, NEUR_UTILS_PATH)

from net import net_utils
from utils.inference_utils import get_dnn_model
from deployment import neuron_surgeon_deployment

from offload_interfaces.msg import QueueUpdate, ServerStatus

from .tegrastats_parser import TegrastatsParser


def get_bandwidth(conn):
    _, latency = net_utils.get_data(conn)
    data_size = 618775
    bandwidth = (data_size / 1024 / 1024) / (latency / 1000)
    return bandwidth


class BandwidthServer(Node):
    def __init__(self):
        super().__init__('bandwidth_server')

        self.declare_parameter('node_id', DEFAULT_NODE_ID)
        self.declare_parameter('server_ip', DEFAULT_SERVER_IP)
        self.declare_parameter('bandwidth_port', DEFAULT_BANDWIDTH_PORT)
        self.declare_parameter('max_active_tasks', 1)
        self.declare_parameter('max_pending_reservations', 10)

        self.node_id = self.get_parameter('node_id').get_parameter_value().string_value
        self.server_ip = self.get_parameter('server_ip').get_parameter_value().string_value
        self.bandwidth_port = self.get_parameter('bandwidth_port').get_parameter_value().integer_value
        self.max_active_tasks = self.get_parameter('max_active_tasks').get_parameter_value().integer_value
        self.max_pending_reservations = self.get_parameter(
            'max_pending_reservations').get_parameter_value().integer_value

        self.model_type = "alex_net2"
        self.partition_model = get_dnn_model(self.model_type)
        self.partition_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        self.partition_model.eval()

        self.tegra_parser = TegrastatsParser(use_sudo=True)

        self.queue_len = 0
        self.active_tasks = 0
        self.total_completed = 0
        self.pending_task_ids = set()
        self.active_task_ids = set()
        self.completed_task_ids = {}
        self.pending_reservation_times = {}
        self.lock = threading.Lock()

        self.status_pub = self.create_publisher(ServerStatus, '/server_status', 10)

        queue_update_topic = f'/queue_update/{self.node_id}'
        self.queue_update_sub = self.create_subscription(
            QueueUpdate, queue_update_topic, self.on_queue_update, 10
        )

        self.socket_server = net_utils.get_socket_server(self.server_ip, self.bandwidth_port)
        self.socket_server.settimeout(0.2)
        self.timer = self.create_timer(0.3, self.timer_callback)
        self.status_timer = self.create_timer(5.0, self.periodic_status_update)
        self.reservation_cleanup_timer = self.create_timer(1.0, self.cleanup_expired_reservations)

        self.publish_status("startup")

        self.get_logger().info('=' * 60)
        self.get_logger().info(f'bandwidth_server [{self.node_id}] started')
        self.get_logger().info(f'  - listen: {self.server_ip}:{self.bandwidth_port}')
        self.get_logger().info(f'  - model: {self.model_type}')
        self.get_logger().info(
            f'  - limits: max_active_tasks={self.max_active_tasks}, '
            f'max_pending_reservations={self.max_pending_reservations}'
        )
        self.get_logger().info(f'  - queue topic: {queue_update_topic}')
        self.get_logger().info('=' * 60)

    def cleanup_completed_tasks(self, now: float):
        self.completed_task_ids = {
            task_id: finished_at
            for task_id, finished_at in self.completed_task_ids.items()
            if (now - finished_at) <= COMPLETED_TASK_TTL_SEC
        }

    def on_queue_update(self, msg: QueueUpdate):
        with self.lock:
            now = time.time()
            self.cleanup_completed_tasks(now)

            task_id = str(msg.task_id).strip()
            if task_id:
                self.apply_precise_queue_update(msg.event_type, task_id, now)
            else:
                self.queue_len += msg.delta_queue
                self.active_tasks += msg.delta_active
                self.total_completed += msg.delta_completed
                self.queue_len = max(0, self.queue_len)
                self.active_tasks = max(0, self.active_tasks)

        self.get_logger().debug(
            f'queue_update [{msg.event_type}] task={msg.task_id or "-"}: '
            f'pending={self.queue_len}, active={self.active_tasks}'
        )
        self.publish_status(msg.event_type)

    def apply_precise_queue_update(self, event_type: str, task_id: str, now: float):
        if event_type == 'task_assigned':
            if task_id in self.completed_task_ids:
                self.get_logger().debug(f'ignore late task_assigned for completed task: {task_id}')
            else:
                self.pending_task_ids.add(task_id)
                self.pending_reservation_times[task_id] = now
        elif event_type == 'task_start':
            if task_id in self.completed_task_ids:
                self.get_logger().debug(f'ignore late task_start for completed task: {task_id}')
            else:
                self.pending_task_ids.discard(task_id)
                self.active_task_ids.add(task_id)
                self.pending_reservation_times.pop(task_id, None)
        elif event_type in ('task_end', 'reservation_timeout'):
            already_completed = task_id in self.completed_task_ids
            self.pending_task_ids.discard(task_id)
            self.active_task_ids.discard(task_id)
            self.pending_reservation_times.pop(task_id, None)
            if event_type == 'task_end' and not already_completed:
                self.total_completed += 1
            if event_type == 'task_end':
                self.completed_task_ids[task_id] = now

        self.queue_len = len(self.pending_task_ids)
        self.active_tasks = len(self.active_task_ids)

    def can_accept_reservation(self, task_id: str) -> Tuple[bool, str]:
        if not task_id:
            return False, 'invalid_request'
        if task_id in self.completed_task_ids:
            return False, 'duplicate_completed'
        if task_id in self.pending_task_ids or task_id in self.active_task_ids:
            return False, 'duplicate_pending'
        if len(self.active_task_ids) > self.max_active_tasks:
            return False, 'active_overflow'
        if len(self.pending_task_ids) >= self.max_pending_reservations:
            return False, 'pending_full'
        return True, ''

    def register_reservation(self, task_id: str, now: float):
        self.pending_task_ids.add(task_id)
        self.pending_reservation_times[task_id] = now
        self.queue_len = len(self.pending_task_ids)
        self.active_tasks = len(self.active_task_ids)

    def cleanup_expired_reservations(self):
        now = time.time()
        expired_task_ids = []
        with self.lock:
            for task_id, reserved_at in list(self.pending_reservation_times.items()):
                if (now - reserved_at) > RESERVATION_TIMEOUT_SEC:
                    expired_task_ids.append(task_id)
                    self.pending_task_ids.discard(task_id)
                    self.pending_reservation_times.pop(task_id, None)
            self.queue_len = len(self.pending_task_ids)
            self.active_tasks = len(self.active_task_ids)

        if expired_task_ids:
            self.get_logger().warn(
                f'reservation timeout on [{self.node_id}]: {len(expired_task_ids)} task(s)'
            )
            self.publish_status("reservation_timeout")

    def timer_callback(self):
        conn = None

        try:
            try:
                conn, client = self.socket_server.accept()
            except Exception:
                return

            self.get_logger().info(f'client connected: {client}')
            reservation_request = net_utils.get_short_data(conn)
            task_id = ''
            if isinstance(reservation_request, dict):
                task_id = str(reservation_request.get('task_id', '')).strip()

            accepted = False
            reject_reason = 'invalid_request'
            with self.lock:
                ok, reason = self.can_accept_reservation(task_id)
                if ok:
                    accepted = True
                    self.register_reservation(task_id, time.time())
                    reject_reason = ''
                else:
                    reject_reason = reason

            reply = {
                'accepted': accepted,
                'reason': reject_reason,
                'task_id': task_id,
                'server_id': self.node_id,
                'queue_len': int(self.queue_len),
                'active_tasks': int(self.active_tasks),
            }
            net_utils.send_short_data(conn, reply, "reservation reply", show=False)
            if not accepted:
                self.get_logger().info(
                    f'reservation rejected for task={task_id or "-"} reason={reject_reason}'
                )
                return

            self.get_logger().info(f'reservation accepted for task={task_id or "-"}')
            self.publish_status("reservation_accepted")

            bandwidth = get_bandwidth(conn)
            self.get_logger().info(f'measured bandwidth: {bandwidth:.2f} MB/s')

            partition_point = self.determine_partition_and_model(bandwidth)
            self.get_logger().info(f'best partition point: {partition_point}')

            net_utils.send_short_data(conn, bandwidth, "bandwidth", show=False)
            net_utils.get_short_data(conn)
            net_utils.send_short_data(conn, partition_point, "partition_point", show=False)

            self.get_logger().info('bandwidth and partition point sent to client')

        except Exception as e:
            self.get_logger().error(f'bandwidth measurement failed: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())
        finally:
            if conn:
                try:
                    net_utils.close_conn(conn)
                except Exception:
                    pass

    def determine_partition_and_model(self, bandwidth_value):
        return neuron_surgeon_deployment(
            copy.deepcopy(self.partition_model),
            self.model_type,
            network_type="wifi",
            define_speed=bandwidth_value,
            show=False,
        )

    def get_current_stats(self):
        stats = self.tegra_parser.get_stats_once()
        if stats is None:
            stats = {
                'gpu_util': 0.0,
                'ram_used_mb': 0.0,
                'ram_total_mb': 8000.0,
                'ram_avail_percent': 100.0,
                'power_mw': 0.0,
                'cpu_util': 0.0,
            }
        return stats

    def publish_status(self, trigger: str = "manual"):
        hw_stats = self.get_current_stats()

        msg = ServerStatus()
        msg.node_id = self.node_id
        msg.timestamp = time.time()
        msg.trigger = trigger
        msg.server_ip = self.server_ip
        msg.bandwidth_port = self.bandwidth_port
        msg.gpu_util = float(hw_stats['gpu_util'])
        msg.ram_used_mb = float(hw_stats['ram_used_mb'])
        msg.ram_total_mb = float(hw_stats['ram_total_mb'])
        msg.ram_avail_percent = float(hw_stats['ram_avail_percent'])
        msg.power_mw = float(hw_stats['power_mw'])
        msg.cpu_util = float(hw_stats['cpu_util'])

        with self.lock:
            msg.queue_len = int(self.queue_len)
            msg.active_tasks = int(self.active_tasks)
            msg.total_completed = int(self.total_completed)

        self.status_pub.publish(msg)

    def periodic_status_update(self):
        self.publish_status("periodic")

    def destroy_node(self):
        if hasattr(self, 'socket_server') and self.socket_server:
            try:
                net_utils.close_socket(self.socket_server)
            except Exception:
                pass
            self.socket_server = None
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BandwidthServer()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
