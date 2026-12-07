#!/usr/bin/env python3
"""
边缘客户端节点 - 运行在 PC 上

基于原始 client_member_function.py 和 monitor_client.py

功能：
1. [新增] 发送任务请求到中央控制器
2. [新增] 收到决策后，连接选定的服务器
3. 连接服务器测量带宽，获取分割点（基于 monitor_client.py）
4. 执行边缘端推理（基于 client_member_function.py）
5. 发送中间数据到 /neurosurgeon/{server_id}
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
import sys
import os
import time
import json
import copy
import queue
import threading
import torch
from PIL import Image
from torchvision import transforms
from typing import Dict, Optional, Any, Tuple

# ==================== 配置区域（如需修改路径，请在此处修改） ====================
# neur_utils 目录路径
NEUR_UTILS_PATH = "/home/ljh/distributed_offload_ws/src/neur_utils"

# 模型权重文件路径
MODEL_PATH = "/home/ljh/distributed_offload_ws/src/neur_utils/models/alexnet-catvsdog_flatten.pth"

# 图片文件夹路径
IMAGE_FOLDER = "/home/ljh/distributed_offload_ws/src/neur_utils/images"

# 默认配置
DEFAULT_SOURCE_ID = "local_device_1"
DEFAULT_MODEL_TYPE = "alex_net2"
DEFAULT_DEVICE = "cpu"  # PC 端使用 CPU
DEFAULT_NUM_TASKS = 20
DEFAULT_TASK_INTERVAL_MS = 1000
NEUROSURGEON_MATCH_TIMEOUT_SEC = 3.0
NEUROSURGEON_MATCH_POLL_SEC = 0.1
DEFAULT_TRACE_OUTPUT_PATH = "task_traces.jsonl"
DEFAULT_BANDWIDTH_CACHE_TTL_SEC = 4.0
# ============================================================================

# 添加 neur_utils 到路径
if NEUR_UTILS_PATH not in sys.path:
    sys.path.insert(0, NEUR_UTILS_PATH)

from net import net_utils
from utils.inference_utils import model_partition, warmUp, recordTime, get_dnn_model

# 自定义消息
from offload_interfaces.msg import (
    TaskRequest,
    OffloadDecision,
    TaskResult,
    NeurosurgeonData,
    TaskEvent,
    ServerStatus,
)


class ReservationRejected(RuntimeError):
    """Raised when a target server refuses a local reservation."""
    pass


class EdgeClient(Node):
    """
    边缘客户端节点
    
    整合了：
    - 原 monitor_client.py 的 BandwidthPublisher（带宽测量）
    - 原 client_member_function.py 的 MinimalPublisher（边缘推理）
    - 新增任务请求和决策接收功能
    
    发布的 Topic:
        /task_request (TaskRequest): 任务请求
        /neurosurgeon/{server_id} (NeurosurgeonData): 中间推理数据
        
    订阅的 Topic:
        /offload_decision (OffloadDecision): 决策结果
        /task_result (TaskResult): 推理结果
    """
    
    def __init__(self):
        super().__init__('edge_client')
        
        # ========== 参数声明 ==========
        self.declare_parameter('source_id', DEFAULT_SOURCE_ID)
        self.declare_parameter('model_type', DEFAULT_MODEL_TYPE)
        self.declare_parameter('device', DEFAULT_DEVICE)
        self.declare_parameter('num_tasks', DEFAULT_NUM_TASKS)
        self.declare_parameter('task_interval_ms', DEFAULT_TASK_INTERVAL_MS)
        self.declare_parameter('auto_start', True)
        self.declare_parameter('trace_output_path', DEFAULT_TRACE_OUTPUT_PATH)
        self.declare_parameter('bandwidth_cache_ttl_sec', DEFAULT_BANDWIDTH_CACHE_TTL_SEC)
        self.declare_parameter('decision_mode', 'distributed')
        self.declare_parameter('server_status_ttl_sec', 10.0)
        self.declare_parameter('server_cooldown_sec', 2.0)
        self.declare_parameter('w_queue', 0.45)
        self.declare_parameter('w_gpu', 0.30)
        self.declare_parameter('w_mem', 0.15)
        self.declare_parameter('w_power', 0.10)
        
        self.source_id = self.get_parameter('source_id').get_parameter_value().string_value
        self.model_type = self.get_parameter('model_type').get_parameter_value().string_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.task_run_id = int(time.time() * 1000)
        self.num_tasks = self.get_parameter('num_tasks').get_parameter_value().integer_value
        self.task_interval_ms = self.get_parameter('task_interval_ms').get_parameter_value().integer_value
        self.auto_start = self.get_parameter('auto_start').get_parameter_value().bool_value
        self.trace_output_path = self.get_parameter('trace_output_path').get_parameter_value().string_value
        self.bandwidth_cache_ttl_sec = self.get_parameter(
            'bandwidth_cache_ttl_sec').get_parameter_value().double_value
        self.decision_mode = self.get_parameter('decision_mode').get_parameter_value().string_value
        self.server_status_ttl_sec = self.get_parameter(
            'server_status_ttl_sec').get_parameter_value().double_value
        self.server_cooldown_sec = self.get_parameter(
            'server_cooldown_sec').get_parameter_value().double_value
        self.w_queue = self.get_parameter('w_queue').get_parameter_value().double_value
        self.w_gpu = self.get_parameter('w_gpu').get_parameter_value().double_value
        self.w_mem = self.get_parameter('w_mem').get_parameter_value().double_value
        self.w_power = self.get_parameter('w_power').get_parameter_value().double_value
        
        self.image_folder = IMAGE_FOLDER
        self.trace_output_path = os.path.abspath(self.trace_output_path)
        
        # ========== QoS 配置（与原代码一致）==========
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1000
        )
        
        # ========== 状态变量 ==========
        self.tasks_sent = 0
        self.current_image_index = 0
        self.pending_tasks: Dict[str, int] = {}  # task_id -> monotonic send time (ns)
        self.results_received: Dict[str, TaskResult] = {}
        self.task_traces: Dict[str, Dict[str, Any]] = {}
        self.bandwidth_cache: Dict[str, Dict[str, Any]] = {}
        self.server_status_cache: Dict[str, Dict[str, Any]] = {}
        self.server_cooldowns: Dict[str, float] = {}
        self.processing_queue: "queue.Queue[Optional[Tuple[str, OffloadDecision]]]" = queue.Queue()
        self.worker_stop_event = threading.Event()
        self.worker_thread = threading.Thread(
            target=self.process_task_queue,
            name='edge-client-worker',
            daemon=True,
        )
        self.worker_thread.start()
        self.base_model = self.load_base_model()
        self.edge_model_cache: Dict[int, Any] = {}
        self.edge_model_warmed = set()
        
        # 加载图片列表（与原代码一致）
        self.image_files = []
        if os.path.exists(self.image_folder):
            self.image_files = [f for f in os.listdir(self.image_folder) 
                               if f.endswith('.jpg') or f.endswith('.png')]
            self.image_files.sort()
        
        if not self.image_files:
            self.get_logger().error(f'图片文件夹为空或不存在: {self.image_folder}')
        
        # ========== 发布者 ==========
        self.request_pub = self.create_publisher(TaskRequest, '/task_request', 10)
        self.task_event_pub = self.create_publisher(TaskEvent, '/task_event', 50)
        self.decision_pub = self.create_publisher(OffloadDecision, '/offload_decision', 10)
        
        # 动态创建的 Neurosurgeon 数据发布者
        self.neurosurgeon_pubs: Dict[str, any] = {}
        
        # ========== 订阅者 ==========
        self.server_status_sub = self.create_subscription(
            ServerStatus, '/server_status', self.on_server_status, 10)
        self.decision_sub = None
        if self.decision_mode != 'distributed':
            self.decision_sub = self.create_subscription(
                OffloadDecision, '/offload_decision', self.on_decision, 10)
        
        self.result_sub = self.create_subscription(
            TaskResult, '/task_result', self.on_result, 10)
        
        # ========== 定时器 ==========
        self.send_timer = None
        if self.auto_start:
            self.startup_timer = self.create_timer(3.0, self.start_sending)
        
        self.get_logger().info('=' * 60)
        self.get_logger().info('边缘客户端已启动')
        self.get_logger().info(f'  - 来源ID: {self.source_id}')
        self.get_logger().info(f'  - 模型类型: {self.model_type}')
        self.get_logger().info(f'  - 推理设备: {self.device}')
        self.get_logger().info(f'  - 总任务数: {self.num_tasks}')
        self.get_logger().info(f'  - 发送间隔: {self.task_interval_ms}ms')
        self.get_logger().info(f'  - 图片数量: {len(self.image_files)}')
        self.get_logger().info(f'  - 轨迹文件: {self.trace_output_path}')
        self.get_logger().info('=' * 60)
    
    def start_sending(self):
        """开始发送任务"""
        if hasattr(self, 'startup_timer'):
            self.startup_timer.cancel()
        
        self.get_logger().info('开始发送任务...')
        interval_sec = self.task_interval_ms / 1000.0
        self.send_timer = self.create_timer(interval_sec, self.send_next_task)
    
    def load_base_model(self):
        """Load model weights once and reuse them across tasks."""
        base_model = get_dnn_model(self.model_type)
        base_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        base_model.eval()
        return base_model

    def get_bandwidth_cache_key(self, server_id: str, server_ip: str, bandwidth_port: int) -> str:
        return f'{server_id}|{server_ip}|{bandwidth_port}'

    def get_cached_bandwidth_partition(self, server_id: str, server_ip: str, bandwidth_port: int):
        cache_key = self.get_bandwidth_cache_key(server_id, server_ip, bandwidth_port)
        cached = self.bandwidth_cache.get(cache_key)
        if not cached:
            return None

        if (time.time() - float(cached['measured_at'])) > self.bandwidth_cache_ttl_sec:
            self.bandwidth_cache.pop(cache_key, None)
            return None

        return cached

    def update_bandwidth_cache(
        self,
        server_id: str,
        server_ip: str,
        bandwidth_port: int,
        bandwidth: float,
        partition_point: int,
    ):
        cache_key = self.get_bandwidth_cache_key(server_id, server_ip, bandwidth_port)
        self.bandwidth_cache[cache_key] = {
            'bandwidth': float(bandwidth),
            'partition_point': int(partition_point),
            'measured_at': time.time(),
        }

    def on_server_status(self, msg: ServerStatus):
        self.server_status_cache[msg.node_id] = {
            'msg': msg,
            'received_at': time.monotonic(),
        }

    def expire_server_cooldowns(self):
        now = time.monotonic()
        expired = [node_id for node_id, until in self.server_cooldowns.items() if until <= now]
        for node_id in expired:
            self.server_cooldowns.pop(node_id, None)

    def mark_server_cooldown(self, server_id: str):
        self.server_cooldowns[server_id] = time.monotonic() + self.server_cooldown_sec

    def calculate_score(self, status: ServerStatus) -> float:
        queue_load = max(0, int(status.queue_len)) + max(0, int(status.active_tasks))
        queue_score = 1.0 / (1.0 + queue_load)
        gpu_score = 1.0 - (float(status.gpu_util) / 100.0)
        mem_score = float(status.ram_avail_percent) / 100.0
        power_max = 15000.0
        power_score = 1.0 - (float(status.power_mw) / power_max) if power_max > 0 else 1.0
        return (
            self.w_queue * queue_score +
            self.w_gpu * gpu_score +
            self.w_mem * mem_score +
            self.w_power * power_score
        )

    def get_available_servers(self):
        self.expire_server_cooldowns()
        now = time.monotonic()
        available: Dict[str, ServerStatus] = {}
        for node_id, cached in self.server_status_cache.items():
            if (now - float(cached['received_at'])) > self.server_status_ttl_sec:
                continue
            if node_id in self.server_cooldowns:
                continue
            available[node_id] = cached['msg']
        return available

    def select_best_server(self) -> Optional[ServerStatus]:
        available = self.get_available_servers()
        if not available:
            return None

        best_status = None
        best_score = -1.0
        for node_id, status in available.items():
            score = self.calculate_score(status)
            self.get_logger().debug(
                f'server {node_id} score={score:.3f}, queue={status.queue_len}, active={status.active_tasks}'
            )
            if score > best_score:
                best_score = score
                best_status = status
        return best_status

    def build_local_decision(self, task_id: str, status: ServerStatus) -> OffloadDecision:
        start = time.perf_counter()
        decision = OffloadDecision()
        decision.task_id = task_id
        decision.source = self.source_id
        decision.status = 'accepted'
        decision.assigned_server = status.node_id
        decision.reject_reason = ''
        decision.server_ip = status.server_ip
        decision.bandwidth_port = int(status.bandwidth_port)
        decision.server_score = float(self.calculate_score(status))
        decision.server_gpu_util = float(status.gpu_util)
        decision.server_ram_avail_percent = float(status.ram_avail_percent)
        decision.server_queue_len = int(status.queue_len)
        decision.server_power_mw = float(status.power_mw)
        decision.decision_time_ms = (time.perf_counter() - start) * 1000.0
        decision.timestamp = time.time()
        return decision

    def publish_local_decision(self, decision: OffloadDecision):
        self.decision_pub.publish(decision)
        self.publish_task_event(
            decision.task_id,
            stage='decision_received',
            status='processing',
            server_id=decision.assigned_server,
            detail=f'score={decision.server_score:.3f}'
        )

    def get_edge_model(self, partition_point: int):
        edge_model = self.edge_model_cache.get(partition_point)
        if edge_model is None:
            model_copy = copy.deepcopy(self.base_model)
            edge_model, _ = model_partition(model_copy, partition_point)
            edge_model = edge_model.to(self.device)
            edge_model.eval()
            self.edge_model_cache[partition_point] = edge_model
        return edge_model

    def send_next_task(self):
        """发送下一个任务请求"""
        if self.tasks_sent >= self.num_tasks:
            if self.send_timer:
                self.send_timer.cancel()
            self.get_logger().info(f'所有 {self.num_tasks} 个任务已发送完毕')
            return
        
        # 构建任务请求
        task_id = f'{self.source_id}_task_{self.tasks_sent + 1:03d}_{self.task_run_id}'
        
        msg = TaskRequest()
        msg.task_id = task_id
        msg.source = self.source_id
        msg.task_type = 'dnn_inference'
        msg.model_name = self.model_type
        msg.input_shape = [1, 3, 227, 227]
        msg.input_size_bytes = 1 * 3 * 227 * 227 * 4  # float32
        msg.timestamp = time.time()
        
        # 记录发送时间
        request_sent_ns = time.perf_counter_ns()
        self.pending_tasks[task_id] = request_sent_ns
        self.task_traces[task_id] = {
            'task_id': task_id,
            'source_id': self.source_id,
            'model_type': self.model_type,
            'request_sent_perf_ns': request_sent_ns,
            'request_wall_time': msg.timestamp,
            'task_index': self.tasks_sent + 1,
        }
        
        # 发送请求
        self.request_pub.publish(msg)
        if self.decision_mode == 'distributed':
            self.processing_queue.put((task_id, None))
        self.publish_task_event(
            task_id,
            stage='request_sent',
            status='processing',
            detail=f'request sent ({self.tasks_sent + 1}/{self.num_tasks})'
        )
        
        self.tasks_sent += 1
        self.get_logger().info(f'发送任务请求: {task_id} ({self.tasks_sent}/{self.num_tasks})')
    
    def on_decision(self, msg: OffloadDecision):
        """收到决策结果，开始处理任务"""
        if msg.source != self.source_id:
            self.get_logger().debug(
                f'ignore decision for source={msg.source}, local source={self.source_id}, task={msg.task_id}'
            )
            return

        task_id = msg.task_id
        trace = self.ensure_task_trace(task_id)
        trace['decision_received_perf_ns'] = time.perf_counter_ns()
        trace['decision_status'] = msg.status
        trace['decision_server_id'] = msg.assigned_server
        trace['decision_server_ip'] = msg.server_ip
        trace['decision_bandwidth_port'] = msg.bandwidth_port
        trace['decision_score'] = float(msg.server_score)
        trace['controller_decision_time_ms'] = float(msg.decision_time_ms)
        trace['decision_wall_time'] = float(msg.timestamp)
        
        if msg.status != 'accepted':
            trace['final_status'] = 'rejected'
            trace['reject_reason'] = msg.reject_reason
            self.publish_task_event(
                task_id,
                stage='rejected',
                status='rejected',
                server_id=msg.assigned_server,
                detail=msg.reject_reason
            )
            self.write_task_trace(task_id)
            self.get_logger().warn(f'任务 {task_id} 被拒绝: {msg.reject_reason}')
            return
        
        self.get_logger().info(
            f'收到决策: {task_id} -> {msg.assigned_server} '
            f'(IP: {msg.server_ip}:{msg.bandwidth_port}, 得分: {msg.server_score:.3f})'
        )
        self.publish_task_event(
            task_id,
            stage='decision_received',
            status='processing',
            server_id=msg.assigned_server,
            detail=f'score={msg.server_score:.3f}'
        )
        trace['local_queue_enqueued_perf_ns'] = time.perf_counter_ns()
        self.processing_queue.put((task_id, msg))
        self.get_logger().info(
            f'[{task_id}] 已加入本地处理队列，当前排队={self.processing_queue.qsize()}'
        )
        return
        
        # 处理任务：测带宽 -> 获取分割点 -> 边缘推理 -> 发送中间数据
        self.process_task(task_id, msg)
    
    def process_task_queue(self):
        """后台串行处理本地任务，避免阻塞 ROS 回调线程。"""
        while not self.worker_stop_event.is_set():
            try:
                queued_item = self.processing_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if queued_item is None:
                self.processing_queue.task_done()
                break

            task_id, decision = queued_item
            try:
                self.process_task(task_id, decision)
            finally:
                self.processing_queue.task_done()

    def process_task(self, task_id: str, decision: Optional[OffloadDecision], raise_exceptions: bool = False):
        """
        处理任务
        
        流程：
        1. 连接服务器，测量带宽，获取分割点（基于 monitor_client.py）
        2. 加载图片，预处理
        3. 执行边缘推理（基于 client_member_function.py）
        4. 发送中间数据到服务器
        """
        if decision is None:
            self.process_task_distributed(task_id)
            return

        server_id = decision.assigned_server
        server_ip = decision.server_ip
        bandwidth_port = decision.bandwidth_port
        
        try:
            # 1. 连接服务器，测量带宽，获取分割点
            trace = self.ensure_task_trace(task_id)
            trace['selected_server_id'] = server_id
            trace['selected_server_ip'] = server_ip
            trace['selected_bandwidth_port'] = bandwidth_port
            self.get_logger().info(f'[{task_id}] 连接服务器 {server_ip}:{bandwidth_port}')
            
            trace['bandwidth_measure_start_perf_ns'] = time.perf_counter_ns()
            cached_bandwidth = self.get_cached_bandwidth_partition(
                server_id, server_ip, bandwidth_port
            )
            if cached_bandwidth is not None:
                bandwidth = float(cached_bandwidth['bandwidth'])
                partition_point = int(cached_bandwidth['partition_point'])
                trace['bandwidth_cache_hit'] = True
                self.get_logger().info(
                    f'[{task_id}] Reusing cached bandwidth: {bandwidth:.2f} MB/s, partition {partition_point}'
                )
            else:
                bandwidth, partition_point = self.measure_bandwidth_and_get_partition(
                    task_id, server_id, server_ip, bandwidth_port
                )
                self.update_bandwidth_cache(
                    server_id, server_ip, bandwidth_port, bandwidth, partition_point
                )
                trace['bandwidth_cache_hit'] = False
            trace['bandwidth_measure_end_perf_ns'] = time.perf_counter_ns()
            trace['bandwidth_mbps'] = float(bandwidth)
            trace['partition_point'] = int(partition_point)
            self.publish_task_event(
                task_id,
                stage='bandwidth_measured',
                status='processing',
                server_id=server_id,
                partition_point=partition_point,
                bandwidth_mbps=bandwidth,
                detail=f'{server_ip}:{bandwidth_port}'
            )
            
            self.get_logger().info(
                f'[{task_id}] Measured bandwidth: {bandwidth:.2f} MB/s, partition {partition_point}'
            )
            
            # 2. 获取图片并预处理
            if not self.image_files:
                self.get_logger().error(f'[{task_id}] 没有可用图片')
                return
            
            image_path = os.path.join(
                self.image_folder,
                self.image_files[self.current_image_index]
            )
            self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
            trace['image_name'] = os.path.basename(image_path)
            
            self.get_logger().info(f'[{task_id}] 使用图片: {os.path.basename(image_path)}')
            
            input_tensor = self.preprocess_image(image_path)
            if input_tensor is None:
                return
            
            # 3. 执行边缘推理
            trace['edge_inference_start_perf_ns'] = time.perf_counter_ns()
            edge_output, edge_latency = self.run_edge_inference(partition_point, input_tensor)
            trace['edge_inference_end_perf_ns'] = time.perf_counter_ns()
            trace['edge_output_shape'] = list(edge_output.shape)
            trace['edge_inference_ms_local'] = float(edge_latency)
            self.publish_task_event(
                task_id,
                stage='edge_inference_done',
                status='processing',
                server_id=server_id,
                partition_point=partition_point,
                bandwidth_mbps=bandwidth,
                edge_inference_ms=edge_latency,
                detail=str(tuple(edge_output.shape))
            )
            
            self.get_logger().info(
                f'[{task_id}] 边缘推理完成: {edge_latency:.2f}ms, 输出形状: {tuple(edge_output.shape)}'
            )
            
            # 4. 发送中间数据
            self.send_neurosurgeon_data(
                task_id, server_id, partition_point, bandwidth,
                edge_output, edge_latency
            )
            
        except Exception as e:
            trace = self.ensure_task_trace(task_id)
            self.get_logger().error(f'[{task_id}] 处理失败: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())
            if raise_exceptions:
                raise
            trace['final_status'] = 'failed_before_result'
            trace['error_message'] = str(e)
            trace['result_received_perf_ns'] = time.perf_counter_ns()
            self.publish_task_event(
                task_id,
                stage='failed',
                status='failed',
                server_id=trace.get('selected_server_id', ''),
                partition_point=int(trace.get('partition_point', 0) or 0),
                bandwidth_mbps=float(trace.get('bandwidth_mbps', 0.0) or 0.0),
                edge_inference_ms=float(trace.get('edge_inference_ms_local', 0.0) or 0.0),
                detail=str(e)
            )
            self.write_task_trace(task_id)

    def process_task_distributed(self, task_id: str):
        """
        分布式模式下由客户端本地选服务器并重试执行。
        预留被拒绝时，任务不会直接失败，而是重新选服。
        """
        trace = self.ensure_task_trace(task_id)

        while not self.worker_stop_event.is_set():
            status = self.select_best_server()
            if status is None:
                self.get_logger().warn(f'[{task_id}] 暂无可用服务器，稍后重试')
                time.sleep(0.5)
                continue

            decision = self.build_local_decision(task_id, status)
            trace['decision_received_perf_ns'] = time.perf_counter_ns()
            trace['decision_status'] = decision.status
            trace['decision_server_id'] = decision.assigned_server
            trace['decision_server_ip'] = decision.server_ip
            trace['decision_bandwidth_port'] = decision.bandwidth_port
            trace['decision_score'] = float(decision.server_score)
            trace['controller_decision_time_ms'] = float(decision.decision_time_ms)
            trace['decision_wall_time'] = float(decision.timestamp)
            trace['local_queue_enqueued_perf_ns'] = time.perf_counter_ns()
            self.publish_local_decision(decision)

            try:
                self._run_task_with_decision(task_id, decision)
                return
            except ReservationRejected as exc:
                self.mark_server_cooldown(decision.assigned_server)
                self.publish_task_event(
                    task_id,
                    stage='rejected',
                    status='rejected',
                    server_id=decision.assigned_server,
                    detail=str(exc)
                )
                self.get_logger().warn(f'[{task_id}] 服务器 {decision.assigned_server} 拒绝预留: {exc}')
                time.sleep(0.5)
            except Exception as exc:
                self.mark_server_cooldown(decision.assigned_server)
                self.get_logger().warn(
                    f'[{task_id}] 分布式执行失败，准备重试服务器 {decision.assigned_server}: {exc}'
                )
                time.sleep(0.5)

    def _run_task_with_decision(self, task_id: str, decision: OffloadDecision):
        self.process_task(task_id, decision, raise_exceptions=True)
    
    def measure_bandwidth_and_get_partition(
        self,
        task_id: str,
        server_id: str,
        server_ip: str,
        port: int,
        max_retries: int = 3
    ) -> tuple:
        """
        连接服务器，测量带宽，获取分割点
        
        基于原 monitor_client.py 的流程，添加重试机制
        
        Args:
            server_ip: 服务器IP
            port: 服务器端口
            max_retries: 最大重试次数
            
        Returns:
            (bandwidth, partition_point)
        """
        last_error = None
        
        for attempt in range(max_retries):
            conn = None
            try:
                # 1. 生成测试数据（与原代码一致）
                data = torch.rand((1, 3, 227, 227))
                
                # 2. 连接服务器（添加重试）
                if attempt > 0:
                    self.get_logger().info(f'重试连接 ({attempt + 1}/{max_retries})...')
                    time.sleep(1.0)  # 等待1秒后重试
                
                conn = net_utils.get_socket_client(server_ip, port)
                reservation_request = {
                    'action': 'reserve',
                    'task_id': task_id,
                    'source_id': self.source_id,
                    'server_id': server_id,
                    'model_type': self.model_type,
                    'request_time': time.time(),
                }
                net_utils.send_short_data(conn, reservation_request, "reservation request", show=False)
                reservation_reply = net_utils.get_short_data(conn)
                if not isinstance(reservation_reply, dict) or not reservation_reply.get('accepted', False):
                    reason = 'server_rejected'
                    if isinstance(reservation_reply, dict):
                        reason = str(reservation_reply.get('reason', 'server_rejected'))
                    raise ReservationRejected(reason)
                
                # 3. 发送测试数据（与原代码一致）
                net_utils.send_data(conn, data, "data", show=False)
                
                # 4. 防粘包（与原代码一致）
                net_utils.send_short_data(conn, "break", show=False)
                
                # 5. 接收带宽（与原代码一致）
                bandwidth = net_utils.get_short_data(conn)
                
                # 6. 【关键修复】发送确认，与服务器的防粘包对应
                net_utils.send_short_data(conn, "ack", show=False)
                
                # 7. 接收分割点
                partition_point = net_utils.get_short_data(conn)
                
                return bandwidth, int(partition_point)
                
            except ReservationRejected as e:
                last_error = e
                self.get_logger().warn(f'预留被拒绝: {e}')
                if conn:
                    try:
                        net_utils.close_conn(conn)
                    except:
                        pass
                    conn = None
                raise

            except (ConnectionRefusedError, ConnectionResetError, EOFError) as e:
                last_error = e
                self.get_logger().warn(f'连接失败: {e}')
                if conn:
                    try:
                        net_utils.close_conn(conn)
                    except:
                        pass
                    conn = None
                continue
                
            except Exception as e:
                last_error = e
                self.get_logger().warn(f'带宽/分割点获取失败，准备重试: {e}')
                if conn:
                    try:
                        net_utils.close_conn(conn)
                    except:
                        pass
                continue
                
            finally:
                if conn:
                    try:
                        net_utils.close_conn(conn)
                    except:
                        pass
        
        # 所有重试都失败
        raise last_error if last_error else Exception("连接失败")
    
    def preprocess_image(self, image_path: str) -> Optional[torch.Tensor]:
        """
        预处理图片（与原 client_member_function.py 完全一致）
        
        Args:
            image_path: 图片路径
            
        Returns:
            预处理后的 tensor
        """
        try:
            img = Image.open(image_path)
            
            trans = transforms.Compose([
                transforms.Resize((227, 227)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            tensor = trans(img).unsqueeze(0)
            
            if self.device == "cuda" and torch.cuda.is_available():
                tensor = tensor.cuda()
            
            return tensor
            
        except Exception as e:
            self.get_logger().error(f'图片预处理失败: {e}')
            return None
    
    def run_edge_inference(self, partition_point: int, input_tensor: torch.Tensor) -> tuple:
        """
        执行边缘推理（与原 client_member_function.py 完全一致）
        
        Args:
            partition_point: 分割点
            input_tensor: 输入张量
            
        Returns:
            (edge_output, edge_latency)
        """
        # 读取模型（与原代码一致）
        edge_model = self.get_edge_model(partition_point)
        if partition_point not in self.edge_model_warmed:
            warmUp(edge_model, input_tensor, self.device)
            self.edge_model_warmed.add(partition_point)
        edge_output, edge_latency = recordTime(
            edge_model, input_tensor, self.device,
            epoch_cpu=1, epoch_gpu=1
        )
        return edge_output, edge_latency

        model = get_dnn_model(self.model_type)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        
        # 划分模型（与原代码一致）
        edge_model, _ = model_partition(model, partition_point)
        edge_model = edge_model.to(self.device)
        
        # 边缘推理（与原代码一致）
        warmUp(edge_model, input_tensor, self.device)
        edge_output, edge_latency = recordTime(
            edge_model, input_tensor, self.device,
            epoch_cpu=1, epoch_gpu=1
        )
        
        return edge_output, edge_latency
    
    def send_neurosurgeon_data(self, task_id: str, server_id: str, partition_point: int,
                               bandwidth: float, edge_output: torch.Tensor, edge_latency: float):
        """
        发送中间数据到服务器（基于原 client_member_function.py）
        
        Args:
            task_id: 任务ID
            server_id: 目标服务器ID
            partition_point: 分割点
            bandwidth: 带宽
            edge_output: 边缘推理输出
            edge_latency: 边缘推理时间
        """
        topic = f'/neurosurgeon/{server_id}'
        
        # 动态创建发布者
        if server_id not in self.neurosurgeon_pubs:
            qos_profile = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=1000
            )
            self.neurosurgeon_pubs[server_id] = self.create_publisher(
                NeurosurgeonData, topic, qos_profile=qos_profile
            )
            self.get_logger().info(f'创建发布者: {topic}')
            self.wait_for_neurosurgeon_subscriber(server_id, topic)
        
        # 序列化边缘输出（与原代码一致）
        edge_output_cpu = edge_output.cpu()
        edge_output_numpy = edge_output_cpu.detach().numpy()
        
        # 构建消息
        msg = NeurosurgeonData()
        msg.task_id = task_id
        msg.source = self.source_id
        msg.model_type = self.model_type
        msg.partition_point = partition_point
        msg.edge_output_bytes = edge_output_numpy.tobytes()
        msg.edge_output_shape = list(edge_output_numpy.shape)
        msg.edge_output_dtype = str(edge_output_numpy.dtype)
        msg.edge_inference_ms = float(edge_latency)
        msg.bandwidth_mbps = float(bandwidth)
        msg.timestamp = time.time()
        
        # 发布
        self.neurosurgeon_pubs[server_id].publish(msg)
        trace = self.ensure_task_trace(task_id)
        trace['neurosurgeon_publish_perf_ns'] = time.perf_counter_ns()
        self.publish_task_event(
            task_id,
            stage='intermediate_sent',
            status='processing',
            server_id=server_id,
            partition_point=partition_point,
            bandwidth_mbps=bandwidth,
            edge_inference_ms=edge_latency,
            detail=topic
        )
        self.get_logger().info(f'[{task_id}] 已发送中间数据到 {topic}')

    def wait_for_neurosurgeon_subscriber(self, server_id: str, topic: str):
        """首次发布前等待云端订阅者完成发现，降低首条消息被静默丢弃的概率。"""
        publisher = self.neurosurgeon_pubs[server_id]
        deadline = time.time() + NEUROSURGEON_MATCH_TIMEOUT_SEC
        while time.time() < deadline:
            if publisher.get_subscription_count() > 0:
                self.get_logger().info(f'{topic} 已匹配到订阅者，开始发送中间数据')
                return
            time.sleep(NEUROSURGEON_MATCH_POLL_SEC)

        self.get_logger().warn(
            f'{topic} 在 {NEUROSURGEON_MATCH_TIMEOUT_SEC:.1f}s 内未发现订阅者，将继续尝试发送'
        )
    
    def on_result(self, msg: TaskResult):
        """收到任务结果"""
        if msg.source != self.source_id:
            self.get_logger().debug(
                f'ignore result for source={msg.source}, local source={self.source_id}, task={msg.task_id}'
            )
            return

        task_id = msg.task_id
        self.results_received[task_id] = msg
        trace = self.ensure_task_trace(task_id)
        trace['result_received_perf_ns'] = time.perf_counter_ns()
        trace['final_status'] = msg.status
        trace['result_server_id'] = msg.server_id
        trace['result_error_message'] = msg.error_message
        trace['cloud_inference_ms'] = float(msg.cloud_inference_ms)
        trace['edge_inference_ms_reported'] = float(msg.edge_inference_ms)
        trace['cloud_total_time_ms'] = float(msg.total_time_ms)
        trace['partition_point'] = int(msg.partition_point)
        trace['bandwidth_mbps'] = float(msg.bandwidth_mbps)
        trace['prediction_class'] = msg.prediction_class
        trace['prediction_prob'] = float(msg.prediction_prob)
        trace['result_wall_time'] = float(msg.timestamp)
        
        send_time = self.pending_tasks.get(task_id, 0)
        e2e_latency = ((trace['result_received_perf_ns'] - send_time) / 1_000_000
                       if send_time > 0 else 0)
        
        if msg.status == 'completed':
            self.publish_task_event(
                task_id,
                stage='result_received',
                status='completed',
                server_id=msg.server_id,
                partition_point=msg.partition_point,
                bandwidth_mbps=msg.bandwidth_mbps,
                edge_inference_ms=msg.edge_inference_ms,
                cloud_inference_ms=msg.cloud_inference_ms,
                end_to_end_ms=e2e_latency,
                prediction_class=msg.prediction_class,
                prediction_prob=msg.prediction_prob,
                detail='result received'
            )
            self.get_logger().info(
                f'任务完成: {task_id} @ {msg.server_id}\n'
                f'  - 预测: {msg.prediction_class} ({msg.prediction_prob:.2%})\n'
                f'  - 分割点: {msg.partition_point}\n'
                f'  - 边缘推理: {msg.edge_inference_ms:.1f}ms\n'
                f'  - 云端推理: {msg.cloud_inference_ms:.1f}ms\n'
                f'  - 端到端: {e2e_latency:.1f}ms'
            )
        else:
            self.publish_task_event(
                task_id,
                stage='result_received',
                status='failed',
                server_id=msg.server_id,
                partition_point=msg.partition_point,
                bandwidth_mbps=msg.bandwidth_mbps,
                edge_inference_ms=msg.edge_inference_ms,
                cloud_inference_ms=msg.cloud_inference_ms,
                end_to_end_ms=e2e_latency,
                detail=msg.error_message
            )
            self.get_logger().error(f'任务失败: {task_id} - {msg.error_message}')

        self.write_task_trace(task_id)
        
        # 检查是否所有任务完成
        if len(self.results_received) >= self.num_tasks:
            self.print_summary()
    
    def print_summary(self):
        """打印任务执行摘要"""
        self.get_logger().info('=' * 60)
        self.get_logger().info('任务执行摘要')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'总任务数: {self.num_tasks}')
        self.get_logger().info(f'已发送: {self.tasks_sent}')
        self.get_logger().info(f'已完成: {len(self.results_received)}')
        
        # 统计各服务器
        server_counts: Dict[str, int] = {}
        for result in self.results_received.values():
            if result.status == 'completed':
                server = result.server_id
                server_counts[server] = server_counts.get(server, 0) + 1
        
        self.get_logger().info('各服务器任务分配:')
        for server, count in sorted(server_counts.items()):
            self.get_logger().info(f'  {server}: {count} 个任务')
        
        # 计算平均延迟
        completed = [r for r in self.results_received.values() if r.status == 'completed']
        if completed:
            avg_edge = sum(r.edge_inference_ms for r in completed) / len(completed)
            avg_cloud = sum(r.cloud_inference_ms for r in completed) / len(completed)
            self.get_logger().info(f'平均边缘推理: {avg_edge:.1f}ms')
            self.get_logger().info(f'平均云端推理: {avg_cloud:.1f}ms')
        
        self.get_logger().info('=' * 60)

    def ensure_task_trace(self, task_id: str) -> Dict[str, Any]:
        """确保每个任务都有一份本地轨迹记录。"""
        return self.task_traces.setdefault(task_id, {'task_id': task_id})

    def publish_task_event(self, task_id: str, stage: str, status: str, **kwargs):
        """发布轻量任务事件，供监控面板实时展示。"""
        trace = self.ensure_task_trace(task_id)
        msg = TaskEvent()
        msg.task_id = task_id
        msg.source = trace.get('source_id', self.source_id)
        msg.stage = stage
        msg.status = status
        msg.server_id = str(kwargs.get('server_id', ''))
        msg.partition_point = int(kwargs.get('partition_point', 0) or 0)
        msg.bandwidth_mbps = float(kwargs.get('bandwidth_mbps', 0.0) or 0.0)
        msg.edge_inference_ms = float(kwargs.get('edge_inference_ms', 0.0) or 0.0)
        msg.cloud_inference_ms = float(kwargs.get('cloud_inference_ms', 0.0) or 0.0)
        msg.end_to_end_ms = float(kwargs.get('end_to_end_ms', 0.0) or 0.0)
        msg.prediction_class = str(kwargs.get('prediction_class', ''))
        msg.prediction_prob = float(kwargs.get('prediction_prob', 0.0) or 0.0)
        msg.detail = str(kwargs.get('detail', ''))
        msg.timestamp = time.time()
        self.task_event_pub.publish(msg)

    def build_task_trace_record(self, task_id: str) -> Dict[str, Any]:
        """将单调时钟轨迹转换成便于落盘和分析的记录。"""
        trace = dict(self.ensure_task_trace(task_id))
        perf_keys = [
            'request_sent_perf_ns',
            'decision_received_perf_ns',
            'bandwidth_measure_start_perf_ns',
            'bandwidth_measure_end_perf_ns',
            'edge_inference_start_perf_ns',
            'edge_inference_end_perf_ns',
            'neurosurgeon_publish_perf_ns',
            'result_received_perf_ns',
        ]

        def diff_ms(start_key: str, end_key: str) -> Optional[float]:
            start = trace.get(start_key)
            end = trace.get(end_key)
            if start is None or end is None:
                return None
            return round((end - start) / 1_000_000, 3)

        if trace.get('request_sent_perf_ns') is not None:
            base = trace['request_sent_perf_ns']
            trace['timeline_ms_from_request'] = {
                key: round((trace[key] - base) / 1_000_000, 3)
                for key in perf_keys
                if trace.get(key) is not None
            }

        trace['latency_breakdown_ms'] = {
            'request_to_decision': diff_ms('request_sent_perf_ns', 'decision_received_perf_ns'),
            'bandwidth_measure': diff_ms('bandwidth_measure_start_perf_ns', 'bandwidth_measure_end_perf_ns'),
            'edge_inference_local': diff_ms('edge_inference_start_perf_ns', 'edge_inference_end_perf_ns'),
            'request_to_neurosurgeon_publish': diff_ms('request_sent_perf_ns', 'neurosurgeon_publish_perf_ns'),
            'end_to_end_client': diff_ms('request_sent_perf_ns', 'result_received_perf_ns'),
        }
        return trace

    def write_task_trace(self, task_id: str):
        """将单个任务的轨迹按 JSONL 追加写入本地文件。"""
        record = self.build_task_trace_record(task_id)
        os.makedirs(os.path.dirname(self.trace_output_path) or '.', exist_ok=True)
        with open(self.trace_output_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


    def destroy_node(self):
        """停止后台工作线程，再释放 ROS 资源。"""
        self.worker_stop_event.set()
        self.processing_queue.put(None)
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = EdgeClient()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
