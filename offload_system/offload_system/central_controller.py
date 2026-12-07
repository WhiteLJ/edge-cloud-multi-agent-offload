#!/usr/bin/env python3
"""
中央控制器节点 - 运行在 Orin Nano #1 上

功能：
1. 收集所有边缘服务器的状态（包含 server_ip 和 bandwidth_port）
2. 接收任务卸载请求
3. 根据决策公式选择最优服务器
4. 返回决策结果（包含 server_ip 和 bandwidth_port，供客户端直连）
"""

import rclpy
from rclpy.node import Node
import time
from typing import Dict, Optional, List

# 自定义消息
from offload_interfaces.msg import ServerStatus, TaskRequest, OffloadDecision, QueueUpdate


class CentralController(Node):
    """
    中央控制器节点
    
    订阅的 Topic:
        /server_status (ServerStatus): 各服务器上报的状态
        /task_request (TaskRequest): 本地设备的任务卸载请求
        
    发布的 Topic:
        /offload_decision (OffloadDecision): 卸载决策结果
    """
    
    def __init__(self):
        super().__init__('central_controller')
        
        # ========== 参数：决策公式的权重 ==========
        self.declare_parameter('w_queue', 0.45)    # 队列长度权重
        self.declare_parameter('w_gpu', 0.30)      # GPU 利用率权重
        self.declare_parameter('w_mem', 0.15)      # 内存权重
        self.declare_parameter('w_power', 0.10)    # 功耗权重
        self.declare_parameter('power_max_mw', 15000.0)  # 最大功耗（归一化用）
        self.declare_parameter('reservation_timeout_sec', 20.0)  # 预留负载超时回收时间
        
        self.w_queue = self.get_parameter('w_queue').get_parameter_value().double_value
        self.w_gpu = self.get_parameter('w_gpu').get_parameter_value().double_value
        self.w_mem = self.get_parameter('w_mem').get_parameter_value().double_value
        self.w_power = self.get_parameter('w_power').get_parameter_value().double_value
        self.power_max = self.get_parameter('power_max_mw').get_parameter_value().double_value
        self.reservation_timeout_sec = self.get_parameter(
            'reservation_timeout_sec').get_parameter_value().double_value
        
        # ========== 服务器状态表 ==========
        self.server_status: Dict[str, ServerStatus] = {}
        self.status_timeout = 10.0  # 状态超时时间（秒）
        self.pending_reservations: Dict[str, Dict[str, float]] = {}
        
        # ========== 统计 ==========
        self.total_requests = 0
        self.accepted_requests = 0
        self.rejected_requests = 0
        
        # ========== 发布者 ==========
        self.decision_pub = self.create_publisher(OffloadDecision, '/offload_decision', 10)
        self.controller_status_pub = self.create_publisher(ServerStatus, '/controller_server_status', 10)
        self.queue_update_pubs: Dict[str, any] = {}
        
        # ========== 订阅者 ==========
        self.status_sub = self.create_subscription(
            ServerStatus, '/server_status', self.on_status_update, 10)
        
        self.request_sub = self.create_subscription(
            TaskRequest, '/task_request', self.on_task_request, 10)
        
        # ========== 定时器：打印状态摘要 ==========
        self.timer = self.create_timer(3.0, self.print_status_summary)
        self.reservation_cleanup_timer = self.create_timer(1.0, self.cleanup_expired_reservations)
        
        self.get_logger().info('=' * 60)
        self.get_logger().info('中央控制器已启动')
        self.get_logger().info(f'决策权重: w_queue={self.w_queue}, w_gpu={self.w_gpu}, '
                               f'w_mem={self.w_mem}, w_power={self.w_power}')
        self.get_logger().info(f'预留负载超时回收: {self.reservation_timeout_sec:.1f}s')
        self.get_logger().info('=' * 60)
    
    def on_status_update(self, msg: ServerStatus):
        """收到服务器状态更新"""
        # 用接收时间覆盖，避免设备时钟不同步问题
        msg.timestamp = time.time()
        self.server_status[msg.node_id] = msg
        if msg.trigger == 'task_start':
            self.consume_server_reservation(msg.node_id)
        self.publish_controller_status(msg.node_id)
        
        # 只对 task_start/task_end 显示 info 级别日志，periodic 用 debug 避免刷屏
        if msg.trigger in ['task_start', 'task_end']:
            self.get_logger().info(
                f'收到状态 [{msg.node_id}] ({msg.trigger}): '
                f'待处理={msg.queue_len}, 活跃={msg.active_tasks}, 总负载={self.get_total_load(msg)}, '
                f'GPU={msg.gpu_util:.0f}%'
            )
        else:
            self.get_logger().debug(
                f'收到状态 [{msg.node_id}] ({msg.trigger}): '
                f'IP={msg.server_ip}:{msg.bandwidth_port}, '
                f'GPU={msg.gpu_util:.0f}%, 待处理={msg.queue_len}, 活跃={msg.active_tasks}, '
                f'总负载={self.get_total_load(msg)}'
            )

    def get_total_load(self, status: ServerStatus) -> int:
        """调度使用的总负载 = 待处理 + 活跃。"""
        return status.queue_len + status.active_tasks

    def publish_controller_status(self, node_id: str, trigger_override: Optional[str] = None):
        """发布中央控制器视角下的服务器状态，供监控界面优先显示。"""
        status = self.server_status.get(node_id)
        if status is None:
            return

        msg = ServerStatus()
        msg.node_id = status.node_id
        msg.timestamp = time.time()
        msg.trigger = trigger_override if trigger_override is not None else status.trigger
        msg.server_ip = status.server_ip
        msg.bandwidth_port = int(status.bandwidth_port)
        msg.gpu_util = float(status.gpu_util)
        msg.ram_used_mb = float(status.ram_used_mb)
        msg.ram_total_mb = float(status.ram_total_mb)
        msg.ram_avail_percent = float(status.ram_avail_percent)
        msg.power_mw = float(status.power_mw)
        msg.cpu_util = float(status.cpu_util)
        msg.queue_len = int(status.queue_len)
        msg.active_tasks = int(status.active_tasks)
        msg.total_completed = int(status.total_completed)
        self.controller_status_pub.publish(msg)
    
    def calculate_score(self, status: ServerStatus) -> float:
        """
        计算服务器得分（分数越高越适合接收新任务）
        
        公式：
        Score = w_queue*1/(1+Queue) + w_gpu*(1-GPU%) + w_mem*RAM_avail% + w_power*(1-Power/PowerMax)
        其中 Queue = 待处理任务数 + 活跃任务数
        """
        gpu_util = status.gpu_util / 100.0
        ram_avail = status.ram_avail_percent / 100.0
        queue_load = self.get_total_load(status)
        power_mw = status.power_mw
        
        gpu_score = 1.0 - gpu_util
        mem_score = ram_avail
        queue_score = 1.0 / (1.0 + queue_load)
        power_score = 1.0 - (power_mw / self.power_max) if self.power_max > 0 else 1.0
        
        total_score = (
            self.w_queue * queue_score +
            self.w_gpu * gpu_score +
            self.w_mem * mem_score +
            self.w_power * power_score
        )
        
        return total_score

    def get_queue_update_publisher(self, node_id: str):
        """按服务器动态创建队列更新发布者。"""
        if node_id not in self.queue_update_pubs:
            topic = f'/queue_update/{node_id}'
            self.queue_update_pubs[node_id] = self.create_publisher(QueueUpdate, topic, 10)
        return self.queue_update_pubs[node_id]

    def reserve_server_task(self, node_id: str, task_id: str):
        """
        为被选中的服务器预留一个待处理任务槽位。
        queue_len 表示已分配但尚未开始执行的待处理任务数。
        """
        status = self.server_status.get(node_id)
        if status is not None:
            status.queue_len += 1
            status.timestamp = time.time()
        self.pending_reservations.setdefault(node_id, {})[task_id] = time.time()
        self.publish_controller_status(node_id, trigger_override='controller_reserve')

        msg = QueueUpdate()
        msg.event_type = 'task_assigned'
        msg.task_id = task_id
        msg.delta_queue = 1
        msg.delta_active = 0
        msg.delta_completed = 0
        msg.timestamp = time.time()
        self.get_queue_update_publisher(node_id).publish(msg)

    def consume_server_reservation(self, node_id: str):
        """任务真正开始执行时，消费一条待处理预留记录。"""
        reservations = self.pending_reservations.get(node_id, {})
        if reservations:
            oldest_task_id = min(reservations.items(), key=lambda item: item[1])[0]
            reservations.pop(oldest_task_id, None)
        if not reservations and node_id in self.pending_reservations:
            self.pending_reservations.pop(node_id, None)

    def cleanup_expired_reservations(self):
        """回收长时间未转为 task_start 的预留负载，避免假负载长期残留。"""
        now = time.time()
        for node_id, reservations in list(self.pending_reservations.items()):
            expired_task_ids = [
                task_id
                for task_id, reserved_at in reservations.items()
                if (now - reserved_at) > self.reservation_timeout_sec
            ]
            expired_count = len(expired_task_ids)

            if expired_count > 0:
                for task_id in expired_task_ids:
                    reservations.pop(task_id, None)

                status = self.server_status.get(node_id)
                if status is not None:
                    status.queue_len = max(0, status.queue_len - expired_count)
                    status.timestamp = now
                    self.publish_controller_status(node_id, trigger_override='reservation_timeout')

                for task_id in expired_task_ids:
                    msg = QueueUpdate()
                    msg.event_type = 'reservation_timeout'
                    msg.task_id = task_id
                    msg.delta_queue = -1
                    msg.delta_active = 0
                    msg.delta_completed = 0
                    msg.timestamp = now
                    self.get_queue_update_publisher(node_id).publish(msg)
                self.get_logger().warn(
                    f'回收超时预留负载 [{node_id}]: {expired_count} 个, '
                    f'当前待处理={status.queue_len if status else "unknown"}'
                )

            if not reservations:
                self.pending_reservations.pop(node_id, None)
    
    def get_available_servers(self) -> Dict[str, ServerStatus]:
        """获取所有在线的服务器"""
        current_time = time.time()
        available = {}
        
        for node_id, status in self.server_status.items():
            if current_time - status.timestamp < self.status_timeout:
                available[node_id] = status
        
        return available
    
    def select_best_server(self) -> Optional[str]:
        """选择最优服务器"""
        available = self.get_available_servers()
        
        if not available:
            return None
        
        best_server = None
        best_score = -1.0
        
        for node_id, status in available.items():
            score = self.calculate_score(status)
            self.get_logger().debug(
                f'服务器 {node_id} 得分: {score:.3f}, '
                f'待处理={status.queue_len}, 活跃={status.active_tasks}, 总负载={self.get_total_load(status)}'
            )
            
            if score > best_score:
                best_score = score
                best_server = node_id
        
        return best_server
    
    def on_task_request(self, msg: TaskRequest):
        """收到任务卸载请求"""
        task_id = msg.task_id
        source = msg.source
        
        self.total_requests += 1
        self.get_logger().info(f'收到任务请求: {task_id} (来自 {source}, 模型: {msg.model_name})')
        
        # 做出决策
        decision_start = time.time()
        selected_server = self.select_best_server()
        decision_time = (time.time() - decision_start) * 1000
        
        # 构建决策消息
        decision = OffloadDecision()
        decision.task_id = task_id
        decision.source = source
        decision.decision_time_ms = float(decision_time)
        decision.timestamp = time.time()
        
        if selected_server is None:
            # 没有可用服务器
            self.rejected_requests += 1
            
            decision.status = 'rejected'
            decision.assigned_server = ''
            decision.reject_reason = 'no_available_server'
            decision.server_ip = ''
            decision.bandwidth_port = 0
            decision.server_score = 0.0
            decision.server_gpu_util = 0.0
            decision.server_ram_avail_percent = 0.0
            decision.server_queue_len = 0
            decision.server_power_mw = 0.0
            
            self.get_logger().warn(f'任务 {task_id}: 没有可用服务器！')
        else:
            # 决策成功
            self.accepted_requests += 1
            
            server_status = self.server_status[selected_server]
            score = self.calculate_score(server_status)
            self.reserve_server_task(selected_server, task_id)
            
            decision.status = 'accepted'
            decision.assigned_server = selected_server
            decision.reject_reason = ''
            
            # 关键：返回 server_ip 和 bandwidth_port 供客户端直连
            decision.server_ip = server_status.server_ip
            decision.bandwidth_port = server_status.bandwidth_port
            
            decision.server_score = float(score)
            decision.server_gpu_util = server_status.gpu_util
            decision.server_ram_avail_percent = server_status.ram_avail_percent
            decision.server_queue_len = server_status.queue_len
            decision.server_power_mw = server_status.power_mw
            
            self.get_logger().info(
                f'任务 {task_id} -> {selected_server} '
                f'(IP: {server_status.server_ip}:{server_status.bandwidth_port}, 得分: {score:.3f}, '
                f'待处理={server_status.queue_len}, 活跃={server_status.active_tasks}, '
                f'总负载={self.get_total_load(server_status)})'
            )
        
        # 发布决策结果
        self.decision_pub.publish(decision)
    
    def print_status_summary(self):
        """打印服务器状态摘要"""
        available = self.get_available_servers()
        
        if not available:
            self.get_logger().info('当前没有在线的服务器')
            return
        
        self.get_logger().info('===== 服务器状态 =====')
        for node_id, status in available.items():
            score = self.calculate_score(status)
            self.get_logger().info(
                f'  [{node_id}] IP={status.server_ip}:{status.bandwidth_port}, '
                f'GPU={status.gpu_util:.0f}%, RAM={status.ram_avail_percent:.0f}%, '
                f'待处理={status.queue_len}, 活跃={status.active_tasks}, 总负载={self.get_total_load(status)}, '
                f'功耗={status.power_mw:.0f}mW, 得分={score:.3f}'
            )
        self.get_logger().info(
            f'统计: 总请求={self.total_requests}, '
            f'接受={self.accepted_requests}, 拒绝={self.rejected_requests}'
        )
        self.get_logger().info('======================')


def main(args=None):
    rclpy.init(args=args)
    node = CentralController()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
