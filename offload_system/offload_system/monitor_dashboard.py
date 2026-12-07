#!/usr/bin/env python3
"""
分布式调度监控面板。

使用 tkinter 构建轻量桌面界面，订阅现有 ROS2 话题并实时展示：
- 边缘服务器状态与调度负载
- 任务请求、决策、推理结果
- 边缘客户端发布的任务阶段事件
"""

import threading
import time
import tkinter as tk
from collections import deque
from tkinter import ttk
from typing import Dict, Any, List

import rclpy
from rclpy.node import Node

from offload_interfaces.msg import (
    OffloadDecision,
    ServerStatus,
    TaskEvent,
    TaskRequest,
    TaskResult,
)


SERVER_TIMEOUT_SEC = 10.0
UI_REFRESH_MS = 500
MAX_EVENT_ROWS = 200


class MonitorDashboardNode(Node):
    """聚合监控面板所需的运行时状态。"""

    def __init__(self):
        super().__init__('monitor_dashboard')

        self.state_lock = threading.Lock()
        self.direct_servers: Dict[str, Dict[str, Any]] = {}
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.events = deque(maxlen=MAX_EVENT_ROWS)

        self.create_subscription(ServerStatus, '/server_status', self.on_direct_server_status, 10)
        self.create_subscription(TaskRequest, '/task_request', self.on_task_request, 10)
        self.create_subscription(OffloadDecision, '/offload_decision', self.on_offload_decision, 10)
        self.create_subscription(TaskResult, '/task_result', self.on_task_result, 10)
        self.create_subscription(TaskEvent, '/task_event', self.on_task_event, 50)

        self.get_logger().info('monitor_dashboard 已启动')

    def append_event(self, category: str, message: str, task_id: str = '', server_id: str = ''):
        with self.state_lock:
            self.events.appendleft({
                'wall_time': time.strftime('%H:%M:%S'),
                'category': category,
                'task_id': task_id,
                'server_id': server_id,
                'message': message,
            })

    def ensure_task(self, task_id: str) -> Dict[str, Any]:
        return self.tasks.setdefault(task_id, {'task_id': task_id})

    def update_server_store(self, store: Dict[str, Dict[str, Any]], msg: ServerStatus, source: str):
        received_at = time.time()
        store[msg.node_id] = {
            'node_id': msg.node_id,
            'server_ip': msg.server_ip,
            'bandwidth_port': msg.bandwidth_port,
            'gpu_util': float(msg.gpu_util),
            'ram_avail_percent': float(msg.ram_avail_percent),
            'power_mw': float(msg.power_mw),
            'cpu_util': float(msg.cpu_util),
            'queue_len': int(msg.queue_len),
            'active_tasks': int(msg.active_tasks),
            'total_completed': int(msg.total_completed),
            'trigger': msg.trigger,
            'last_received_at': received_at,
            'status_source': source,
        }

    def on_direct_server_status(self, msg: ServerStatus):
        with self.state_lock:
            self.update_server_store(self.direct_servers, msg, 'direct')

    def on_task_request(self, msg: TaskRequest):
        with self.state_lock:
            task = self.ensure_task(msg.task_id)
            task.update({
                'source': msg.source,
                'model_name': msg.model_name,
                'request_status': 'requested',
                'request_received_at': time.time(),
            })
        self.append_event('request', f'{msg.task_id} from {msg.source}', task_id=msg.task_id)

    def on_offload_decision(self, msg: OffloadDecision):
        with self.state_lock:
            task = self.ensure_task(msg.task_id)
            task.update({
                'source': msg.source or task.get('source', ''),
                'decision_status': msg.status,
                'assigned_server': msg.assigned_server,
                'decision_server_ip': msg.server_ip,
                'decision_bandwidth_port': msg.bandwidth_port,
                'decision_score': float(msg.server_score),
                'decision_time_ms': float(msg.decision_time_ms),
                'decision_received_at': time.time(),
            })
        self.append_event(
            'decision',
            f'{msg.task_id} -> {msg.assigned_server or "rejected"} ({msg.status})',
            task_id=msg.task_id,
            server_id=msg.assigned_server,
        )

    def on_task_result(self, msg: TaskResult):
        with self.state_lock:
            task = self.ensure_task(msg.task_id)
            task.update({
                'source': msg.source or task.get('source', ''),
                'result_status': msg.status,
                'result_server_id': msg.server_id,
                'partition_point': int(msg.partition_point),
                'bandwidth_mbps': float(msg.bandwidth_mbps),
                'edge_inference_ms': float(msg.edge_inference_ms),
                'cloud_inference_ms': float(msg.cloud_inference_ms),
                'cloud_total_time_ms': float(msg.total_time_ms),
                'prediction_class': msg.prediction_class,
                'prediction_prob': float(msg.prediction_prob),
                'result_error_message': msg.error_message,
                'result_received_at': time.time(),
            })
        summary = f'{msg.task_id} {msg.status}'
        if msg.status == 'completed':
            summary += f' {msg.prediction_class} ({msg.partition_point})'
        self.append_event('result', summary, task_id=msg.task_id, server_id=msg.server_id)

    def on_task_event(self, msg: TaskEvent):
        with self.state_lock:
            task = self.ensure_task(msg.task_id)
            task.update({
                'source': msg.source or task.get('source', ''),
                'stage': msg.stage,
                'task_status': msg.status,
                'server_id': msg.server_id or task.get('server_id', ''),
                'partition_point': int(msg.partition_point) if msg.partition_point else task.get('partition_point', 0),
                'bandwidth_mbps': float(msg.bandwidth_mbps) if msg.bandwidth_mbps else task.get('bandwidth_mbps', 0.0),
                'edge_inference_ms': float(msg.edge_inference_ms) if msg.edge_inference_ms else task.get('edge_inference_ms', 0.0),
                'cloud_inference_ms': float(msg.cloud_inference_ms) if msg.cloud_inference_ms else task.get('cloud_inference_ms', 0.0),
                'end_to_end_ms': float(msg.end_to_end_ms) if msg.end_to_end_ms else task.get('end_to_end_ms', 0.0),
                'prediction_class': msg.prediction_class or task.get('prediction_class', ''),
                'prediction_prob': float(msg.prediction_prob) if msg.prediction_prob else task.get('prediction_prob', 0.0),
                'detail': msg.detail,
                'last_stage_at': time.time(),
            })
        self.append_event(
            'event',
            f'{msg.task_id} {msg.stage} {msg.detail}',
            task_id=msg.task_id,
            server_id=msg.server_id,
        )

    def get_snapshot(self) -> Dict[str, Any]:
        with self.state_lock:
            servers: Dict[str, Dict[str, Any]] = {}
            for node_id, direct in self.direct_servers.items():
                servers[node_id] = direct.copy()
            return {
                'servers': servers,
                'tasks': {key: value.copy() for key, value in self.tasks.items()},
                'events': list(self.events),
            }


class MonitorDashboardApp:
    """tkinter 监控界面。"""

    def __init__(self, node: MonitorDashboardNode):
        self.node = node
        self.root = tk.Tk()
        self.root.title('Integrated Offload Monitor')
        self.root.geometry('1500x900')
        self.root.minsize(1200, 760)
        self.root.configure(bg='#efe9dd')
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

        self.summary_vars = {
            'online_servers': tk.StringVar(value='0'),
            'tasks_requested': tk.StringVar(value='0'),
            'tasks_completed': tk.StringVar(value='0'),
            'tasks_failed': tk.StringVar(value='0'),
            'avg_end_to_end': tk.StringVar(value='0.0 ms'),
        }
        self.server_cards: Dict[str, ttk.LabelFrame] = {}

        self.build_ui()
        self.closed = False

    def build_ui(self):
        style = ttk.Style()
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('Card.TLabelframe', background='#fffdf8')
        style.configure('Card.TLabelframe.Label', font=('Segoe UI', 11, 'bold'))
        style.configure('Heading.TLabel', font=('Segoe UI', 16, 'bold'), background='#efe9dd')
        style.configure('Muted.TLabel', font=('Segoe UI', 10), background='#efe9dd')

        top = ttk.Frame(self.root, padding=16)
        top.pack(fill=tk.X)

        ttk.Label(top, text='Integrated Offload Monitor', style='Heading.TLabel').pack(anchor='w')
        ttk.Label(
            top,
            text='分布式调度桌面监控面板：服务器状态、任务流程与推理结果实时展示',
            style='Muted.TLabel'
        ).pack(anchor='w', pady=(4, 12))

        summary = ttk.Frame(top)
        summary.pack(fill=tk.X)
        for title, key in [
            ('在线服务器', 'online_servers'),
            ('任务请求', 'tasks_requested'),
            ('已完成', 'tasks_completed'),
            ('失败/拒绝', 'tasks_failed'),
            ('平均端到端', 'avg_end_to_end'),
        ]:
            card = ttk.LabelFrame(summary, text=title, style='Card.TLabelframe', padding=12)
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
            ttk.Label(card, textvariable=self.summary_vars[key], font=('Segoe UI', 18, 'bold')).pack(anchor='center')

        body = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))

        left = ttk.Frame(body, padding=(0, 0, 12, 0))
        right = ttk.Frame(body)
        body.add(left, weight=2)
        body.add(right, weight=5)

        self.server_panel = ttk.LabelFrame(left, text='服务器状态', style='Card.TLabelframe', padding=12)
        self.server_panel.pack(fill=tk.BOTH, expand=True)

        task_panel = ttk.LabelFrame(right, text='任务明细', style='Card.TLabelframe', padding=12)
        task_panel.pack(fill=tk.BOTH, expand=True)

        columns = (
            'task_id', 'source', 'stage', 'status', 'server', 'partition',
            'bandwidth', 'edge_ms', 'cloud_ms', 'e2e_ms', 'prediction'
        )
        self.task_tree = ttk.Treeview(task_panel, columns=columns, show='headings', height=18)
        headings = {
            'task_id': '任务',
            'source': '来源',
            'stage': '阶段',
            'status': '状态',
            'server': '服务器',
            'partition': '分割点',
            'bandwidth': '带宽(MB/s)',
            'edge_ms': '边缘(ms)',
            'cloud_ms': '云端(ms)',
            'e2e_ms': '端到端(ms)',
            'prediction': '结果',
        }
        widths = {
            'task_id': 90,
            'source': 110,
            'stage': 140,
            'status': 90,
            'server': 100,
            'partition': 80,
            'bandwidth': 100,
            'edge_ms': 90,
            'cloud_ms': 90,
            'e2e_ms': 110,
            'prediction': 150,
        }
        for column in columns:
            self.task_tree.heading(column, text=headings[column])
            self.task_tree.column(column, width=widths[column], anchor=tk.CENTER)
        self.task_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        task_scroll = ttk.Scrollbar(task_panel, orient=tk.VERTICAL, command=self.task_tree.yview)
        task_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.task_tree.configure(yscrollcommand=task_scroll.set)

        bottom = ttk.LabelFrame(self.root, text='最近事件', style='Card.TLabelframe', padding=12)
        bottom.pack(fill=tk.BOTH, expand=False, padx=16, pady=(0, 16))

        event_columns = ('time', 'category', 'task_id', 'server_id', 'message')
        self.event_tree = ttk.Treeview(bottom, columns=event_columns, show='headings', height=8)
        for column, title, width in [
            ('time', '时间', 90),
            ('category', '类别', 90),
            ('task_id', '任务', 90),
            ('server_id', '服务器', 90),
            ('message', '详情', 860),
        ]:
            self.event_tree.heading(column, text=title)
            self.event_tree.column(column, width=width, anchor=tk.W if column == 'message' else tk.CENTER)
        self.event_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        event_scroll = ttk.Scrollbar(bottom, orient=tk.VERTICAL, command=self.event_tree.yview)
        event_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.event_tree.configure(yscrollcommand=event_scroll.set)

    def run(self):
        self.refresh_ui()
        self.root.mainloop()

    def on_close(self):
        self.closed = True
        self.root.destroy()

    def refresh_ui(self):
        snapshot = self.node.get_snapshot()
        self.render_summary(snapshot)
        self.render_servers(snapshot['servers'])
        self.render_tasks(snapshot['tasks'])
        self.render_events(snapshot['events'])
        if not self.closed:
            self.root.after(UI_REFRESH_MS, self.refresh_ui)

    def render_summary(self, snapshot: Dict[str, Any]):
        now = time.time()
        servers = snapshot['servers']
        tasks = snapshot['tasks']

        online_servers = sum(
            1 for server in servers.values()
            if (now - server.get('last_received_at', 0.0)) <= SERVER_TIMEOUT_SEC
        )
        completed = sum(
            1 for task in tasks.values()
            if task.get('task_status') == 'completed' or task.get('result_status') == 'completed'
        )
        failed = sum(
            1 for task in tasks.values()
            if task.get('task_status') in {'failed', 'rejected'} or
            task.get('result_status') in {'failed', 'rejected'}
        )
        e2e_values = [
            float(task.get('end_to_end_ms', 0.0))
            for task in tasks.values()
            if float(task.get('end_to_end_ms', 0.0)) > 0
        ]
        avg_e2e = (sum(e2e_values) / len(e2e_values)) if e2e_values else 0.0

        self.summary_vars['online_servers'].set(str(online_servers))
        self.summary_vars['tasks_requested'].set(str(len(tasks)))
        self.summary_vars['tasks_completed'].set(str(completed))
        self.summary_vars['tasks_failed'].set(str(failed))
        self.summary_vars['avg_end_to_end'].set(f'{avg_e2e:.1f} ms')

    def render_servers(self, servers: Dict[str, Dict[str, Any]]):
        for child in list(self.server_panel.winfo_children()):
            child.destroy()

        now = time.time()
        if not servers:
            ttk.Label(self.server_panel, text='尚未收到服务器状态', font=('Segoe UI', 11)).pack(anchor='w')
            return

        for node_id in sorted(servers.keys()):
            server = servers[node_id]
            total_load = int(server.get('queue_len', 0)) + int(server.get('active_tasks', 0))
            age = now - float(server.get('last_received_at', 0.0))
            online = age <= SERVER_TIMEOUT_SEC

            card = ttk.LabelFrame(
                self.server_panel,
                text=f'{node_id}  {"ONLINE" if online else "STALE"}',
                style='Card.TLabelframe',
                padding=10,
            )
            card.pack(fill=tk.X, pady=(0, 10))

            rows = [
                f'地址: {server.get("server_ip", "-")}:{server.get("bandwidth_port", 0)}',
                f'GPU: {server.get("gpu_util", 0.0):.0f}%   RAM可用: {server.get("ram_avail_percent", 0.0):.0f}%',
                f'功耗: {server.get("power_mw", 0.0):.0f} mW   CPU: {server.get("cpu_util", 0.0):.0f}%',
                f'待处理: {server.get("queue_len", 0)}   活跃: {server.get("active_tasks", 0)}   总负载: {total_load}',
                f'累计完成: {server.get("total_completed", 0)}   触发: {server.get("trigger", "-")}   最近上报: {age:.1f}s 前',
            ]
            for row in rows:
                ttk.Label(card, text=row, font=('Segoe UI', 10)).pack(anchor='w', pady=1)

    def render_tasks(self, tasks: Dict[str, Dict[str, Any]]):
        for item in self.task_tree.get_children():
            self.task_tree.delete(item)

        def task_sort_key(item):
            task = item[1]
            return (
                float(task.get('request_received_at', 0.0)),
                item[0],
            )

        sorted_tasks = sorted(tasks.items(), key=task_sort_key, reverse=True)
        for task_id, task in sorted_tasks:
            server_id = task.get('server_id') or task.get('result_server_id') or task.get('assigned_server', '')
            status = task.get('task_status') or task.get('result_status') or task.get('decision_status') or task.get('request_status', '')
            prediction = task.get('prediction_class', '')
            if prediction:
                prediction = f"{prediction} ({float(task.get('prediction_prob', 0.0)):.2%})"
            self.task_tree.insert(
                '',
                tk.END,
                values=(
                    task_id,
                    task.get('source', ''),
                    task.get('stage', ''),
                    status,
                    server_id,
                    task.get('partition_point', 0),
                    f"{float(task.get('bandwidth_mbps', 0.0)):.2f}" if task.get('bandwidth_mbps') else '-',
                    f"{float(task.get('edge_inference_ms', 0.0)):.1f}" if task.get('edge_inference_ms') else '-',
                    f"{float(task.get('cloud_inference_ms', 0.0)):.1f}" if task.get('cloud_inference_ms') else '-',
                    f"{float(task.get('end_to_end_ms', 0.0)):.1f}" if task.get('end_to_end_ms') else '-',
                    prediction or task.get('detail', ''),
                )
            )

    def render_events(self, events: List[Dict[str, Any]]):
        for item in self.event_tree.get_children():
            self.event_tree.delete(item)

        for event in events[:MAX_EVENT_ROWS]:
            self.event_tree.insert(
                '',
                tk.END,
                values=(
                    event.get('wall_time', ''),
                    event.get('category', ''),
                    event.get('task_id', ''),
                    event.get('server_id', ''),
                    event.get('message', ''),
                )
            )


def main(args=None):
    rclpy.init(args=args)
    node = MonitorDashboardNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = MonitorDashboardApp(node)
    try:
        app.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
