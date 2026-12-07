#!/usr/bin/env python3
"""
云端推理节点 - 运行在 Orin Nano 上（独立进程）

基于原始 service_member_function.py，添加：
1. 任务开始时发布 QueueUpdate 通知 bandwidth_server
2. 任务结束时发布 QueueUpdate 通知 bandwidth_server

功能：
1. 订阅 /neurosurgeon/{node_id} 接收边缘端推理结果
2. 执行云端推理（使用 GPU）
3. 发布推理结果到 /task_result
4. 发布队列更新到 /queue_update/{node_id}
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
import sys
import time
import copy
import numpy
import torch
import torch.nn.functional as F
from typing import Any, Dict, Tuple

# ==================== 配置区域（如需修改路径，请在此处修改） ====================
# neur_utils 目录路径
NEUR_UTILS_PATH = "/home/ubuntu/Program/distributed_offload_ws/src/neur_utils"

# 模型权重文件路径
MODEL_PATH = "/home/ubuntu/Program/distributed_offload_ws/src/neur_utils/models/alexnet-catvsdog_flatten.pth"

# 默认配置
DEFAULT_NODE_ID = "orin_1"
DEFAULT_DEVICE = "cuda"  # Orin Nano 使用 GPU
# ============================================================================

# 添加 neur_utils 到路径
if NEUR_UTILS_PATH not in sys.path:
    sys.path.insert(0, NEUR_UTILS_PATH)

from utils.inference_utils import model_partition, warmUp, recordTime, get_dnn_model

# 自定义消息
from offload_interfaces.msg import NeurosurgeonData, TaskResult, QueueUpdate


class CloudInference(Node):
    """
    云端推理节点
    
    基于原始 service_member_function.py 的 MinimalSubscriber，添加：
    - 发布 QueueUpdate 通知 bandwidth_server 队列变化
    
    订阅的 Topic:
        /neurosurgeon/{node_id} (NeurosurgeonData): 边缘端推理结果
        
    发布的 Topic:
        /task_result (TaskResult): 推理结果
        /queue_update/{node_id} (QueueUpdate): 队列更新（通知 bandwidth_server）
    """
    
    def __init__(self):
        super().__init__('cloud_inference')
        
        # ========== 参数声明 ==========
        self.declare_parameter('node_id', DEFAULT_NODE_ID)
        self.declare_parameter('device', DEFAULT_DEVICE)
        
        self.node_id = self.get_parameter('node_id').get_parameter_value().string_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        
        # ========== QoS 配置（与原代码一致）==========
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1000
        )
        
        # ========== 订阅者 ==========
        neurosurgeon_topic = f'/neurosurgeon/{self.node_id}'
        self.subscription = self.create_subscription(
            NeurosurgeonData,
            neurosurgeon_topic,
            self.neurosurgeon_callback,
            qos_profile=qos_profile
        )
        
        # ========== 发布者 ==========
        self.result_pub = self.create_publisher(TaskResult, '/task_result', 10)
        self.base_models: Dict[str, Any] = {}
        self.cloud_model_cache: Dict[Tuple[str, int], Any] = {}
        self.cloud_model_warmed = set()
        
        # 队列更新发布者（通知 bandwidth_server）
        queue_update_topic = f'/queue_update/{self.node_id}'
        self.queue_update_pub = self.create_publisher(QueueUpdate, queue_update_topic, 10)
        
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'云端推理节点 [{self.node_id}] 已启动')
        self.get_logger().info(f'  - 订阅 Topic: {neurosurgeon_topic}')
        self.get_logger().info(f'  - 推理设备: {self.device}')
        self.get_logger().info(f'  - 发布队列更新: {queue_update_topic}')
        self.get_logger().info('=' * 60)
    
    def get_base_model(self, model_type: str):
        model = self.base_models.get(model_type)
        if model is None:
            model = get_dnn_model(model_type)
            if model_type == "alex_net2":
                model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
            model.eval()
            self.base_models[model_type] = model
        return model

    def get_cloud_model(self, model_type: str, partition_point: int):
        cache_key = (model_type, partition_point)
        cloud_model = self.cloud_model_cache.get(cache_key)
        if cloud_model is None:
            model_copy = copy.deepcopy(self.get_base_model(model_type))
            _, cloud_model = model_partition(model_copy, partition_point)
            cloud_model = cloud_model.to(self.device)
            cloud_model.eval()
            self.cloud_model_cache[cache_key] = cloud_model
        return cloud_model

    def publish_queue_update(
        self, event_type: str, task_id: str, delta_queue: int, delta_active: int, delta_completed: int
    ):
        """
        发布队列更新（通知 bandwidth_server）
        
        Args:
            event_type: 事件类型 ("task_start"、"task_end")
            delta_queue: 待处理队列长度变化量
            delta_active: 活跃任务变化量
            delta_completed: 完成任务变化量
        """
        msg = QueueUpdate()
        msg.event_type = event_type
        msg.task_id = task_id
        msg.delta_queue = delta_queue
        msg.delta_active = delta_active
        msg.delta_completed = delta_completed
        msg.timestamp = time.time()
        
        self.queue_update_pub.publish(msg)
        self.get_logger().debug(f'发布队列更新: {event_type}')
    
    def neurosurgeon_callback(self, msg: NeurosurgeonData):
        """
        收到边缘端推理结果，执行云端推理
        
        流程与原 service_member_function.py 完全一致，添加队列更新
        """
        task_id = msg.task_id
        start_time = time.time()
        task_end_published = False
        
        self.get_logger().info(f'收到推理任务: {task_id}, 模型: {msg.model_type}, 分割点: {msg.partition_point}')
        
        # 任务开始时：一个待处理任务转为活跃任务
        self.publish_queue_update(
            "task_start", task_id, delta_queue=-1, delta_active=1, delta_completed=0
        )
        
        try:
            # 1. 从字节流恢复 numpy（与原代码完全一致）
            edge_output_bytes = bytes(msg.edge_output_bytes)
            edge_output_shape = tuple(msg.edge_output_shape)
            edge_output_dtype = numpy.dtype(msg.edge_output_dtype)
            np_array = numpy.frombuffer(edge_output_bytes, dtype=edge_output_dtype).reshape(edge_output_shape).copy()
            
            # 2. 转换为 PyTorch 张量
            edge_output = torch.from_numpy(np_array)
            if self.device == "cuda" and torch.cuda.is_available():
                edge_output = edge_output.cuda()
            
            # 3. 加载完整模型并切分（与原代码完全一致）
            model_type = msg.model_type
            partition_point = msg.partition_point
            cache_key = (model_type, partition_point)
            cloud_model = self.get_cloud_model(model_type, partition_point)
            if cache_key not in self.cloud_model_warmed:
                warmUp(cloud_model, edge_output, self.device)
                self.cloud_model_warmed.add(cache_key)
            cloud_output, cloud_latency = recordTime(
                cloud_model, edge_output, self.device,
                epoch_cpu=30 if self.device == "cpu" else 0,
                epoch_gpu=1 if self.device == "cuda" else 0
            )

            pred_class = ""
            pred_prob = 0.0

            if model_type == "alex_net2":
                classes = ("cat", "dog")
                prob = F.softmax(cloud_output, dim=1)
                _, predicted = torch.max(cloud_output.data, 1)
                pred_class = classes[predicted.item()]
                pred_prob = prob[0][predicted.item()].item()

            self.get_logger().info(f'Prediction: {pred_class} ({pred_prob:.2%})')
            self.get_logger().info(f'Cloud inference done: {cloud_latency:.2f}ms')

            result = TaskResult()
            result.task_id = task_id
            result.source = msg.source
            result.server_id = self.node_id
            result.status = 'completed'
            result.error_message = ''
            result.cloud_inference_ms = float(cloud_latency)
            result.edge_inference_ms = msg.edge_inference_ms
            result.total_time_ms = (time.time() - start_time) * 1000
            result.partition_point = msg.partition_point
            result.bandwidth_mbps = msg.bandwidth_mbps
            result.prediction_class = pred_class
            result.prediction_prob = pred_prob
            result.timestamp = time.time()

            # Try to settle queue state before the client receives the final result.
            self.publish_queue_update(
                "task_end", task_id, delta_queue=0, delta_active=-1, delta_completed=1
            )
            task_end_published = True
            self.result_pub.publish(result)

            self.get_logger().info(f'================ Completed {model_type} on cloud ================')
            return

            model = get_dnn_model(model_type)
            if model_type == "alex_net2":
                model.load_state_dict(torch.load(MODEL_PATH))
            model.eval()
            
            partition_point = msg.partition_point
            _, cloud_model = model_partition(model, partition_point)
            cloud_model = cloud_model.to(self.device)
            cloud_model.eval()
            
            # 4. 云侧推理
            warmUp(cloud_model, edge_output, self.device)
            cloud_output, cloud_latency = recordTime(
                cloud_model, edge_output, self.device,
                epoch_cpu=30 if self.device == "cpu" else 0,
                epoch_gpu=1 if self.device == "cuda" else 0
            )
            
            # 5. 后处理（与原代码完全一致）
            pred_class = ""
            pred_prob = 0.0
            
            if model_type == "alex_net2":
                classes = ("cat", "dog")
                prob = F.softmax(cloud_output, dim=1)
                _, predicted = torch.max(cloud_output.data, 1)
                pred_class = classes[predicted.item()]
                pred_prob = prob[0][predicted.item()].item()
            
            self.get_logger().info(f'预测结果: {pred_class} (概率: {pred_prob:.2%})')
            self.get_logger().info(f'云端推理完成: {cloud_latency:.2f}ms')
            
            # 6. 发布结果
            result = TaskResult()
            result.task_id = task_id
            result.source = msg.source
            result.server_id = self.node_id
            result.status = 'completed'
            result.error_message = ''
            result.cloud_inference_ms = float(cloud_latency)
            result.edge_inference_ms = msg.edge_inference_ms
            result.total_time_ms = (time.time() - start_time) * 1000
            result.partition_point = msg.partition_point
            result.bandwidth_mbps = msg.bandwidth_mbps
            result.prediction_class = pred_class
            result.prediction_prob = pred_prob
            result.timestamp = time.time()
            
            self.result_pub.publish(result)
            
            self.get_logger().info(f'================{model_type} 在服务器端完成推理=================')
            
        except Exception as e:
            self.get_logger().error(f'云端推理失败: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())
            
            # 发布错误结果
            result = TaskResult()
            result.task_id = task_id
            result.source = msg.source
            result.server_id = self.node_id
            result.status = 'failed'
            result.error_message = str(e)
            result.timestamp = time.time()

            self.publish_queue_update(
                "task_end", task_id, delta_queue=0, delta_active=-1, delta_completed=1
            )
            task_end_published = True
            self.result_pub.publish(result)
        
        finally:
            # Fallback in case an exception happened before we could settle queue state.
            if not task_end_published:
                self.publish_queue_update(
                    "task_end", task_id, delta_queue=0, delta_active=-1, delta_completed=1
                )


def main(args=None):
    rclpy.init(args=args)
    node = CloudInference()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
