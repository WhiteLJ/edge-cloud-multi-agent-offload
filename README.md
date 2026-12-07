# 面向端边协同的多智能体系统资源动态分配与管理系统平台

基于 **ROS 2 + PyTorch** 实现的端边协同深度神经网络（DNN）动态推理与分布式任务卸载平台。系统面向多客户端（PC / 端侧设备）与多边缘计算节点（NVIDIA Jetson Orin Nano）组成的异构集群，结合 **多指标动态资源评分调度** 与 **Neurosurgeon 逐层动态切分算法**，实现计算任务在端边节点间的自适应分配、协同推理与实时可视化管理。

## 目录结构

```text
.
├── offload_interfaces/   # 自定义消息包（ROS 2 接口定义）
├── offload_system/       # 调度与推理系统（核心 ROS 2 节点与桌面监控面板）
├── neur_utils/           # 模型库（DNN 网络结构、预训练权重、时延预测器与测速工具）
└── README.md             # 项目说明文档
```

## 核心功能

1. **边缘节点状态感知与资源监控**
   - `bandwidth_server` 节点运行在各 Jetson Orin Nano 上，通过 `tegrastats_parser` 实时采集 GPU 利用率（`GR3D_FREQ`）、可用内存、整机功耗（`VDD_IN`）和 CPU 利用率，并结合本机队列与活跃任务数向 `/server_status` 广播节点状态。
2. **分布式多指标动态调度与准入控制**
   - 客户端默认采用**分布式调度模式**（`decision_mode:=distributed`），基于本地缓存的节点状态按加权公式择优选服：
     $$\text{Score} = 0.45 \cdot \frac{1}{1 + Q_{\text{total}}} + 0.30 \cdot \left(1 - \frac{\text{GPU}\%}{100}\right) + 0.15 \cdot \frac{\text{RAM}_{\text{avail}}\%}{100} + 0.10 \cdot \left(1 - \frac{P}{15000\,\text{mW}}\right)$$
     其中 $Q_{\text{total}} = \text{queue\_len} + \text{active\_tasks}$，权重优先级依次为：**队列负载 > GPU 利用率 > 可用内存 > 功耗**。
   - 目标服务器通过 TCP 预留握手实施并发准入控制（默认 `max_active_tasks=1`、`max_pending_reservations=10`）；若被拒绝，客户端自动对该节点冷却并重试其他可用节点。
   - 保留 `central_controller` 节点，支持切换回集中式调度模式用于对照实验。
3. **基于 Neurosurgeon 的 DNN 逐层动态切分与端边协同推理**
   - 客户端与选定边缘节点实时探测网络带宽，边缘节点结合回归时延预测模型（`neur_utils/predictor/`）遍历候选切分点，选择「端侧计算时延 + 中间特征传输时延 + 边侧计算时延」总和最小的分割层 `partition_point`。
   - `edge_client` 在本地完成前半段推理并将中间特征张量发送至 `/neurosurgeon/{node_id}`，`cloud_inference` 在边缘 GPU 上完成剩余网络层推理并返回 `/task_result`。
4. **实时可视化监控与全链路追踪**
   - `monitor_dashboard` 提供基于 `tkinter` 的轻量桌面监控面板，实时展示在线节点状态、任务生命周期阶段、分割点、带宽、端/边/端到端延迟及推理结果。
   - `edge_client` 记录每个任务各阶段的高精度单调时钟耗时，自动追加写入 `task_traces.jsonl` 便于实验分析。

## 运行环境

### 硬件环境
- **端侧任务源（客户端 / 监控机）**：Linux PC（默认使用 CPU 运行前端推理及监控界面）
- **边缘计算节点**：1 台或多台 NVIDIA Jetson Orin Nano（启用 CUDA 运行后半段推理，通过 `tegrastats` 采集硬件指标）
- **网络环境**：所有节点处于同一局域网，且配置相同的 `ROS_DOMAIN_ID`

### 软件依赖
- **操作系统**：Ubuntu（适配 ROS 2 与 Jetson JetPack 环境）
- **通信框架**：ROS 2（使用 `colcon` 构建 `ament_cmake` / `ament_python` 功能包）
- **Python 版本**：Python 3.8+（代码保持 Python 3.8 语法兼容）
- **主要 Python 库**：`torch`、`torchvision`、`numpy`、`Pillow`、`scikit-learn`、`joblib`、`tkinter`（监控面板用）
- **系统权限**：Jetson Orin Nano 上运行 `bandwidth_server` 需具备 `sudo tegrastats` 执行权限（建议配置免密）

### 部署前注意事项
- 将本仓库下的 `offload_interfaces`、`offload_system`、`neur_utils` 放入 ROS 2 工作空间的 `src/` 目录中。
- 在 `neur_utils/images/` 目录下放入待测试图片（`.jpg` / `.png`）。
- 核对以下文件中的路径配置，使其与实际工作空间路径一致：
  - `offload_system/offload_system/bandwidth_server.py`（`NEUR_UTILS_PATH`、`MODEL_PATH`）
  - `offload_system/offload_system/cloud_inference.py`（`NEUR_UTILS_PATH`、`MODEL_PATH`）
  - `offload_system/offload_system/edge_client.py`（`NEUR_UTILS_PATH`、`MODEL_PATH`、`IMAGE_FOLDER`）

## 操作指令及顺序

### 0. 编译工作空间（在各节点 ROS 2 工作空间根目录执行）

```bash
colcon build --packages-select offload_interfaces offload_system
source install/setup.bash
```

### 1. 默认分布式模式启动顺序

按 **边缘服务器（`bandwidth_server` → `cloud_inference`）→ 监控面板 → 客户端** 的顺序依次启动：

#### 第 1 步：在每台边缘服务器（Orin Nano）上启动 `bandwidth_server`

```bash
ros2 run offload_system bandwidth_server --ros-args \
  -p node_id:=orin_1 \
  -p server_ip:=192.168.253.213 \
  -p bandwidth_port:=9921 \
  -p max_active_tasks:=1 \
  -p max_pending_reservations:=10
```

> 多台边缘服务器部署时，分别为每台设备设置唯一的 `node_id`（如 `orin_2`）、对应的本机 `server_ip` 和 `bandwidth_port`。

#### 第 2 步：在每台边缘服务器（Orin Nano）上启动 `cloud_inference`

```bash
ros2 run offload_system cloud_inference --ros-args \
  -p node_id:=orin_1 \
  -p device:=cuda
```

> 注意：`node_id` 必须与同机 `bandwidth_server` 保持一致。

#### 第 3 步：在 PC / 监控机上启动 `monitor_dashboard`

```bash
ros2 run offload_system monitor_dashboard
```

> 确认监控面板左侧已显示各边缘节点状态为 `ONLINE` 后再启动客户端。

#### 第 4 步：在各任务源客户端上启动 `edge_client`

```bash
ros2 run offload_system edge_client --ros-args \
  -p source_id:=pc_1 \
  -p model_type:=alex_net2 \
  -p device:=cpu \
  -p decision_mode:=distributed
```

> 客户端默认在启动 3 秒后自动开始发送任务（默认共 20 个任务、间隔 1000ms），可通过额外参数调整：
> - `-p num_tasks:=20`：发送任务总数
> - `-p task_interval_ms:=1000`：任务发送间隔（毫秒）
> - `-p trace_output_path:=task_traces.jsonl`：任务链路日志输出路径
> - `-p bandwidth_cache_ttl_sec:=4.0`：带宽与分割点缓存有效期（秒）
> - `-p w_queue:=0.45 -p w_gpu:=0.30 -p w_mem:=0.15 -p w_power:=0.10`：多指标调度权重

### 2. 集中式兼容模式（可选对照实验）

如需使用集中式中央控制器进行调度：

1. 先完成上述 **第 1、2、3 步**；
2. 启动中央控制器：
   ```bash
   ros2 run offload_system central_controller
   ```
3. 第 4 步启动客户端时指定 `-p decision_mode:=centralized`：
   ```bash
   ros2 run offload_system edge_client --ros-args \
     -p source_id:=pc_1 \
     -p model_type:=alex_net2 \
     -p device:=cpu \
     -p decision_mode:=centralized
   ```
