# 服务器状态消息 - 由 bandwidth_server 发布

string node_id              # 服务器节点ID，如 "orin_2"
float64 timestamp           # 时间戳
string trigger              # 触发原因: "startup", "periodic", "task_start", "task_end"

# 网络信息（关键：用于客户端直连）
string server_ip            # 服务器IP地址
int32 bandwidth_port        # 带宽测量端口

# 硬件指标（从 tegrastats 获取）
float64 gpu_util            # GPU 利用率 (0-100)
float64 ram_used_mb         # 已用内存 (MB)
float64 ram_total_mb        # 总内存 (MB)
float64 ram_avail_percent   # 可用内存百分比 (0-100)
float64 power_mw            # 功耗 (毫瓦)
float64 cpu_util            # CPU 利用率 (0-100)

# 应用层指标
int32 queue_len             # 已分配但尚未开始执行的待处理任务数
int32 active_tasks          # 正在执行的任务数
int32 total_completed       # 已完成的任务总数
