# 任务请求消息 - 由 edge_client 发布

string task_id              # 任务ID，如 "task_001"
string source               # 来源设备ID
string task_type            # 任务类型，如 "dnn_inference"
string model_name           # 模型名称，如 "alex_net2"
int32[] input_shape         # 输入形状，如 [1, 3, 227, 227]
int32 input_size_bytes      # 输入数据大小（字节）
float64 timestamp           # 时间戳
