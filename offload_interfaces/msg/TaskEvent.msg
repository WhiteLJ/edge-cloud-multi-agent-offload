# 任务事件消息 - 用于监控面板实时展示任务阶段与关键指标

string task_id
string source
string stage                # request_sent / decision_received / bandwidth_measured / edge_inference_done / intermediate_sent / result_received / rejected / failed
string status               # processing / completed / failed / rejected
string server_id
int32 partition_point
float64 bandwidth_mbps
float64 edge_inference_ms
float64 cloud_inference_ms
float64 end_to_end_ms
string prediction_class
float64 prediction_prob
string detail
float64 timestamp
