# Queue update message published by central_controller / cloud_inference
# Used by bandwidth_server to keep pending/active task state in sync

string event_type
string task_id
int32 delta_queue
int32 delta_active
int32 delta_completed
float64 timestamp
