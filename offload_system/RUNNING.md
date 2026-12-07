# Offload System Run Guide

This workspace now uses a distributed decision flow by default.

## Default scheduling weights

The server selection score uses:

- `w_queue = 0.45`
- `w_gpu = 0.30`
- `w_mem = 0.15`
- `w_power = 0.10`

Recommended priority order:

1. queue load
2. GPU utilization
3. available RAM
4. power

## Recommended startup order

1. Start each edge server's `bandwidth_server`
2. Start each edge server's `cloud_inference`
3. Start `monitor_dashboard` on a PC or monitoring machine
4. Start each task source's `edge_client`

`central_controller` is kept only as a fallback/compatibility node.

## Example commands

### Edge server

```bash
ros2 run offload_system bandwidth_server --ros-args \
  -p node_id:=orin_1 \
  -p server_ip:=192.168.253.213 \
  -p bandwidth_port:=9921 \
  -p max_active_tasks:=1 \
  -p max_pending_reservations:=10
```

```bash
ros2 run offload_system cloud_inference --ros-args \
  -p node_id:=orin_1 \
  -p device:=cuda
```

### Client

```bash
ros2 run offload_system edge_client --ros-args \
  -p source_id:=pc_1 \
  -p model_type:=alex_net2 \
  -p device:=cpu \
  -p decision_mode:=distributed
```

### Monitor

```bash
ros2 run offload_system monitor_dashboard
```

## Notes

- `max_active_tasks` defaults to `1`
- `max_pending_reservations` defaults to `10`
- `edge_client` uses local server-status caching and retries when a reservation is rejected
- Python 3.8 compatibility matters on some devices; avoid Python 3.9+ only type syntax such as `tuple[bool, str]`

