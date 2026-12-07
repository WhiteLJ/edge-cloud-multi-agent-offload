import time
import sys
sys.path.append(f'/home/fangxq/mycode/neur_ros2/install/py_pubsub/lib/python3.10/site-packages')
import torch
import pickle
from multiprocessing import Process
sys.path.append(f'/home/fangxq/mycode/neur_ros2/src/py_pubsub/neur_utils/')
from net import net_utils
from apscheduler.schedulers.blocking import BlockingScheduler
import multiprocessing


class MonitorClient(Process):
    """
        边缘端(客户端)的监视器，其工作流程如下：通过定时机制每隔一段时间测量一次
        1. 生成数据并发送给服务端，由服务端记录时间
        2. 获取数据的传输时延，使用进程通信 -> 供边缘端进行模型划分
    """

    def __init__(self, ip, bandwidth_value, port=9922, interval=3):
        super(MonitorClient, self).__init__()
        self.ip = ip
        self.bandwidth_value = bandwidth_value
        self.port = port
        self.interval = interval

    def start_client(self) -> None:
        # 传入的数据大小
        data = torch.rand((1, 3, 227, 227))
        while True:
            try:
                # 与服务端进行连接,不成功的话就一直尝试
                conn = net_utils.get_socket_client(self.ip, self.port)
                # 发送测试数据
                net_utils.send_data(conn, data, "data", show=False)
                # 插入一个break消息 防止粘包现象
                net_utils.send_short_data(conn, "break", show=False)
                # 接收到回应的带宽后，将带宽存入到共享内存后就退出循环
                latency = net_utils.get_short_data(conn)
                if latency is not None:
                    # 存入带宽数据
                    self.bandwidth_value.value = latency
                    # 关闭连接
                    net_utils.close_conn(conn)
                    break
                time.sleep(1)
            except ConnectionRefusedError:
                pass
                # print("[Errno 61] Connection refused, try again.")

    def schedular(self):
        # 使用定时机制 每隔一段时间后监测带宽
        # 创建调度器
        scheduler = BlockingScheduler()
        # 添加任务,测试间隔是3秒钟
        scheduler.add_job(self.start_client, 'interval', seconds=self.interval)
        scheduler.start()

    def run(self) -> None:
        self.schedular()
        self.start_client()


if __name__ == '__main__':
    # IP
    ip = "127.0.0.1"
    # 多进程共享的一个变量
    bandwidth_value = multiprocessing.Value('d', 0.0)
    # 测试
    monitor_cli = MonitorClient(ip=ip, bandwidth_value=bandwidth_value)
    monitor_cli.start()
    monitor_cli.join()
