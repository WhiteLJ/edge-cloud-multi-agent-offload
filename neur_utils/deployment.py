import pickle
import torch
from utils import inference_utils
from predictor import predictor_utils
from net import net_utils


def get_layer(model, point):
    """
    获取模型的分割点,传入的point是切割的位置信息,该位置的前方是edge边缘端的代码
    """
    if point == 0:
        layer = None
    else:
        layer = model[point - 1]
    return layer


def get_input(model_type, HW):
    """
    根据传入的高度和宽度生成相应的pytorch数据 -> torch(1,3,227,227)
    :param HW: HW表示输入的高度和宽度
    :return: torch数据
    """
    if model_type == "sem_exp":
        return torch.rand(size=(1, 24, HW, HW), requires_grad=False)
    else:
        return torch.rand(size=(1, 3, HW, HW), requires_grad=False)


def neuron_surgeon_deployment(
    model, model_type, network_type, define_speed, show=False
):
    """
    为DNN模型选取最优划分点
    :param model: DNN模型
    :param network_type: wifi
    :param define_speed: bandwidth
    :param show: 是否展示
    :return: 选取的最优partition_point
    """
    res_lat = None
    res_index = None
    res_layer_index = None
    # 预测器字典
    predictor_dict = {}
    # 标记layer顺序 - 指no-skip layer
    layer_index = 0
    # len(model)可以获取model的模型层数, AlexNet2的层数是22层，
    # 因为层数是从0开始的所以分割为层为22的意义是边缘端运行前0-21层也就是所有的22层模型
    for index in range(len(model) + 1):
        # 如果分割层是0或者是一些不重要的层的话直接进入下一次循环
        if index != 0 and predictor_utils.skip_layer(model[index - 1]):
            continue
        if model_type == "alex_net2":
            # 模型所要求传入的数据的Size
            x = get_input(model_type, HW=227)
        elif model_type == "sem_exp":
            # 模型所要求传入的数据的Size
            x = get_input(model_type, HW=240)
        else:
            x = get_input(model_type, HW=224)
        # index = 0的话边缘端的模型edge_model是None
        # index = len(model) 的话云端的模型cloud_model是None
        # 分割模型
        edge_model, cloud_model = inference_utils.model_partition(model, index)
        # 预估边缘智能端的时延
        edge_lat = predictor_utils.predict_model_latency(
            x, edge_model, device="edge", predictor_dict=predictor_dict
        )
        # print(edge_model)
        # 模拟获取edge_model处理过后的数据大小
        x = edge_model(x)
        # 预估传输延迟的大小,网络模式是WIFI
        transport_size = len(pickle.dumps(x))
        # define_speed是之前测试得到的带宽，network_type是wifi
        speed = net_utils.get_speed(network_type=network_type, bandwidth=define_speed)
        # 传输的延迟
        transmission_lat = transport_size / speed
        # if index == len(model):
        #     transmission_lat = 0.0
        # 预估云端的延迟
        cloud_lat = predictor_utils.predict_model_latency(
            x, cloud_model, device="cloud", predictor_dict=predictor_dict
        )
        # 计算整体的延迟大小
        total_lat = edge_lat + transmission_lat + cloud_lat
        # 获取当前的分割层
        now_layer = get_layer(model, index)
        # 显示每一个层分割的时候的延迟
        if show:
            print(
                f"index {layer_index + 1} - layer : {now_layer} \n"
                f"edge latency : {edge_lat:.2f} ms , transmit latency : {transmission_lat:.2f} ms , "
                f"cloud latency : {cloud_lat:.2f} ms , total latency : {total_lat:.2f} ms"
            )
            print(
                "----------------------------------------------------------------------------------------------------------"
            )

        #   记录是否是最优的分割点
        if res_lat is None or total_lat < res_lat:
            res_lat = total_lat
            res_index = index
            res_layer_index = layer_index
        layer_index += 1

    # 显示最佳的分割点
    res_layer = get_layer(model, res_index)
    print(
        f"best latency : {res_lat:.2f} ms , best partition point : {res_layer_index} - {res_layer}"
    )
    print(
        "----------------------------------------------------------------------------------------------------------"
    )

    # 返回最佳的分割的index
    return res_index
