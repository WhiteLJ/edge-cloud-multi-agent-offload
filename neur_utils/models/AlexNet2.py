import torch
import torch.nn as nn
from collections import abc
from PIL import Image
import numpy as np
from torchvision import datasets, transforms
import torch.nn.functional as F


class AlexNet2(nn.Module):
    """
    Neural network model consisting of layers propsed by AlexNet paper.
    """

    def __init__(self, num_classes=2):
        """
        Define and allocate layers for this neural net.
        Args:
            num_classes (int): number of classes to predict with this model
        """
        super().__init__()
        # input size should be : (b x 3 x 227 x 227)
        # The image in the original paper states that width and height are 224 pixels, but
        # the dimensions after first convolution layer do not lead to 55 x 55.
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4),  # (b x 96 x 55 x 55)
            nn.ReLU(),
            nn.LocalResponseNorm(size=5, alpha=0.0001, beta=0.75, k=2),  # section 3.3
            nn.MaxPool2d(kernel_size=3, stride=2),  # (b x 96 x 27 x 27)
            nn.Conv2d(96, 256, 5, padding=2),  # (b x 256 x 27 x 27)
            nn.ReLU(),
            nn.LocalResponseNorm(size=5, alpha=0.0001, beta=0.75, k=2),
            nn.MaxPool2d(kernel_size=3, stride=2),  # (b x 256 x 13 x 13)
            nn.Conv2d(256, 384, 3, padding=1),  # (b x 384 x 13 x 13)
            nn.ReLU(),
            nn.Conv2d(384, 384, 3, padding=1),  # (b x 384 x 13 x 13)
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),  # (b x 256 x 13 x 13)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),  # (b x 256 x 6 x 6)
            nn.Flatten(),
        )
        # classifier is just a name for linear layers
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(in_features=(256 * 6 * 6), out_features=500),
            nn.ReLU(),
            nn.Dropout(p=0.5, inplace=False),
            nn.Linear(in_features=500, out_features=20),
            nn.ReLU(),
            nn.Linear(in_features=20, out_features=num_classes),
        )
        self.len1 = len(self.net)
        self.len2 = len(self.classifier)
        self.len = self.len1 + self.len2

    def forward(self, x):
        """
        Pass the input through the net.
        Args:
            x (Tensor): input tensor
        Returns:
            output (Tensor): output tensor
        """
        x = self.net(x)
        # print(x.size())
        # x = x.view(-1, 256 * 6 * 6)  # reduce the dimensions for linear layer input
        return self.classifier(x)

    def __iter__(self):
        """ 用于遍历AlexNet模型的每一层 """
        return SentenceIterator(self.net, self.classifier)

    def __len__(self):
        return self.len

    def __getitem__(self, item):
        try:
            if item < self.len1:
                layer = self.net[item]
            else:
                layer = self.classifier[item - self.len1]
        except IndexError:
            raise StopIteration()
        return layer


class SentenceIterator(abc.Iterator):
    """
    AlexNet迭代器
    下面是AlexNet网络的迭代参数调整
    将下面的设置传入到AlexNet的 __iter__ 中可以完成对于AlexNet网络的层级遍历
    """

    def __init__(self, net, classifier):
        self.features = net
        self.classifier = classifier
        self._index = 0
        self.len1 = len(net)
        # self.len2 = len(classifier)

    def __next__(self):
        try:
            if self._index < self.len1:
                layer = self.features[self._index]
            else:
                layer = self.classifier[self._index - self.len1]
        except IndexError:
            raise StopIteration()
        else:
            self._index += 1
        return layer


if __name__ == '__main__':
    model = AlexNet2()
    model.load_state_dict(torch.load('./models/alexnet-catvsdog_flatten.pth'))
    # pth = torch.load('alexnet_state_dict-catvsdog.pth')
    # print(pth.keys())
    # print(model.state_dict())
    # for name in model.state_dict():
    #     print(name)
    edge_model = nn.Sequential()
    cloud_model = nn.Sequential()
    index = 3
    idx = 1
    for layer in model:
        if idx <= index:
            edge_model.add_module(f"{idx}-{layer.__class__.__name__}", layer)
        else:
            cloud_model.add_module(f"{idx}-{layer.__class__.__name__}", layer)
        idx += 1
    # for name in cloud_model.state_dict():
    #     print(name)
    # print(edge_model)
    # print(cloud_model.state_dict()['13-Conv2d.bias'] - model.state_dict()['net.12.bias'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    # 把模型转为test模式
    model.eval()
    # 读取要预测的图片
    img = Image.open("images/test_dog.jpg")

    # 导入图片，图片扩展后为[1，1，32，32]
    trans = transforms.Compose(
        [
            transforms.Resize((227, 227)),
            transforms.ToTensor(),
            # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    img = trans(img)
    img = img.to(device)
    img = img.unsqueeze(0)  # 图片扩展多一维,因为输入到保存的模型中是4维的[batch_size,通道,长，宽]，而普通图片只有三维，[通道,长，宽]
    # 预测
    classes = ('cat', 'dog')
    output = model(img)
    prob = F.softmax(output, dim=1)  # prob是2个分类的概率
    print("概率：", prob)
    value, predicted = torch.max(output.data, 1)
    predict = output.argmax(dim=1)
    pred_class = classes[predicted.item()]
    print("预测类别：", pred_class)
    print(len(model))
