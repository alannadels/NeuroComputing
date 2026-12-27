"""Explicit compositions for the five local model definitions."""
from torch import nn
from .operators import Affine, Normalize, Gate, MaxPool, Flatten, Mean, Sequence, Residual, LIF


def plain(layers, first=False):
    ops = []
    for layer in layers:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            ops.append(Affine(layer, first))
            first = False
        elif isinstance(layer, (nn.BatchNorm2d, nn.BatchNorm1d)):
            ops.append(Normalize(layer))
        elif isinstance(layer, (nn.ReLU, nn.ReLU6)):
            ops.append(Gate(isinstance(layer, nn.ReLU6)))
        elif isinstance(layer, nn.MaxPool2d):
            ops.append(MaxPool(layer))
        elif isinstance(layer, nn.Flatten):
            ops.append(Flatten())
        else:
            raise TypeError(type(layer))
    return Sequence(*ops)


def vgg(net):
    return plain(net, first=True)


def resnet(net):
    ops = [Affine(net.conv1, first=True), Normalize(net.bn1), Gate()]
    if isinstance(net.maxpool, nn.MaxPool2d):
        ops.append(MaxPool(net.maxpool))
    for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
        for block in stage:
            main = plain([block.conv1, block.bn1, block.relu, block.conv2, block.bn2])
            skip = plain(block.downsample) if block.downsample is not None else None
            ops.extend([Residual(main, skip), Gate()])
    return Sequence(*ops, Mean(), Affine(net.fc))


def mobile(net):
    ops = [plain(net.features[0], first=True)]
    for block in net.features[1:-1]:
        conv = block.conv
        main = Sequence(*(plain(pair) for pair in conv[:-2]), plain(conv[-2:]))
        ops.append(Residual(main) if block.use_res_connect else main)
    return Sequence(*ops, plain(net.features[-1]), Mean(), Affine(net.fc))


def recurrent(net):
    return Sequence(LIF(net.input, net.decay, 1., recurrent=net.recurrent,
                        first=True, direct=net.feedback),
                    Mean(temporal=True, sqrt=True), Affine(net.output, direct=True))


def feedforward(net):
    return Sequence(*(LIF(layer, .9, .5, first=i == 0, direct=getattr(net, f"feedback{i}", None))
                      for i, layer in enumerate(net.layers)),
                    Mean(temporal=True), Affine(net.head, direct=True))



