"""CIFAR models for 32x32 RGB inputs. No learning rule or device selection."""
from torch import nn
from torchvision import models


def vgg8b(num_classes=10, *, width=1.0, bias=False):
    """VGG8B with the experiment's flat Sequential keys and no dropout."""
    layers = []
    channels, side = 3, 32
    for size in (128, 256, None, 256, 512, None, 512, None, 512, None):
        if size is None:
            layers.append(nn.MaxPool2d(2, 2))
            side //= 2
        else:
            out = max(1, round(size * width))
            layers.extend([nn.Conv2d(channels, out, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU()])
            channels = out
    hidden = max(1, round(1024 * width))
    layers.extend([nn.Flatten(), nn.Linear(channels * side * side, hidden, bias=bias),
                   nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, num_classes)])
    return nn.Sequential(*layers)


def resnet18(num_classes=10):
    """CIFAR stem, initialized after the rest of the network as in the pilot."""
    net = models.resnet18(weights=None, num_classes=num_classes)
    net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
    net.maxpool = nn.Identity()
    return net


class MobileNetV2(nn.Module):
    """Keep 32x32 resolution through the first 24-channel bottleneck."""

    def __init__(self, num_classes=10):
        super().__init__()
        net = models.mobilenet_v2(weights=None, num_classes=num_classes, dropout=0.)
        self.features = net.features
        self.conv1.stride = (1, 1)
        self.features[2].conv[1][0].stride = (1, 1)
        self.features[2].stride = 1
        self.fc = net.classifier[1]

    @property
    def conv1(self):
        return self.features[0][0]

    def forward(self, x):
        return self.fc(self.features(x).mean((2, 3)))
