"""CIFAR MobileNetV2 with grouped local updates and linear bottlenecks."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2
if __name__=='__main__':
    import run  # set up the sibling checkout's module path
from local import Local


class Mobile(nn.Module):
    def __init__(self, classes):
        super().__init__()
        model = mobilenet_v2(weights=None, num_classes=classes, dropout=0.)
        self.features = model.features
        # CIFAR stem and first 24-channel block keep the 32x32 resolution.
        self.conv1.stride = (1,1)
        self.features[2].conv[1][0].stride = (1,1)
        self.features[2].stride = 1
        self.fc = model.classifier[1]

    @property
    def conv1(self):
        return self.features[0][0]

    def forward(self,x):
        return self.fc(self.features(x).mean((2,3)))


def build(classes):
    return Mobile(classes).cuda()


class MobileLocal(Local):
    @torch.no_grad()
    def gradients(self,x,labels,force=None):
        history = []
        for block in self.net.features:
            skip = getattr(block,'use_res_connect',False)
            original = x
            pairs = []
            if hasattr(block,'conv'):
                layers = list(block.conv)
                groups = layers[:-2] + [layers[-2:]]
            else:
                groups = [block]
            for group in groups:
                x,cache = self.forward_pair(x,group[0],group[1])
                active = len(group)==3
                if active:
                    x.clamp_(0,6)
                pairs.append((cache,x if active else None))
            if skip:
                x = original + x
            history.append((skip,pairs))
        features = x.mean((2,3))
        head = self.net.fc
        logits = head(features)
        n = force or self.budget.choose()
        # Match cross_entropy's log-softmax derivative, including FP32 rounding.
        logp = logits[:n].log_softmax(1)
        target_grad = F.one_hot(labels[:n],logits.size(1)).to(logp).div_(-n)
        err = torch.ops.aten._log_softmax_backward_data(target_grad,logp,1,logp.dtype)
        head.weight.grad = err.T @ features[:n]
        head.bias.grad = err.sum(0)
        signal = (err @ self.feedback[head])[:,:,None,None].expand_as(x[:n])/x[0,0].numel()
        while history:
            skip,pairs = history.pop()
            side = signal if skip else None
            for cache,activation in reversed(pairs):
                if activation is not None:
                    signal = torch.ops.aten.hardtanh_backward(signal,activation[:n],0,6)
                signal = self.update_pair(signal,cache)
            if skip:
                signal.add_(side)
        self.budget.steps += 1
        return logits,n


def cpu_check():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    net = Mobile(10).double()
    x = torch.randn(3,3,32,32,dtype=torch.double)
    y = torch.arange(3)
    ref = net(x)
    F.cross_entropy(ref,y).backward()
    grads = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    logits,_ = MobileLocal(net,1,symmetric=True).gradients(x,y,force=3)
    torch.testing.assert_close(logits,ref)
    for p,g in zip(net.parameters(),grads):
        torch.testing.assert_close(p.grad,g,atol=1e-8,rtol=1e-6)
    print('MobileNetV2 CPU symmetric gradient check passed',len(grads))


if __name__=='__main__':
    cpu_check()
