"""FP32, backward-only layer updates for the CIFAR ResNet SGD schedule."""
import torch
from local import Local


class Immediate(Local):
    def __init__(self,net,seed,opt):
        super().__init__(net,seed)
        self.opt = opt
        group, = opt.param_groups
        assert isinstance(opt,torch.optim.SGD) and group['momentum']==.9
        assert not any(group[k] for k in ('weight_decay','dampening','nesterov','maximize'))

    @torch.no_grad()
    def commit(self,module,params):
        # The signal has already used the old B. Match step()'s decay, SGD
        # momentum and KP delta before releasing this layer's gradients.
        lr = self.opt.param_groups[0]['lr']
        feedback = self.feedback.get(module)
        if feedback is not None:
            module.weight.mul_(1-.0001)
        buffers = []
        for p in params:
            state = self.opt.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = p.grad.detach().clone()
            buffers.append(state['momentum_buffer'])
        # All parameters in this group are first used together.
        if self.budget.steps:
            torch._foreach_mul_(buffers,.9)
            torch._foreach_add_(buffers,[p.grad for p in params])
        torch._foreach_add_(params,buffers,alpha=-lr)
        if feedback is not None:
            feedback.mul_(1-.0001).add_(buffers[0],alpha=-lr)
        for p in params:
            p.grad = None

    def commit_head(self):
        self.commit(self.net.fc,[self.net.fc.weight,self.net.fc.bias])

    def update_pair(self,signal,cache):
        result = super().update_pair(signal,cache)
        conv,bn = cache[1:3]
        self.commit(conv,[conv.weight,bn.weight,bn.bias])
        return result
