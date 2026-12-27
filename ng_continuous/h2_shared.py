"""One closed-loop credit decision for the VGG convolutional path.

This diagnostic leaves the numerical forward and classifier KP unchanged.
Gather all saved row tensors by the same sample before the first conv backward.
"""
import torch
from torch.nn import functional as F
from ng_v1_frozen.engine import NeuronGames, Batch
from ng_v1_frozen.models import vgg
from ng_v1_frozen.operators import Flatten
from .h2 import admission, proposal_size


class WholeBatch(Batch):
    def keep(self,x):
        # The frozen VGG operators never mutate the inputs retained here.
        # No view of a larger batch is pinned because the whole batch is used.
        return x


def select_rows(item, ids):
    if isinstance(item, torch.Tensor):
        return item.index_select(0, ids)  # affine input or ReLU mask
    if len(item)==3:
        x,m,s=item  # BatchNorm, retain full forward statistics
        return (x.index_select(0,ids),m,s)
    hw,pool=item
    return (hw,pool.index_select(0,ids))


class SharedPath(NeuronGames):
    def __init__(self,net,seed=7):
        blocks=vgg(net)
        super().__init__(net,blocks,seed,controller=self,feedback="kp")
        cut=next(i for i,op in enumerate(blocks.ops) if isinstance(op,Flatten))
        self.trunk=blocks.ops[:cut]
        self.head=blocks.ops[cut:]
        self.rng=torch.Generator(device=next(net.parameters()).device).manual_seed(seed+32719)
        self.mode="shared"
        self.counts=[]

    def observe(self,site,signal):
        pass

    @torch.no_grad()
    def gradients(self,x,labels):
        n=len(x)
        batch=WholeBatch(self,n)
        logits=self.blocks.forward(x,batch)
        signal=batch.error=(logits.softmax(1)-F.one_hot(labels,logits.size(1)))/n
        for op in reversed(self.head):
            if op is self.head[1]:
                features=batch.saved[-1]  # input to the first linear layer
            signal=op.learn(signal,batch)
        if self.mode!="dense":
            bid=proposal_size(features,signal,False)
            p=admission(bid)
            if self.mode=="full_check":
                p=torch.ones_like(p)
            u=torch.rand(n,device=p.device,generator=self.rng)
            ids=(u<p).nonzero().flatten()
            k=len(ids)
            self.counts.append(k)
            if k==0:
                # Only possible with no positive scores in the whole batch.
                for op in self.trunk:
                    if hasattr(op,"layer"):
                        for w in op.layer.parameters():
                            w.grad=torch.zeros_like(w)
                return logits,n
            if self.mode=="uniform":
                # Same realized k, uniform rows from the shuffled batch.
                ids=torch.arange(k,device=x.device)
                signal=signal[:k]*(n/k)
            else:
                signal=signal.index_select(0,ids)/p.index_select(0,ids).view(-1,1,1,1)
            batch.n=k
        for op in reversed(self.trunk):
            if self.mode!="dense":
                batch.saved[-1]=select_rows(batch.saved[-1],ids)
            signal=op.learn(signal,batch)
        assert not batch.saved
        return logits,n

