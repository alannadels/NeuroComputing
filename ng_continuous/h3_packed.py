"""Optional execution experiment. Compact selected VGG8B state before the host reads k.

Only private intermediate tensors are modified. A thread owns one float4 column
for all rows in one tensor. Sorted ids ensure src[j] >= j, so a write to j
can never destroy a later source value. No block-wide barrier is necessary.
The first convolution's input belongs to the caller and is copied out.
"""
import ctypes as C
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import h3_compact_cuda as cu
from .h2_shared import WholeBatch
from .h3_efficiency import Efficient

# Widths of the affine and BN inputs, in the frozen NCHW VGG8B order.
WIDTHS = (3072,131072,131072,262144,65536,65536,65536,131072,32768,32768,8192,8192)
SLOTS = (0,1,2,3,5,6,7,8,10,11,13,14)


def kernel():
    names = ', '.join('float4 *x'+str(i) for i in range(len(WIDTHS)))
    source = ['extern "C" __global__ void gather(const long long *ids, const int *count, float4 *first, '+names+') {',
              'int b = blockIdx.x, k = *count;']
    blocks = 0
    for j,width in enumerate(WIDTHS):
        assert width % 1024 == 0
        finish = blocks+width//1024
        dst = 'first' if j==0 else 'x'+str(j)
        source.append(f'''if (b < {finish}) {{
          int col = (b-{blocks})*256 + threadIdx.x;
          for (int i=0; i<k; ++i) {{
            int src = (int)ids[i];
            {dst}[i*{width//4}+col] = x{j}[src*{width//4}+col];
          }}
          return;
        }}''')
        blocks = finish
    source.append('}')
    # Keep the validated NVRTC loader and add only this entry point.
    with patch.object(cu,'SOURCE',cu.SOURCE+'\n'+'\n'.join(source)):
        module = cu.Kernels()
    fun = C.c_void_p()
    cu.checked(module.cuda.cuModuleGetFunction(C.byref(fun),module.module,b'gather'))
    module.func['gather'] = fun
    return module,blocks


class Packed(Efficient):
    def __init__(self,model,seed,arm,price_file=None):
        if arm not in ('fast','priced'):
            raise ValueError(arm)
        super().__init__(model,seed,arm,price_file)
        self.packer,self.blocks_to_pack = kernel()
        self.first = torch.empty(32,3,32,32,device='cuda')
        self.ready = torch.cuda.Event()
        self.checked = False

    @torch.no_grad()
    def gradients(self,x,labels):
        if len(x)!=32:
            return super().gradients(x,labels)
        if x.shape!=(32,3,32,32) or not x.is_cuda or x.dtype!=torch.float32 or not x.is_contiguous() or x.data_ptr()%16:
            raise ValueError('expected aligned, contiguous FP32 NCHW inputs')
        b = WholeBatch(self,32)
        for conv,bn,pool in self.groups:
            # ReLU may overwrite the BN output, which has no other consumer.
            x = F.relu(bn.forward(conv.forward(x,b),b),inplace=True)
            if pool is not None:
                x = pool.forward(x,b)
                _,idx = b.saved.pop()
                b.saved.append(self.cuda.pack(x,idx))
                del idx
        g = self.graph
        g.x.copy_(x)
        g.labels.copy_(labels)
        torch.rand(32,out=g.u,generator=self.rng)
        g.graph.replay()
        self.ready.record()
        saved = b.saved
        fields = [saved[j][0] if i%2 else saved[j] for i,j in enumerate(SLOTS)]
        if not self.checked:
            assert len(saved)==16 and len({v.data_ptr() for v in fields})==len(fields)
            for t,w in zip(fields,WIDTHS):
                if not (t.size(0)==32 and t.numel()==32*w and t.dtype==torch.float32 and
                        t.is_contiguous() and t.data_ptr()%16==0):
                    raise ValueError('unexpected VGG8B layout')
            self.checked = True
        self.packer.launch('gather',self.blocks_to_pack,g.ids,g.count,self.first,*fields)
        del fields,x
        for w,grad in zip(g.params,g.grads):
            w.grad = grad
        # The GPU may already be packing when the host obtains the count.
        self.ready.synchronize()
        k = g.host.item()
        ids,msg = g.ids[:k],g.out[:k]
        self.counts.append(k)
        if self.capture:
            self.sample = (ids.clone(),g.p.clone(),msg.clone())
        if not k:
            for op in self.trunk:
                if hasattr(op,'layer'):
                    for w in op.layer.parameters():
                        w.grad = torch.zeros_like(w)
            return g.logits,32
        b.n = k
        saved[0] = self.first
        for i,j in enumerate(SLOTS):
            if i%2:
                v,mean,inv = saved[j]
                saved[j] = (v[:k],mean,inv)
                del v
            else:
                saved[j] = saved[j][:k]
        # Pooling routes remain in the original order. The other tensors are
        # now adjacent so decode needs only the ordinary dense per-op calls.
        self.decode(b,msg,ids,k)
        assert not saved
        return g.logits,32

