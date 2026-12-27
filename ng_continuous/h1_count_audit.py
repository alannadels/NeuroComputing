"""Probe the full-count sparse BatchNorm adjoint without changing training."""
from .h1_gain_audit import *
from ng_v1_frozen.operators import Normalize


class CountAware(Normalize):
    def learn(self, signal, batch):
        if len(signal)==B:
            return super().learn(signal,batch)
        _,_,inv=batch.saved[-1]
        gain=(self.layer.weight*inv).reshape(1,-1,*([1]*(signal.ndim-2)))
        direct=signal*gain
        mixed=super().learn(signal,batch)
        return direct+(len(signal)/B)*(mixed-direct)


def corrected(blocks):
    blocks.ops=tuple(CountAware(op.layer) if isinstance(op,Normalize) else op for op in blocks.ops)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    run(Path(sys.argv[1]), apply=corrected)

