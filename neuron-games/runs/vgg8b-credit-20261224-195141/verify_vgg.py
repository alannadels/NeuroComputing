"""Layerwise one-step consistency at matched states, using real augmented CIFAR-10."""
import copy
import json
import sys
from pathlib import Path
import torch
from . import references as ref
from . import NeuronGames, Controller, vgg
from neuron_games.learning import NeuronGames as Original


@torch.no_grad()
def verify(path, seed=4):
    torch.manual_seed(seed)
    net = ref.build_vgg8b(3,32,10).cuda()
    other = copy.deepcopy(net)
    old = Original(net, seed)
    ctrl = Controller(seed, fixed=1.)
    new = NeuronGames(other, vgg(other), seed, controller=ctrl)
    opts = [torch.optim.SGD(m.parameters(), lr=.1, momentum=.9) for m in (net,other)]
    ds = ref.build_loaders("cifar10", ref.CIFAR/"data/raw", seed)["train"]
    prep = ref.Prep("CIFAR10", torch.device("cuda"), True, seed)
    counts = [64,96,128,73,105,127,64,96,128,78,93,111]
    results = []
    def check(a,b,kind,key):
        a,b = a.double().flatten(), b.double().flatten()
        d = a-b
        norm, other_norm, err, mx, dot = torch.stack([
            a.norm(),b.norm(),d.norm(),d.abs().max(),a@b]).tolist()
        rel = err/max(norm,1e-30)
        cos = dot/max(norm*other_norm,1e-30)
        # Negligible near-zero tensors can have arbitrary directions.
        ok = (rel <= .001 and cos >= .99999) or mx <= 1e-6
        results.append(dict(step=ctrl.steps,rows=n,kind=kind,key=key,
                            norm=norm,relative=rel,cos=cos,max_abs=mx,ok=ok))
    for n,(x,y) in zip(counts,ds):
        x,y = prep(x.cuda(),True),y.cuda()
        other.load_state_dict(net.state_dict())
        opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
        for a,b in zip(old.feedback.values(),new.feedback.values(),strict=True):
            if ctrl.steps == 0:
                check(a,b,"init","feedback")
            b.copy_(a)
        before = {key:p.clone() for key,p in net.named_parameters()}
        old.budget.choose = lambda: n
        ctrl.fixed = ctrl.ratio = n/len(x)
        a,i = old.step(opts[0],x,y)
        b,j = new.step(opts[1],x,y)
        assert i == j == n
        check(a,b,"logits","head")
        for (key,p),q in zip(net.named_parameters(),other.parameters(),strict=True):
            check(p.grad,q.grad,"grad",key)
            check(p-before[key],q-before[key],"update",key)
            check(opts[0].state[p]["momentum_buffer"],opts[1].state[q]["momentum_buffer"],"momentum",key)
        for (key,p),q in zip(net.named_buffers(),other.buffers(),strict=True):
            check(p,q,"buffers",key)
        for key,q in zip(old.feedback,new.feedback.values(),strict=True):
            check(old.feedback[key],q,"feedback",key)
    assert old.budget.steps == ctrl.steps == len(counts)
    failures = [r for r in results if not r["ok"]]
    grads = [r for r in results if r["kind"] == "grad"]
    print("gradients",len(grads),"worst relative",max(grads,key=lambda r:r["relative"]),
          "min cosine",min(r["cos"] for r in grads),"failures",len(failures),failures[:3])
    path.write_text(json.dumps(results,allow_nan=False,indent=1))
    if failures:
        raise AssertionError("layerwise equivalence failed")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    verify(Path(sys.argv[1]))

