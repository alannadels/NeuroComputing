"""Test the H1 confidence gain and its marginal utility on frozen KP gradients."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ng_v1_frozen.cifar10_four import ref, images
from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.lab_policy import layout, StageAffine
from .emergent_report import DENSE, read, rows
from .h1a import PredictiveKP, RHO, WIDTH
from .v1_ablations import verify

A = Path("neuron-games/runs/vgg8b-h1a-20261226-1238/b32_s7_h1a")
B = 32
K = [1, 2, 4, 8, 12, 16, 24, 32]  # diagnostic queries, never a training policy
PAIRS, TEST, BURN = 32, 64, 64


class Fixed:
    def rows(self, b):
        return self.sizes[-1]

    def observe(self, *args):
        pass

    def finish(self, *args):
        pass


def setup():
    torch.manual_seed(7)
    net = ref.build_vgg8b(3, 32, 10).cuda()
    digest = hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes()
                                    for w in net.parameters())).hexdigest()
    assert digest == read(DENSE/"config.json")["initial"] == read(A/"config.json")["initial"]
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9)
    loaders = ref.build_loaders("cifar10", ref.CIFAR/"data/raw", 7)
    loader = loaders["train"]
    rule = PredictiveKP(net, opt, 7)
    x, y = images(loader.dataset.dataset)
    ids = torch.tensor(loader.dataset.indices, device="cuda")
    prep = ref.Prep("CIFAR10", torch.device("cuda"), True, 7)
    torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
    order = ids[torch.tensor(list(loader.sampler), device="cuda")].flatten()
    assert hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest() == rows(A)[0]["order"]
    return rule, x, y, order, prep


def add_groups(vec):
    return torch.cat([vec[:6], vec[6:].sum(0, keepdim=True)], 0)


@torch.no_grad()
def audit(path, name, rule, data, rebuild=False, apply=None):
    net = rule.model
    buffers = [v.clone() for v in net.buffers()]
    blocks, _ = layout(net, "vgg")
    if apply:
        apply(blocks)
    fixed = Fixed()
    game = NeuronGames(net, blocks, seed=7, controller=fixed, feedback="kp")
    game.feedback = rule.feedback
    w = [a.layer.weight for a in blocks.ops if isinstance(a, StageAffine)]
    assert len(w) == 8
    h = [torch.zeros_like(v) if rebuild or "momentum_buffer" not in rule.opt.state[v]
         else .1*rule.opt.state[v]["momentum_buffer"] for v in w]
    def measure(x, y, k):
        fixed.sizes = [k]*7
        out, _ = game.gradients(x, y)
        return out, [v.grad for v in w]

    if rebuild:
        for x, y in data[:BURN]:
            _, grad = measure(x, y, B)
            for prev, g in zip(h, grad):
                prev.mul_(.9).add_(g, alpha=.1)

    gen = torch.Generator(device="cuda").manual_seed(6703)
    evidence = []
    for a, b in zip(data[BURN:BURN+2*PAIRS:2], data[BURN+1:BURN+2*PAIRS:2]):
        idx = [torch.randint(v.numel(), (WIDTH,), generator=gen, device="cuda") for v in w]
        def sample(batch, k):
            _, grad = measure(*batch, k)
            return torch.stack([g.flatten()[j]-m.flatten()[j] for g,m,j in zip(grad,h,idx)])
        pairs = []
        for k in K:
            d1, d2 = sample(a,k), sample(b,k)
            stats = torch.stack([(d1*d2).mean(1), (d1-d2).square().mean(1)*(k/2)],1)
            pairs.append(add_groups(stats*stats.new_tensor([v.numel() for v in w])[:,None]))
        evidence.append(torch.stack(pairs))

    # Exact error for h + gain*(g_k-h) against g_B via quadratic coefficients.
    # Accumulate on every affine weight. No fitting on these examples.
    scores = []
    for x, y in data[-TEST:]:
        out, full = measure(x,y,B)
        target = [g-m for g,m in zip(full,h)]
        vals = []
        for k in K:
            if k == B:
                grad = full
            else:
                out_k, grad = measure(x,y,k)
                assert torch.equal(out, out_k)
            per_weight = []
            for g,m,t in zip(grad,h,target):
                d = (g-m).flatten()
                t = t.flatten()
                per_weight.append(torch.stack([t@t, t@d, d@d]))
            vals.append(add_groups(torch.stack(per_weight)))
        scores.append(torch.stack(vals))
    for v, old in zip(net.buffers(), buffers):
        v.copy_(old)
    e = torch.stack(evidence).cpu().double().numpy()
    s = torch.stack(scores).cpu().double().numpy()
    assert np.isfinite(e).all() and np.isfinite(s).all()
    np.testing.assert_allclose(s[:,-1,:,0], s[:,-1,:,1],rtol=1e-5,atol=1e-16)
    np.savez(path/(name+".npz"), probes=e, scores=s, counts=K, history=RHO)
    print("FROZEN",name,"first signal",np.sign(e[0,-1,:,0]),flush=True)


@torch.no_grad()
def run(path, apply=None):
    def paired(name, rule, data, rebuild=False):
        audit(path,name,rule,data,rebuild)
        if apply:
            audit(path/"count",name,rule,data,rebuild,apply=apply)
    verify()
    path.mkdir(exist_ok=False, parents=True)
    (path/"count").mkdir()
    rule, x, y, order, prep = setup()
    # Disjoint from both early replays. No validation or test examples.
    samples = order[216*B:(216+BURN+2*PAIRS+TEST)*B]
    assert len(samples.unique()) == len(samples)
    data = [(prep(x[ids].float()/255,True),y[ids]) for ids in samples.split(B)]
    del rule
    schedule = np.load(A/"schedule.npy")
    trace = []
    for sparse in (False, True):
        rule,x,y,order,prep = setup()
        label = "h1a" if sparse else "dense"
        if not sparse:
            paired("initial",rule,data)
        if sparse:
            def replay(b):
                rule.sizes=schedule[rule.step_no].tolist()
                return rule.sizes[-1]
            rule.rows=replay
        mismatch = 0
        for i, ids in enumerate(order[:216*B].split(B),1):
            if not sparse:
                rule.cache[B] = np.ones(7)
            rule.train_step(prep(x[ids].float()/255,True),y[ids])
            if sparse:
                mismatch += int(not np.array_equal(rule.sizes, schedule[i-1]))
            v = rule.sites[0].layer.weight
            trace.append([label,i,rule.sizes[0],float(v.norm()),float(v.grad.norm()) if v.grad is not None else 0.])
            if i in (2,216):
                paired(label+str(i),rule,data)
        print(label,"replay mismatches",mismatch,"peak first layer",max(l[3] for l in trace if l[0]==label))
    (path/"early.json").write_text(json.dumps(trace))

    for label,folder in (("dense",DENSE),("h1a",A)):
        rule,*_ = setup()
        delta = {w:v-w for w,v in rule.feedback.items()}
        rule.model.load_state_dict(torch.load(folder/"final.pt",map_location="cuda",weights_only=True))
        steps = (np.load(folder/"schedule.npy")>0).sum(0)
        assert len(steps)==7
        for op in rule.blocks.ops:
            if op.transport:
                w = op.layer.weight
                rule.feedback[w].copy_(w).add_(delta[w],alpha=(1-.0001)**int(steps[op.stage]))
        paired(label+"50",rule,data,True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    run(Path(sys.argv[1]))

