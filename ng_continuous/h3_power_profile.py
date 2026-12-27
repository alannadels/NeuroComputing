"""Diagnostic step profiles for H3. Run AFTER training, on common frozen parameters."""
from pathlib import Path
import json
import time
import sys
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ng_v1_frozen.cifar10_four import ref
from .h2_energy import load_data, build
from .h2_shared import SharedPath, WholeBatch, select_rows, proposal_size
from .h3_power import REFERENCE, power_admission, h2_shared
from .kp_clocks import update
from .v1_ablations import verify


@torch.no_grad()
def phased(game,x,y,q,marks=None,cache=None):
    """Same path as SharedPath with optional timing boundaries or mask replay."""
    n=len(x)
    batch=WholeBatch(game,n)
    logits=game.blocks.forward(x,batch)
    if marks: marks[1].record()
    signal=batch.error=(logits.softmax(1)-F.one_hot(y,logits.size(1)))/n
    for op in reversed(game.head):
        if op is game.head[1]:
            features=batch.saved[-1]
        signal=op.learn(signal,batch)
    if marks: marks[2].record()
    if cache is None:
        bid=proposal_size(features,signal,False)
        p=power_admission(bid,q)
        u=torch.rand(n,device=p.device,generator=game.rng)
        if marks: marks[3].record()
        ids=(u<p).nonzero().flatten()
    else:
        ids,p=cache
    assert len(ids)>0
    if marks: marks[4].record()
    signal=signal.index_select(0,ids)/p.index_select(0,ids).view(-1,1,1,1)
    batch.n=len(ids)
    if marks: marks[5].record()
    for op in reversed(game.trunk):
        batch.saved[-1]=select_rows(batch.saved[-1],ids)
        signal=op.learn(signal,batch)
    if marks: marks[6].record()
    return logits,(ids,p)


@torch.no_grad()
def profile(root):
    verify()
    data=load_data()
    net=ref.build_vgg8b(3,32,10).cuda().train()
    net.load_state_dict(torch.load(REFERENCE/'final.pt',map_location="cuda",weights_only=True))
    base=torch.load(REFERENCE/'learning_state.pt',map_location="cpu",weights_only=True)
    game=SharedPath(net)
    game.feedback={w:base["feedback"][name].cuda() for name,w in net.named_parameters() if name in base["feedback"]}
    original=[w.clone() for w in net.parameters()]
    prefix=build('path_prefix',net)
    prefix.feedback=game.feedback
    opt=torch.optim.SGD(net.parameters(),lr=0.,momentum=.9)
    weights=list(game.feedback)
    warm,steps=64,256
    events=[[torch.cuda.Event(enable_timing=True) for j in range(8)] for _ in range(steps)]
    fields=['forward','classifier','scoring_draw','compact','rescale','conv_with_gathers','optimizer']
    for ms in events:
        for ev in ms:
            ev.record()
    torch.cuda.synchronize()
    results={}
    for q in (2,3,4,1):
        probs=partial(power_admission,q=q)
        game.rng.manual_seed(871)
        # Compare every parameter against the original implementation.
        with patch.object(h2_shared,'admission',probs):
            z,_=game.gradients(*data[0])
            target=[w.grad for w in net.parameters()]
        game.rng.manual_seed(871)
        out,pair=phased(game,*data[0],q)
        torch.testing.assert_close(z,out)
        assert len(pair[0])==game.counts[-1]
        for a,w in zip(target,net.parameters()):
            torch.testing.assert_close(a,w.grad)
        game.rng.manual_seed(871)
        choices=[phased(game,*data[i%len(data)],q)[1] for i in range(warm+steps)]
        ks=[len(t[0]) for t in choices]
        methods=('online','cached','prefix')
        def step(i,method,marks=None):
            x,y=data[i%len(data)]
            if marks: marks[0].record()
            opt.zero_grad(set_to_none=True)
            if method=='prefix':
                prefix.controller.sizes=[ks[i]]*6+[len(y)]
                prefix.gradients(x,y)
            elif method=='online':
                game.gradients(x,y)
            else:
                phased(game,x,y,q,marks,choices[i] if method=='cached' else None)
            update(opt,weights,game.feedback,0.,0.)
            if marks: marks[7].record()
        times={k:[] for k in methods}
        with patch.object(h2_shared,'admission',probs):
            for order in (methods,methods[::-1]):
                for method in order:
                    game.rng.manual_seed(871)
                    game.counts.clear()
                    for i in range(warm):
                        step(i,method)
                    torch.cuda.synchronize()
                    begin=time.perf_counter()
                    for i in range(warm,warm+steps):
                        step(i,method)
                    torch.cuda.synchronize()
                    times[method].append(1000*(time.perf_counter()-begin)/steps)
                    if method=='online':
                        assert game.counts==ks
        game.rng.manual_seed(871)
        for i in range(warm):
            step(i,'timed')
        for i,ms in enumerate(events):
            step(i+warm,'timed',ms)
        torch.cuda.synchronize()
        phases=np.array([[a.elapsed_time(b) for a,b in zip(ms,ms[1:])] for ms in events])
        results[q]=dict(rows=float(np.mean(ks[warm:])),ms={k:float(np.mean(t)) for k,t in times.items()},
            window_times=times,phase_ms=dict(zip(fields,phases.mean(0).tolist())))
        print("PROFILE",q,results[q],flush=True)
    for v,w in zip(net.parameters(),original):
        assert torch.equal(v,w)
    (root/'profile.json').write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    profile(Path(sys.argv[1]))

