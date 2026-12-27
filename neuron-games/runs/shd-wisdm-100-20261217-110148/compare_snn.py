"""Three fresh seeds for recurrent SHD and feedforward WISDM."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pynvml
import torch
from torch import nn
from torch.nn import functional as F
from data import load
from energy import PowerEnergy
from train import RecurrentLIF
from wisdm_ff import FeedforwardLIF


class LocalFF(FeedforwardLIF):
    parallel = False
    def __init__(self):
        super().__init__()
        for i, layer in enumerate(self.layers):
            h = layer.out_features
            self.register_buffer(f'feedback{i}', torch.randn(18,h)/h**.5)

    @torch.no_grad()
    def local_gradients(self, x, y):
        # Same hard reset and threshold as FeedforwardLIF. Store local
        # eligibility factors until the label error is available.
        x = x.transpose(0,1).contiguous()
        steps = len(x)
        history = []
        for layer in self.layers:
            trace = v = 0.
            traces, slopes, spikes = [], [], []
            for inp,drive in zip(x.unbind(),layer(x).unbind()):
                if not self.parallel:
                    trace = .9*trace + inp
                    traces.append(trace)
                v = .9*v + drive
                z = v-.5
                s = (z>=0).float()
                slopes.append(z if self.parallel else (.6-z.abs()).relu()/.36)
                spikes.append(s)
                v = v*(1-s)
            if self.parallel:
                if not hasattr(self,'trace_matrix') or self.trace_matrix.size(0)!=steps:
                    idx = torch.arange(steps,device=x.device)
                    lag = idx[:,None]-idx[None,:]
                    self.trace_matrix = .9**lag.clamp_min(0).to(x.dtype)*(lag>=0)
                pre = self.trace_matrix @ x.flatten(1)
                history.append((pre.view_as(x),(.6-torch.stack(slopes).abs()).relu()/.36))
            else:
                history.append((torch.stack(traces),torch.stack(slopes)))
            x = torch.stack(spikes)
        features = x.mean(0)
        logits = self.head(features)
        error = (logits.softmax(1)-F.one_hot(y,18))/len(y)
        self.head.weight.grad = error.T @ features
        self.head.bias.grad = error.sum(0)
        # Bias has a constant presynaptic input of one.
        bias_trace = (1-.9**torch.arange(1,steps+1,device=x.device,dtype=x.dtype))/.1
        for i,(layer,(pre,slope)) in enumerate(zip(self.layers,history)):
            signal = (error @ getattr(self,f'feedback{i}'))/steps
            mod = (slope*signal).flatten(0,1)
            layer.weight.grad = mod.T @ pre.flatten(0,1)
            layer.bias.grad = bias_trace @ mod.view(steps,len(y),-1).sum(1)
        return logits


def prepare(root,task):
    splits = load(root,task)
    if task == 'WISDM':
        x,y,_ = splits[0]
        order = torch.from_numpy(np.random.RandomState(42).permutation(len(y)).astype(np.int64))
        n = (len(y)+4)//5
        x = (x-x.mean((0,1)))/x.std((0,1),unbiased=False).clamp_min(1e-6)
        x,y = x.cuda(),y.cuda()
        return [(x,y,order[n:].cuda()),(x,y,order[:n].cuda())]
    return [(x[idx].float().cuda(),y[idx].cuda(),torch.arange(len(idx),device='cuda'))
            for x,y,idx in splits]


def run(task,seed,rule,splits,out,*,screen=None,benchmark_epochs=None):
    shd = task=='SHD'
    batch,epochs,lr = (128,30,.001) if shd else (256,100,.003)
    torch.manual_seed(seed)
    net = (RecurrentLIF(700,20) if shd else LocalFF()).cuda()
    if benchmark_epochs is not None:
        epochs = benchmark_epochs
        if rule=='three_factor':
            if shd:
                from shd_budget import attach
                attach(net,seed,False)
            else:
                net.parallel = True
    if screen is not None:
        epochs = screen['epochs']
        if screen.get('budget')=='temporal':
            from shd_temporal import attach
            attach(net,seed)
        elif 'budget' in screen:
            from shd_budget import attach
            attach(net,seed,screen['budget']=='learned')
        else:
            from shd_diversity import attach
            attach(net,screen['feature'],screen['beta'])
    def predict(x):
        return net(x,surrogate_gain=.15)[0] if shd else net(x)
    x,y,train = splits[0]
    @torch.no_grad()
    def score(split):
        a,b,idx = split
        return (torch.cat([predict(a[k]).argmax(1) for k in idx.split(batch)])==b[idx]).float().mean().item()
    init = hashlib.sha256(b''.join(t.cpu().numpy().tobytes() for t in net.state_dict().values())).hexdigest()
    dest = out/task/rule/str(seed)
    dest.mkdir(parents=True,exist_ok=False)
    config = dict(task=task,seed=seed,rule=rule,epochs=epochs,batch=batch,lr=lr,
                  initial_sha256=init,sizes=[len(s[2]) for s in splits],energy_hz=20)
    if screen is not None:
        config['screen'] = screen
    if benchmark_epochs is not None:
        config.update(parallel_traces=rule=='three_factor',controller=False,diversity=False)
    (dest/'config.json').write_text(json.dumps(config,indent=2))
    print(config,flush=True)
    # Check forward agreement and local readout against autograd before timing.
    ids = train[:16]
    ref = predict(x[ids])
    F.cross_entropy(ref,y[ids]).backward()
    head = net.output if shd else net.head
    grad = head.weight.grad.clone()
    net.zero_grad(set_to_none=True)
    actual = net.local_gradients(x[ids],y[ids])
    torch.testing.assert_close(actual,ref.detach(),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(head.weight.grad,grad,atol=1e-5,rtol=1e-4)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    opt = torch.optim.Adam(net.parameters(),lr=lr) if shd else torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=0.)
    sched = None if shd else torch.optim.lr_scheduler.StepLR(opt,10,gamma=.8)
    gen = torch.Generator().manual_seed(seed+1)
    best = -1
    torch.cuda.synchronize()
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        start = time.perf_counter()
        initial = meter.read()
        for epoch in range(1,epochs+1):
            net.train()
            hits = 0
            order = train[torch.randperm(len(train),generator=gen).cuda()]
            for ids in order.split(batch):
                opt.zero_grad(set_to_none=True)
                xb,yb = x[ids],y[ids]
                if rule=='bptt':
                    logits = predict(xb)
                    F.cross_entropy(logits,yb).backward()
                else:
                    logits = net.local_gradients(xb,yb)
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                hits += (logits.detach().argmax(1)==yb).sum()
            if sched:
                sched.step()
            net.eval()
            acc = score(splits[1])
            if acc>best:
                best,best_epoch = acc,epoch
                torch.save(net.state_dict(),dest/'best.pt')
            if epoch==epochs:
                torch.save(net.state_dict(),dest/'final.pt')
            if benchmark_epochs and epoch==50:
                import shutil
                shutil.copyfile(dest/'best.pt',dest/'best-through-50.pt')
            torch.cuda.synchronize()
            row = dict(epoch=epoch,train=hits.item()/len(train),validation=acc,best=best,
                       best_epoch=best_epoch,joules=meter.read()-initial,seconds=time.perf_counter()-start)
            if getattr(net,'controller',None) is not None:
                c = net.controller
                row.update(counts=c.counts,used=c.used,seen=c.seen,values=c.values.tolist(),price=c.price)
            with (dest/'epochs.jsonl').open('a') as log:
                print(json.dumps(row),file=log)
            print(task,rule,seed,row,flush=True)
    finally:
        meter.close()
    if shd and (screen is None or 'budget' in screen):
        net.load_state_dict(torch.load(dest/'best.pt',weights_only=True))
        row['test'] = score(splits[2])
        if benchmark_epochs and epochs>50:
            net.load_state_dict(torch.load(dest/'best-through-50.pt',weights_only=True))
            row['test_through_50'] = score(splits[2])
    (dest/'results.json').write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--benchmark-epochs',type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    pynvml.nvmlInit()
    try:
        if args.benchmark_epochs:
            from shd_budget import check
            check()
            torch.manual_seed(7)
            model = LocalFF().cuda()
            x = torch.randn(16,200,3,device='cuda')
            y = torch.arange(16,device='cuda')
            ref = model.local_gradients(x,y)
            grads = [p.grad.clone() for p in model.parameters()]
            model.parallel = True
            torch.testing.assert_close(model.local_gradients(x,y),ref)
            for p,g in zip(model.parameters(),grads):
                torch.testing.assert_close(p.grad,g,atol=1e-6,rtol=1e-4)
            print('WISDM parallel gradients verified',flush=True)
            del model,grads,x,y
        for task in ('SHD','WISDM'):
            splits = prepare(args.data,task)
            for seed in (1,2,3):
                for rule in (('three_factor','bptt') if seed%2 else ('bptt','three_factor')):
                    dest = Path.cwd()/task/rule/str(seed)
                    if not (dest/'results.json').exists():
                        run(task,seed,rule,splits,Path.cwd(),benchmark_epochs=args.benchmark_epochs)
            del splits
        print('Completed all 12 runs',flush=True)
    finally:
        pynvml.nvmlShutdown()
