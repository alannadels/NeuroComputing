"""Run one paired 50-epoch pilot with the frozen H3 data and optimizer protocol."""
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pynvml
import torch

from ng_v1_frozen.cifar10_four import ref, images, accuracy, PowerEnergy, macs as count_model
from .h3_ablation_game import macs as base_macs, FORWARD
from .h3_ablation_report import folder as reference
from .h3_ablation_train import N,B,STEPS,COUNTS
from .h3_joint_fixed import PRIOR
from .h3_joint_game import JointGame,ARMS
from .v1_ablations import verify, save, digest
from .emergent_report import read, rows


def epoch_macs(method,k):
    # H3 allowance plus the two batch projected products, and when enabled
    # residual times X and D-transpose times factor. Pointwise normalization
    # and diagnostics are reflected in time and energy, not the MAC model.
    total,extra=base_macs('h3_kp',N,k)
    sum_sq=int(COUNTS@COUNTS)
    additional=(2048+1024)*sum_sq
    if method!='admission':
        additional+=2048*sum_sq+1024*2048*N
    return total+additional,extra+additional


def verify_back(game,delta0,steps):
    """Pure KP on six matrices. The boundary should contract at least as fast."""
    data={}
    assert len(game.feedback)==len(delta0)==7
    for (w,b),(name,initial) in zip(game.feedback.items(),delta0.items()):
        curr=(b-w).detach().cpu()
        scale=(1-.0001)**steps
        norm=float(initial.norm())
        residual=float((curr-initial*scale).norm())/norm
        ratio=float(curr.norm())/norm
        corrected=w is game.boundary and game.method!='admission'
        assert math.isfinite(ratio) and ratio<=scale+1e-4
        if not corrected: assert residual<1e-4
        data[name]=dict(projected_correction=corrected,ratio=ratio,pure_kp_residual=residual)
    return data


def train(root,seed,method):
    assert method in ARMS
    bp=reference(PRIOR,seed,'bp32')
    folder=root/f's{seed}_{method}'
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    before=verify()
    cfg=dict(arch="vgg",ds="cifar10",native=True,seed=seed,batch=B,epochs=50,lr=.1,mom=.9,
             mode='kp',decay=.0001,arm=method,q=3,full_classifier=True,confirm=True)
    cfg["source"]={k:digest(Path(__file__).with_name(k+'.py')) for k in
            ('h3_joint_game','h3_joint_train','h3_ablation_game','h3_compact','h3_compact_cuda',
             'h3_power','h2_shared','h2','kp_clocks')}
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b''.join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    assert count_model(net)==(FORWARD,3538944)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    loaders=ref.build_loaders('cifar10',ref.CIFAR/'data/raw',seed)
    loader=loaders['train']
    game=JointGame(net,seed,method)
    names={w:n for n,w in net.named_parameters()}
    delta0={names[w]:(b-w.detach()).cpu() for w,b in game.feedback.items()}
    boundary_name=names[game.boundary]
    cfg['boundary']=boundary_name
    assert len(game.mirrored)==7 and all(w is not b for w,b in game.feedback.items())
    controls=rows(bp)
    control=read(bp/'config.json')
    assert len(controls)==50 and control['initial']==initial
    assert all(cfg[t]==control[t] for t in ('seed','batch','epochs','lr','mom','decay','arch','ds','native'))
    x,y=images(loader.dataset.dataset)
    train_ids,val=[torch.tensor(loaders[k].dataset.indices,device='cuda') for k in ('train','val')]
    assert len(train_ids)==N and len(val)==5000
    prep=ref.Prep('CIFAR10',torch.device('cuda'),True,seed)
    cfg.update(initial=initial,gpu=torch.cuda.get_device_name(),torch=torch.__version__,forward=FORWARD)
    save(folder/'config.json',cfg)
    meter=PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    hist=[]
    kj=sec=peak=pmac=0.
    try:
        with (folder/'epochs.jsonl').open('w') as log:
            for e in range(50):
                lr=.5*cfg["lr"]*(1+math.cos(math.pi*e/50))
                opt.param_groups[0]["lr"]=lr
                net.train()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                clock=time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                order=train_ids[torch.tensor(list(loader.sampler),device='cuda')].flatten()
                assert len(order)==N
                for ids in order.split(B):
                    opt.zero_grad(set_to_none=True)
                    out,_=game.gradients(prep(x[ids].float()/255,True),y[ids])
                    game.advance(opt)
                torch.cuda.synchronize()
                sec+=time.perf_counter()-clock
                energy=(meter.read()-start)/1000
                assert energy>0
                kj+=energy
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError('nonfinite logits')
                sizes=np.asarray(game.counts[-STEPS:])
                assert len(game.counts)==STEPS*(e+1)
                assert ((sizes>=0)&(sizes<=COUNTS)).all()
                selected=int(sizes.sum())
                operations,extra=epoch_macs(method,selected)
                with torch.no_grad():
                    diagnostic=game.diagnostics(N)
                    diagnostic['boundary_ratio']=float((game.joint_back-game.boundary).norm())/float(delta0[boundary_name].norm())
                diagnostic['pure_ratio']=(1-.0001)**(STEPS*(e+1))
                pmac+=operations/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h['val'] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                assert (controls[e]['lr'],controls[e]['order'])==(lr,orderhash)
                row=dict(epoch=e+1,steps=STEPS,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=pmac,
                         extra_macs=extra,order=orderhash,rows=[float(sizes.mean())]*6+[N/STEPS],
                         selected=selected,participation=selected/N,zero=int((sizes==0).sum()),one=int((sizes==1).sum()),
                         min_k=int(sizes.min()),max_k=int(sizes.max()))
                row.update(diagnostic)
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                print(folder.name,e+1,round(score*100,2),round(kj,2),round(sec,1),round(peak,2),round(selected/N,4),round(row['mean_uncertainty'],6),round(row['mask_flip_rate'],6),flush=True)
    finally:
        meter.close()
    np.save(folder/'schedule.npy',np.asarray(game.counts,dtype=np.int32))
    tx,ty=images(loaders['test'].dataset)
    assert len(ty)==10000
    test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device='cuda'))
    torch.save(net.state_dict(),folder/'final.pt')
    torch.save(dict(feedback={name:game.mirrored[w] for name,w in net.named_parameters() if w in game.mirrored},
                    optimizer=opt.state_dict(),steps=len(game.counts)),folder/'learning_state.pt')
    assert all(torch.isfinite(w).all() for w in net.state_dict().values())
    assert all(torch.isfinite(s["momentum_buffer"]).all() for s in opt.state.values())
    save(folder/'feedback_check.json',verify_back(game,delta0,len(game.counts)))
    assert verify()==before and 0<test<1
    save(folder/'result.json',dict(config=cfg,final=hist[-1],test=test))
    print('RESULT',folder.name,test,kj,pmac,peak,sec,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
    finally:
        pynvml.nvmlShutdown()

