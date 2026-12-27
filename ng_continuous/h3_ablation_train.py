"""One 50-epoch compact H3 ablation. Launch in its own process."""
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
from .h3_ablation_game import MatrixGame, METHODS, macs, FORWARD, DENSE, fixed_count
from .h3_report import verify_saved_weights
from .v1_ablations import verify, save, digest
from .emergent_report import read, rows

N=45000
B=32
STEPS=1407
COUNTS=np.r_[np.full(1406,32),8]


def train(folder,seed,method,bp,donor):
    assert method in METHODS
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    before=verify()
    cfg=dict(arch="vgg",ds="cifar10",native=True,seed=seed,batch=B,epochs=50,lr=.1,mom=.9,
             mode='symmetric' if method.endswith('_sym') else 'kp',decay=.0001,arm=method,
             q=3 if method.startswith('h3_') else None,full_classifier=True,confirm=True)
    cfg["source"]={k:digest(Path(__file__).with_name(k+'.py')) for k in
            ('h3_ablation_game','h3_ablation_train','h3_compact','h3_compact_cuda','h3_power','h2_shared','h2','kp_clocks')}
    oracle=None
    if method=='random_kp':
        assert read(donor/'config.json')['seed']==seed
        oracle=np.load(donor/'schedule.npy')
        assert oracle.shape==(50*STEPS,)
        assert ((oracle>=0)&(oracle<=np.tile(COUNTS,50))).all()
        cfg.update(donor=str(donor),counts_hash=digest(donor/'schedule.npy'))
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b''.join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    assert count_model(net)==(FORWARD,3538944)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    loaders=ref.build_loaders('cifar10',ref.CIFAR/'data/raw',seed)
    loader=loaders['train']
    game=MatrixGame(net,seed,method,None if oracle is None else oracle.tolist())
    if method.endswith('_sym'):
        assert not game.mirrored and all(w is b for w,b in game.feedback.items())
    else:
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
                if oracle is not None:
                    np.testing.assert_array_equal(sizes,oracle[STEPS*e:STEPS*(e+1)])
                if method.startswith('fixed_'):
                    np.testing.assert_array_equal(sizes,fixed_count(COUNTS))
                if method=='dense_kp':
                    np.testing.assert_array_equal(sizes,COUNTS)
                selected=int(sizes.sum())
                operations,extra=macs(method,N,selected)
                pmac+=operations/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h['val'] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                assert (controls[e]['lr'],controls[e]['order'])==(lr,orderhash)
                row=dict(epoch=e+1,steps=STEPS,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=pmac,
                         extra_macs=extra,order=orderhash,rows=[float(sizes.mean())]*6+[N/STEPS],
                         selected=selected,participation=selected/N,zero=int((sizes==0).sum()),one=int((sizes==1).sum()),
                         min_k=int(sizes.min()),max_k=int(sizes.max()))
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                print(folder.name,e+1,round(score*100,2),round(kj,2),round(sec,1),round(peak,2),round(selected/N,4),flush=True)
    finally:
        meter.close()
    np.save(folder/'schedule.npy',np.asarray(game.counts,dtype=np.int32))
    tx,ty=images(loaders['test'].dataset)
    assert len(ty)==10000
    test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device='cuda'))
    torch.save(net.state_dict(),folder/'final.pt')
    torch.save(dict(feedback={name:game.mirrored[w] for name,w in net.named_parameters() if w in game.mirrored},
                    optimizer=opt.state_dict(),steps=len(game.counts)),folder/'learning_state.pt')
    if not game.sym:
        save(folder/'feedback_check.json',verify_saved_weights(folder,cfg))
    else:
        assert all(torch.isfinite(w).all() for w in net.state_dict().values())
        assert all(torch.isfinite(s["momentum_buffer"]).all() for s in opt.state.values())
        assert all(w is b for w,b in game.feedback.items())
    assert verify()==before and 0<test<1
    save(folder/'result.json',dict(config=cfg,final=hist[-1],test=test))
    print('RESULT',folder.name,test,kj,pmac,peak,sec,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
    finally:
        pynvml.nvmlShutdown()

