"""CPU Monte Carlo check of all seven conditional KP feedback estimates.
Run from the repository root with
neuron-games/.venv/Scripts/python.exe -B -m ng_continuous.kp_unbiased_check

Only auxiliary predictors are fit on a separate calibration split. Model and
KP weights stay at initialization. No optimizer, training, test set or GPU.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "3"
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import Learning
from ng_v1_frozen.engine import Batch
from ng_v1_frozen.operators import Affine
from . import kp_predictor as kp

ROOT = Path("neuron-games/runs/vgg8b-kp-20261225-2003/diagnostics")
SEED, B, FIT = 7, 6, 12
PREFIX = [2, 3, 3, 4, 4, 5, 6]
LABELS = ["conv1","conv2","conv3","conv4","conv5","conv6","linear1","linear2"]


def mask_draw(h, original_randperm, forward_reverse):
    """Recover the exact selected rows, including the all / empty cases."""
    perms = []
    def capture(*args, **kwargs):
        assert kwargs["generator"] is h.rng
        t = original_randperm(*args, **kwargs)
        perms.append(t.tolist())
        return t
    with patch.object(torch, "randperm", capture):
        forward_reverse()
    seq = iter(perms)
    out = np.zeros((7,B), dtype=bool)
    for i in range(6, -1, -1):
        n,k = int(h.lengths[i]),int(h.k[i])
        ids = list(range(n)) if k in (0,n) else next(seq)
        assert sorted(ids) == list(range(n))
        out[i,ids[:k]] = True
    assert next(seq,None) is None
    assert np.array_equal(out.sum(1),h.k)
    return out


def sample_data():
    ds = study.ref.build_loaders("cifar10",study.ref.CIFAR/"data/raw",SEED)["train"].dataset
    ids = np.random.default_rng(883).choice(ds.indices, (FIT+1)*B, replace=False)
    x = torch.from_numpy(ds.dataset.data[ids]).permute(0,3,1,2).contiguous()
    y = torch.as_tensor(np.asarray(ds.dataset.targets)[ids],dtype=torch.long)
    prep = study.ref.Prep("CIFAR10",torch.device("cpu"),True,571)
    return prep(x.float()/255, True), y, ids


@torch.no_grad()
def check(draws, dest):
    assert draws>=2
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    net = study.ref.build_vgg8b(3,32,10).cpu().train()
    game = Learning(net,"vgg",SEED,dict(mode="current",init="independent",
        reward="power",shared=0),None,[PREFIX]*(FIT+3))
    rule = game.rule
    aff = [op for op in rule.blocks.operators() if isinstance(op,Affine)]
    assert len(aff)==8
    weights = [op.layer.weight for op in aff]
    frozen = [*net.parameters(),*rule.feedback.values()]
    def fingerprint():
        h=hashlib.sha256()
        for t in frozen:
            h.update(t.detach().numpy().tobytes())
        return h.hexdigest()
    original=fingerprint()
    buffers=[(t,t.clone()) for t in net.buffers()]
    x,y,ids = sample_data()
    assert x.device.type=="cpu" and all(w.device.type=="cpu" for w in frozen)
    game.ctrl.rows(B)
    batch=Batch(rule,B)
    logits=rule.blocks.forward(x[-B:],batch)
    batch.error=(logits.softmax(1)-torch.nn.functional.one_hot(y[-B:],10))/B
    def reverse():
        b=copy.copy(batch)
        b.saved=batch.saved.copy()
        rule.blocks.learn(batch.error,b)
        assert not b.saved
    reverse()
    target=[w.grad.clone() for w in weights]
    target2=np.array([float(t.square().sum()) for t in target])
    assert np.isfinite(target2).all() and (target2>0).all()

    # Fit on disjoint training images with full KP verification. No model steps.
    teacher=kp.attach(game,"hybrid",SEED)
    for j in range(FIT):
        teacher.p.fill(1.)
        teacher.begin(y[j*B:(j+1)*B])
        rule.gradients(x[j*B:(j+1)*B], y[j*B:(j+1)*B])
    for t,saved in buffers:
        t.copy_(saved)
    maps={i:a.clone() for i,a in teacher.maps.items()}
    norms=[float(maps[i].norm()) for i in range(7)]
    assert min(norms)>0 and np.isfinite(norms).all()
    teacher.p.fill(1.)
    teacher.begin(y[-B:])
    reverse()
    for w,t in zip(weights,target):
        torch.testing.assert_close(w.grad,t,rtol=2e-4,atol=2e-6)

    # Independently check the exact dual formula on the real calibration risk.
    sample=teacher.hist[0]
    risk,cost=np.array(sample["risk"]),np.array(sample["c"])
    price=float(sample["price"])
    predicted=np.clip(np.sqrt(risk/(cost*price)),kp.FLOOR,1.)
    assert np.allclose(predicted,sample["p"],rtol=1e-11,atol=1e-12)
    assert np.isclose(predicted@cost/cost.sum(),kp.BUDGET)
    # Pull any p=1 off its boundary to exercise all seven corrections. The
    # convex mixture with uniform sampling keeps the same aggregate budget.
    p=.5*(predicted+kp.BUDGET)
    assert np.all((p>0)&(p<1)) and np.isclose(p@cost/cost.sum(),kp.BUDGET)
    assert np.allclose(kp.prices(cost*p**2,cost)[0],p)
    result=dict(seed=SEED,draws=draws,torch=torch.__version__,batch=B,retained=PREFIX,
        device="cpu",threads=torch.get_num_threads(),training_indices=ids.tolist(),
        calibration_batches=FIT,model_feedback_sha256=original,
        implementation_sha256=hashlib.sha256(Path(kp.__file__).read_bytes()).hexdigest(),
        predictor_norms=norms,calibration=sample,requested=p.tolist(),
        state="initialization, fixed retained batch, fully audited maps fitted on disjoint images",
        note="p is halfway between first calibration policy and uniform 0.90, to exercise all boundaries. Relative errors normalize by the same-prefix full KP gradient. RMS standard errors use the sample covariance trace divided by the draw count. linear2 has no stochastic gradient error.",
        layers=[])
    masks=np.empty((draws,7,B),dtype=bool)
    policy=[]
    stats={}
    # Both arms start from the same independent sampling seeds. Keep the
    # noncalibration step fixed, refreshing only its two masking RNG streams.
    for arm in ("hybrid","sparse"):
        h=kp.attach(game,arm,SEED+121)
        h.p=p.copy()
        h.maps={i:t.clone() for i,t in maps.items()} if arm=="hybrid" else {}
        sums=[torch.zeros_like(t) for t in target]
        sse=np.zeros(8)
        for j in range(draws):
            h.counts=[[]]
            if arm=="hybrid":
                for i,a in maps.items():
                    h.maps[i].copy_(a)
            else:
                h.replay=[[],policy[j]]
            h.begin(y[-B:])
            assert not h.calibrate and np.array_equal(h.current,p)
            selected=mask_draw(h,torch.randperm,reverse)
            if arm=="hybrid":
                policy.append(h.counts[-1])
                masks[j]=selected
            else:
                assert np.array_equal(selected,masks[j])
            for i,(w,t) in enumerate(zip(weights,target)):
                delta=(w.grad-t).flatten()
                sums[i].view(-1).add_(delta)
                sse[i]+=float(delta.dot(delta))
            if (j+1)%64==0:
                print(arm,j+1,"of",draws,flush=True)
        mean2=np.asarray([float(s.square().sum()) for s in sums])/draws**2
        mse=sse/draws
        se2=np.maximum(0,mse-mean2)/(draws-1)
        assert np.isfinite(mse).all() and mse[-1]==0
        stats[arm]=dict(relative_mean_error=np.sqrt(mean2/target2),
            relative_rms_se=np.sqrt(se2/target2),relative_mse=mse/target2)
        del sums
    # Check actual inclusion frequency, row by row, using known p. Check
    # empirical dependence too, without testing against a claim of exact zero.
    valid=np.arange(B)[None,:]<np.array(PREFIX)[:,None]
    probs=np.broadcast_to(p[:,None],valid.shape)[valid]
    draws_by_row=masks[:,valid].astype(float)
    freq=draws_by_row.mean(0)
    z=(freq-probs)/np.sqrt(probs*(1-probs)/draws)
    assert np.max(abs(z))<6 and not masks[:,~valid].any()
    corr=np.corrcoef(draws_by_row.T)
    np.fill_diagonal(corr,0.)
    result.update(mask_equality=True,realized=(masks.sum((0,2))/(draws*np.array(PREFIX))).tolist(),
        max_abs_frequency_z=float(max(abs(z))),max_abs_pair_correlation=float(np.max(abs(corr))),
        network_and_feedback_unchanged=fingerprint()==original)
    assert result["network_and_feedback_unchanged"]
    for i,label in enumerate(LABELS):
        d=dict(layer=label)
        for arm in stats:
            d[arm]={k:float(v[i]) for k,v in stats[arm].items()}
        den=d["sparse"]["relative_mse"]
        d["hybrid_to_sparse_squared_error"]=d["hybrid"]["relative_mse"]/den if den else None
        result["layers"].append(d)
        print(label,d,flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"kp_unbiased_check.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed(dest/"kp_unbiased_masks.npz",masks=masks,policy=np.asarray(policy))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--draws",type=int,default=512)
    parser.add_argument("--dest",type=Path,default=ROOT)
    args=parser.parse_args()
    check(args.draws,args.dest)

