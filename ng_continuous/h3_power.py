"""Power-mean sensitivity of the frozen H3 path. Run arms serially in a dedicated process."""
import json
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pynvml
import torch

from . import h2_shared, h3_trial
from .h2 import admission as rms
from .emergent_report import BP, FIXED, rows, read
from .v1_ablations import digest, save, schedules, verify

REFERENCE = Path("neuron-games/runs/vgg8b-h3-20261226-1430/b32_s7_h3")
ORDER = (3,4,1)


def power_admission(score, q):
    if q == 2:
        return rms(score)
    if q not in (1,3,4):
        raise ValueError(q)
    # There is no need to raise raw scores to high powers. The maximum
    # cancels algebraically, keeping all powers in [0,1] for positive inputs.
    if q == 1:
        r = score
        scale = r.mean()
    else:
        high = score.amax()
        r = score / torch.where(high>0, high, torch.ones_like(high))
        scale = r.pow(q).mean().pow(1./q)
    return (r / torch.where(scale>0, scale, torch.ones_like(scale))).clamp_max_(1)


def preflight():
    verify()
    source = read(REFERENCE/"config.json")["source"]
    for module, sha in source.items():
        assert digest(Path(__file__).with_name(module+".py"))==sha
    for n in (8,32):
        for values in (torch.arange(n).float(),torch.ones(n),torch.zeros(n),torch.eye(n)[0],
                       torch.logspace(-8,8,n)):
            probs=[power_admission(values,q) for q in (1,2,3,4)]
            assert torch.equal(probs[1],rms(values))
            for q,p in enumerate(probs,1):
                m=values.double().pow(q).mean().pow(1./q)
                expected=(values.double()/m).clamp_max(1).float() if m>0 else torch.zeros_like(values)
                torch.testing.assert_close(p,expected)
                torch.testing.assert_close(p,power_admission(values*2,q))
            assert all((x+1e-6>=y).all() for x,y in zip(probs,probs[1:]))
    v1 = np.load(BP.parent/"b32_s7_v1"/"schedule.npy")
    reconstructed = schedules(v1,32,7,"fixed")
    assert np.array_equal(reconstructed,np.load(BP.parent/"b32_s7_kp_fixed"/"schedule.npy"))
    reconstructed[:,-1]=32
    reconstructed[1406::1407,-1]=8
    assert np.array_equal(reconstructed,np.load(FIXED/"schedule.npy"))
    print("PASS H3 hashes, q=2 identity, q ordering, tail and zero inputs, fixed KP provenance",flush=True)


def trial(root,q):
    arm = f"h3_q{q}"
    folder = root/h3_trial.tag(arm,32,7)
    if (folder/"result.json").exists():
        done=read(folder/"result.json")
        assert done["config"]["q"]==q and done["final"]["epoch"]==50
        return
    # Scoped substitutions keep the original H3 runner and its published
    # source hashes intact. They change only the threshold and its metadata.
    def annotate(path,obj):
        if path.name in ("result.json","config.json"):
            c = obj if path.name=="config.json" else obj["config"]
            c["q"]=q
            c["admission"]="min(1,score/power_mean(score,q))"
            c["source"]["h3_power"]=digest(Path(__file__))
        save(path,obj)

    print("START q",q,flush=True)
    with patch.object(h2_shared,"admission",partial(power_admission,q=q)), patch.object(h3_trial,"save",annotate):
        result = h3_trial.train(root,arm,32,7,50,50,True)
    assert h2_shared.admission is rms
    h3_trial.report(root)
    z=result["final"]
    print("RESULT q",q,result["test"],z["val"],z["kj"],z["pmac"],z["mib"],z["sec"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    preflight()
    protocol=dict(reference=str(REFERENCE),order=ORDER,batch=32,seed=7,epochs=50,
        selection="Compare final three-epoch validation means against BP, then energy among qualifying arms. Report all final test scores separately.",
        reference_q=2,source=digest(Path(__file__)))
    save(root/"protocol.json",protocol)
    pynvml.nvmlInit()
    try:
        for q in ORDER:
            try:
                trial(root,q)
            except FloatingPointError as exc:
                print("DIVERGED",q,exc,flush=True)
    finally:
        pynvml.nvmlShutdown()

