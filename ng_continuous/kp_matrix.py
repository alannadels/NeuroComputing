"""Sequential run plan. One model on the GPU at a time. Safe restart at arm boundaries."""
from .kp_trial import (Path,json,verify,train,readrows,PRIOR,BP,save,report,torch,
                       pynvml,tag,digest,schedule,np)
import time,sys,traceback

SCREEN=['32/align','32/weight','32/both','32/bp_norm','32/adaptive','32/initial','128/kp','128/bp']
PRED=['32/hybrid','32/sparse','32/replace']
FULL=['32/align','32/weight','32/both','32/bp_norm','32/adaptive','32/initial',
      '32/hybrid','32/sparse','32/replace','128/kp','128/bp','32/sym','32/dense']

def main(root,wait_for_clocks=False):
    assert verify()
    z=readrows(PRIOR)
    expected=[(r['order'],r['lr']) for r in z]
    refs={}
    for arm,p in [('kp',PRIOR),('bp',BP)]:
        cfg=json.loads((p/'config.json').read_text())
        assert cfg["epochs"]==50 and cfg['batch']==32 and cfg['seed']==7
        assert cfg['initial']==json.loads((PRIOR/'config.json').read_text())['initial']
        assert cfg['lr']==.1 and cfg['mom']==.9 and cfg['decay']==1e-4
        assert [(r['order'],r['lr']) for r in readrows(p)]==expected
        assert len(expected)==50 and all(r['steps']==1407 for r in readrows(p))
        refs[arm]=dict(folder=str(p),result_sha256=digest(p/'result.json'))
    assert np.array_equal(schedule(32,50),np.load(PRIOR/"schedule.npy"))
    from .kp_predictor import INTERVAL,LAYERS,FLOOR,BUDGET
    meta=dict(pilot_only=SCREEN+PRED,full=FULL,prior=refs,seed=7,epochs=50,
              calibration_every=INTERVAL,feedback_connections=LAYERS,floor=FLOOR,
              verification_budget=BUDGET,
              predictor_sha256=digest(Path(__file__).with_name("kp_predictor.py")),
              heads_sha256=digest(Path(__file__).with_name("kp_boundary_pilot.py")))
    save(root/'plan.json',meta)
    if wait_for_clocks:
        print("Network-wide queue waiting for the active six-arm clock experiment",flush=True)
        until=time.monotonic()+3600
        while not (root/'full'/'b32_s7_initial'/'result.json').exists():
            if time.monotonic()>until:
                raise TimeoutError("Check the clock runs before resuming the queue")
            time.sleep(10)
        time.sleep(6)
    for group,arms,epochs in [('full',FULL,50)]:
        base=root/group
        base.mkdir(exist_ok=True)
        for label in arms:
            b,arm=label.split('/')
            b=int(b)
            name=tag(arm,b,7)
            print(time.ctime(),'RUN',group,label,flush=True)
            if arm=='sparse' and not (base/tag("hybrid",b,7)/"counts.npy").exists():
                print("No hybrid telemetry, sparse control deferred",flush=True)
                continue
            try:
                r=train(base,arm,b,7,epochs,50,group=='full')
                report(base)
                print(time.ctime(),'RESULT',label,'test',r["test"],'val',r['final']['val'],flush=True)
            except FloatingPointError as exc:
                save(base/name/"failure.json",dict(reason=str(exc)))
                traceback.print_exc()
                continue
    print('MATRIX COMPLETE',flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        main(Path(sys.argv[1]),"--wait-for-clocks" in sys.argv)
    finally:
        pynvml.nvmlShutdown()

