"""Batch-32 paired study. Resume at a completed trial by reusing the directory."""
import sys,time,json
from pathlib import Path
import torch,pynvml
from .intrinsic_trial import train,report,tag,save,verify,digest

ARMS=('kp_scale','kp_memory','sym_scale','sym_memory',
      'kp_trust','kp_game','kp_allocation','sym_replay','sym_trust','sym_game',
      'bp_scale','bp_memory','bp_replay')

def main(root,wait):
    verify()
    root.mkdir(exist_ok=True,parents=True)
    manifest=dict(arms=ARMS,batch=32,seed=7,epochs=50,source={p.name:digest(p) for p in Path(__file__).parent.glob('intrinsic*.py') if p.name!='intrinsic_report.py'})
    save(root/'plan.json',manifest)
    if wait:
        print('Queued after first four runs',flush=True)
        end=time.monotonic()+2100
        while not (root/tag('sym_memory',32,7)/'result.json').exists():
            if time.monotonic()>end:
                raise RuntimeError("check first four runs")
            time.sleep(8)
        time.sleep(6)
    for arm in ARMS:
        directory=root/tag(arm,32,7)
        if arm.endswith(('_allocation','_replay')) and not (root/tag('kp_game',32,7)/'gains.npy').exists():
            print('DEFER missing game',arm,flush=True)
            continue
        print(time.ctime(),'RUN',arm,flush=True)
        try:
            r=train(root,arm,32,7,50,50,True)
        except FloatingPointError as exc:
            save(directory/'failure.json',dict(reason=str(exc)))
            print('FAILED',arm,exc,flush=True)
            continue
        report(root)
        print(time.ctime(),'RESULT',arm,r['test'],r['final']['kj'],r['final']['pmac'],flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        main(Path(sys.argv[1]),'--wait' in sys.argv)
    finally:
        pynvml.nvmlShutdown()

