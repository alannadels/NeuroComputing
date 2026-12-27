"""One held-out evaluation of the validation-selected BPTT models."""
import sys,json,torch,argparse
from pathlib import Path
from data import load,wisdm
from train import RecurrentLIF,evaluate
from temporal_features import MotionLIF
from bptt_screen import ROOT
p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
args=p.parse_args()
torch.set_num_threads(4)
rows=[]
for ds,variant,epochs in [('SHD','stable',30),('WISDM','rawconv',10)]:
    if ds=='WISDM':
        splits,ids=wisdm(args.root/ds,True)
    else:
        splits=load(args.root,ds)
    for seed in (1,2,3):
        dest=ROOT/f'{ds}_{variant}_{seed}_{epochs}_0.15_0.001'
        net=(RecurrentLIF(700,20) if ds=='SHD' else MotionLIF()).cuda()
        net.load_state_dict(torch.load(dest/'best.pt',map_location='cuda',weights_only=True))
        net.eval()
        hist=[json.loads(line) for line in (dest/'history.jsonl').read_text().splitlines()]
        best=max(hist,key=lambda r:r['val'])
        val=evaluate(net,splits[1],'cuda')
        assert abs(val-best['val'])<1e-6
        row=dict(task=ds,model=variant,seed=seed,best_epoch=best['epoch'],validation=val,final_validation=hist[-1]['val'],test=evaluate(net,splits[2],'cuda'))
        if ds=='WISDM':
            x,y,idx=splits[1]
            row['val_by_subject']={int(k):evaluate(net,(x,y,idx[ids[idx]==k]),'cuda') for k in ids[idx].unique()}
        print(row,flush=True)
        rows.append(row)
(ROOT/'bptt_summary.json').write_text(json.dumps(rows,indent=2))

