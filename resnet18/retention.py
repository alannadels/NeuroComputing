"""Paired FP32 ResNet-18 retention study. See README for the decision rule."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import run
from local import Local, Retained, build

SEEDS = range(4,10)
ARMS = ('bp','ng','retained')


def verify(classes):
    torch.manual_seed(4)
    net = build(classes)
    ref,trial = Local(net,4),Retained(net,4)
    x = torch.randn(128,3,32,32,device='cuda')
    y = torch.arange(128,device='cuda') % classes
    original = trial.update_pair
    seen = []
    def checked(signal,cache):
        for t in (cache[0],cache[3]):
            assert t.dtype==torch.float32 and len(t)==len(signal)==trial.next_rows
            assert t.untyped_storage().nbytes()==t.numel()*4
        seen.append(len(signal))
        return original(signal,cache)
    trial.update_pair = checked
    for n in (96,64):
        trial.next_rows = n
        state = {k:v.clone() for k,v in net.named_buffers()}
        expected,_ = ref.gradients(x,y,force=n)
        grads = [p.grad.clone() for p in net.parameters()]
        stats = [v.clone() for v in net.buffers()]
        for k,v in net.named_buffers():
            v.copy_(state[k])
        net.zero_grad(set_to_none=True)
        actual,used = trial.gradients(x,y)
        assert used==n and seen[-20:]==[n]*20
        for a,b in [(actual,expected), *zip(stats,net.buffers()),
                    *zip(grads,(p.grad for p in net.parameters()))]:
            torch.testing.assert_close(a,b,atol=0,rtol=0)
    # Exercise decision timing and reward accounting on both sides of step 18.
    trial = Retained(net,4)
    decisions = []
    choose = trial.budget.choose
    def observe_choice():
        decisions.append(trial.budget.steps)
        return choose()
    trial.budget.choose = observe_choice
    for i in range(28):
        n = trial.next_rows
        assert trial.gradients(x,y)[1]==n and n in (64,96)
        assert decisions==list(range(9,i+2,9))
    print(classes,'FP32 logits, gradients, BN state, compact storage and decision timing passed',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--verify-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.verify_only:
        torch.use_deterministic_algorithms(True)
        for classes in (10,100):
            verify(classes)
        raise SystemExit()
    subprocess.run([sys.executable,__file__,str(args.out),'--verify-only'],check=True,
                   env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    args.out.mkdir(parents=True,exist_ok=True)
    run.pynvml.nvmlInit()
    try:
        orders = list(itertools.permutations(('retained','ng','bp')))
        for seed,order in zip(SEEDS,orders):
            for ds,epochs in [('cifar10',50),('cifar100',200)]:
                for arm in order:
                    dest = args.out/f'{ds}-{seed}-{arm}'
                    if not (dest/'results.json').exists():
                        run.run(dest,ds,arm,seed,epochs)
                    if arm=='retained':
                        rows = [json.loads(s) for s in (dest/'epochs.jsonl').read_text().splitlines()]
                        sizes = [n for row in rows for n in row['sizes']]
                        assert len(sizes)==351*epochs and set(sizes)<={64,96}
                        assert sizes[:9]==[96]*9
                        assert all(len(set(sizes[i:i+9]))==1 for i in range(0,len(sizes),9))
                results = [json.loads((args.out/f'{ds}-{seed}-{a}'/'results.json').read_text()) for a in ARMS]
                assert len({r['initial'] for r in results})==1
                print('PAIRED',ds,seed,results,flush=True)
    finally:
        run.pynvml.nvmlShutdown()
