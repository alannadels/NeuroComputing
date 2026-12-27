"""Sequential ablation queue. One child per trial, writes logs even if the UI disconnects."""
from pathlib import Path
import os
import sys
import subprocess
import time
import json
import hashlib
from datetime import datetime
from .h3_ablation_report import ARMS, SEEDS, folder, report, save, read, validate

ORDER={
  7:('bp32','h3_kp','bp16','random_kp','h3_sym','fixed_sym','fixed_kp','dense_kp'),
  8:('bp32','h3_sym','h3_kp','random_kp','fixed_kp','fixed_sym','dense_kp','bp16'),
  9:('bp32','dense_kp','fixed_sym','fixed_kp','h3_kp','random_kp','h3_sym','bp16')
}
for s,v in ORDER.items():
    assert sorted(v)==sorted(ARMS) and v.index('h3_kp')<v.index('random_kp')


def shas():
    path=Path(__file__).parent
    names=['h3_ablation_game','h3_ablation_train','h3_ablation_test','h3_ablation_bp','h3_compact',
           'h3_compact_cuda','h3_power','h2_shared','h2','kp_clocks']
    return {k:hashlib.sha256((path/(k+'.py')).read_bytes()).hexdigest() for k in names}


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    plan=[(s,a) for s in SEEDS for a in ORDER[s]]
    protocol=dict(arms=[f's{s}_{a}' for s,a in plan],seeds=list(SEEDS),epochs=50,train=45000,val=5000,
        test=10000,arch='VGG8B',ds='CIFAR-10',q=3,lr=.1,decay=.0001,momentum=.9,
        fixed='13/32 or 3/8; all convolutional layers',
        random='uniform without replacement, exact H3 counts per seed, per step, gain n/k',
        primary=['h3_kp minus random_kp','h3_kp minus h3_sym','h3_kp minus fixed_kp','h3_kp minus bp32'],
        selection='Report every epoch-50 test. No early stopping or retuning. Seed 7 is exploratory.',
        code=shas())
    if (root/'protocol.json').is_file():
        assert read(root/'protocol.json')==protocol
    else:
        save(root/'protocol.json',json.dumps(protocol,indent=2))
    def status(stage,name,child=None):
        data=dict(updated=datetime.now().isoformat(timespec='seconds'),pid=os.getpid(),child=child,stage=stage,arm=name,
                  finished=[f's{s}_{a}' for s,a in plan if (folder(root,s,a)/'result.json').is_file()])
        save(root/'status.json',json.dumps(data,indent=2))
        print(data['updated'],stage,name,len(data['finished']),'of',len(plan),flush=True)
    def command(name,module,*args):
        # All commands and filenames are fixed by this experiment.
        with (root/(name+'.log')).open('a',encoding='utf-8') as log:
            p=subprocess.Popen([sys.executable,'-B','-u','-m','ng_continuous.'+module,*map(str,args)],
                         stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            status('running',name,p.pid)
            rc=p.wait()
        if rc:
            status('failed',name)
            print((root/(name+'.log')).read_text(errors='replace')[-1800:],flush=True)
            raise RuntimeError((name,rc))
        status('completed',name)
    # The initial full-every-example control may have been started separately.
    b16=folder(root,7,'bp16')
    if (b16/'epochs.jsonl').exists() and not (b16/'result.json').exists():
        status('waiting for existing run','s7_bp16')
        while not (b16/'result.json').exists():
            if time.time()-(b16/'epochs.jsonl').stat().st_mtime>300:
                status('stalled','s7_bp16')
                raise RuntimeError('BP16 log did not advance for 5 minutes')
            time.sleep(3)
    if (root/'STOP').exists():
        status('paused','before checks')
        return
    report(root)
    command('checks','h3_ablation_test',root)
    for seed,arm in plan:
        d=folder(root,seed,arm)
        name=f's{seed}_{arm}'
        if (d/'result.json').is_file():
            validate(root,seed,arm)
            continue
        if (root/'STOP').exists():
            status('paused',name)
            return
        if (root/'PAUSE').exists():
            status('paused',name)
            while (root/'PAUSE').exists():
                if (root/'STOP').exists():return
                time.sleep(5)
        assert shas()==protocol['code']
        if d.exists() and any(d.iterdir()):
            raise RuntimeError(f'Preserving unfinished directory {d}. Resume at a fresh trial boundary.')
        if arm.startswith('bp'):
            command(name,'h3_ablation_bp',d,seed,arm[2:])
        else:
            command(name,'h3_ablation_train',d,seed,arm,folder(root,seed,'bp32'),folder(root,seed,'h3_kp'))
        validate(root,seed,arm)
        report(root)
    assert len(report(root))==24
    status('complete','all')


if __name__=='__main__':
    run(Path(sys.argv[1]))

