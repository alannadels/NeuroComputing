"""Serial launch on Windows. Use the existing ResNet queue's process handle."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys
import time
from report import render


def wait_for_runner(pid, prior):
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE,wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x100000,False,pid)
    if handle:
        try:
            print('Waiting for ResNet-18 PID',pid,flush=True)
            if kernel.WaitForSingleObject(handle,0xffffffff) != 0:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)
    elif len(list(prior.glob('*/results.json'))) != 12:
        raise RuntimeError('Cannot verify ResNet runner status')
    print('ResNet runner exited;',len(list(prior.glob('*/results.json'))),'runs complete',flush=True)


def launch(out):
    start = time.time()
    with (out/'queue.log').open('x') as log, (out/'errors.log').open('x') as err:
        proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('run.py')),
                                 'queue','--mobile','--out',str(out)],stdout=log,stderr=err)
        print('MobileNetV2 running',proc.pid,flush=True)
        while True:
            try:
                render(out)
                done = sum(p.read_bytes().count(b'\n') for p in out.glob('*/epochs.jsonl'))
                if done >= 5:
                    eta = datetime.now()+timedelta(seconds=(time.time()-start)*(1500-done)/done)
                    (out/'eta.txt').write_text(f'{done}/1500 epochs. Approximate finish {eta:%Y-%m-%d %H:%M} local time.')
            except (OSError,ValueError) as exc:
                print('Report refresh deferred',exc,flush=True)
            if proc.poll() is not None:
                render(out)
                sys.exit(proc.returncode)
            time.sleep(30)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pid',type=int)
    parser.add_argument('prior',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    render(args.out)
    wait_for_runner(args.pid,args.prior)
    launch(args.out)
