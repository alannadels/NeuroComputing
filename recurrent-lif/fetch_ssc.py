"""Fetch official SSC files, checking compressed data before extraction."""
from pathlib import Path
import gzip, hashlib, shutil, urllib.request

def fetch():
    root = Path(__file__).resolve().parents[1] / 'neuron-games/data/SSC'
    root.mkdir(parents=True, exist_ok=True)
    base = 'https://zenkelab.org/datasets/'
    with urllib.request.urlopen(base+'md5sums.txt', timeout=60) as response:
        hashes = {name.lstrip('*'): digest for digest,name in
                  (line.split() for line in response.read().decode().splitlines() if line.strip())}
    for part in ('valid','train','test'):
        out = root / f'ssc_{part}.h5'
        if out.exists():
            continue
        archive = out.with_suffix('.h5.gz')
        print('Fetching', archive, flush=True)
        with urllib.request.urlopen(base+archive.name, timeout=120) as src, archive.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        with archive.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest() != hashes[archive.name]:
                raise ValueError(archive.name)
        tmp = out.with_suffix('.partial')
        with gzip.open(archive,'rb') as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        tmp.replace(out)

if __name__ == '__main__':
    fetch()
