"""Summarize squared discrepancy by whole batch, including paired bootstrap uncertainty.
Use only to characterize the frozen-checkpoint diagnostic, never as run-to-run uncertainty.
"""
from pathlib import Path
import csv,numpy as np,json,sys

def run(root):
    data=list(csv.DictReader((root/"chain.csv").open()))
    modes=["uniform","history","current"]
    A=np.empty((3,24,8,4,3))
    A.fill(np.nan)
    for r in data:
        A[modes.index(r["mode"]),int(r["batch"]),int(r["rep"]),int(r["layer"])-1]=[float(r[key]) for key in ("squared_error","norm2","cosine")]
    assert np.isfinite(A).all()
    a=A.mean(2)
    ret={}
    rng=np.random.default_rng(70)
    draw=rng.integers(24,size=(10000,24))
    for i,k in enumerate(modes):
        sums=a[i].sum(0)
        q=sums[:,0]/sums[:,1]
        ratio=a[i,:,:,0].sum(1)/a[0,:,:,0].sum(1)
        def rel(y):
            return (y[:,:,:,0].sum(1)/y[:,:,:,1].sum(1)).mean(1)
        gain=1-rel(a[i,draw])/rel(a[0,draw])
        ret[k]=dict(per_layer_relative_mse=q.tolist(),mean_relative_mse=q.mean(),
                    gain_vs_uniform=1-q.mean()/(a[0,:,:,0].sum(0)/a[0,:,:,1].sum(0)).mean(),
                    mean_cosine=float(a[i,:,:,2].mean()),
                    paired_batch_bootstrap=np.quantile(gain,[.025,.975]).tolist(),
                    lower_summed_error_batches=int(sum(ratio<1)),median_gain_on_summed_error=float(1-np.median(ratio)))
    print(ret)
    (root/"chain_summary.json").write_text(json.dumps(ret,indent=2))

if __name__=="__main__":
    run(Path(sys.argv[1]))

