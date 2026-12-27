"""Generate a live Markdown report without accessing model checkpoints."""
import json,sys,statistics as st,time
from pathlib import Path


def report(root):
    s=json.loads((root/"summary.json").read_text())
    lines=["# Neuron Games paired study","",
           f"{len(s)} of 97 trials recorded, including failures. Costs cover training only.",
           "A hit requires a trailing three-epoch validation mean of 91.5% on CIFAR-10 or 70% on CIFAR-100.",
           "For misses the costs cover the full run. Best is a validation mean. Test is final epoch only.",
           "MACs count direct affine products and direction probes. Memory is peak PyTorch allocation including resident training data.",
           "","## Confirmation comparisons","",
           "Each row compares NG to the indicated control on a single paired seed. Negative cost changes favor NG.",
           "Budget gap compares the best rolling validation scores within all three of the control’s first-hit resource limits, or its final limits on a miss.",
           "A win requires both arms to hit, strictly lower NG costs for all three resources, and at least equal final test accuracy.","",
           "| Pair | Control | Test gap (pp) | Budget gap (pp) | kJ change | MAC change | Memory change | Win |",
           "|---|---|---:|---:|---:|---:|---:|---|"]
    def curve(name,b):
        rows=[json.loads(line) for line in (root/name/"epochs.jsonl").read_text().splitlines()]
        return max((r["rolling"] for r in rows if r["rolling"] is not None and
                    all(r[k]<=b[k] for k in ("kj","pmac","mib"))),default=None)
    groups={}
    for name,r in s.items():
        if not name.endswith("_ng") or r.get("test") is None:
            continue
        prefix=name[:-3]
        for arm in ("small","full","replay","sym"):
            other=prefix+"_"+arm
            t=s.get(other,{})
            if t.get("test") is None:
                continue
            b=t["hit"] or t["final"]
            a=curve(name,b)
            budget="infeasible" if a is None else f"{100*(a-curve(other,b)):+.2f}"
            test=100*(r["test"]-t["test"])
            delta=[r["hit"][k]/b[k]-1 for k in ("kj","pmac","mib")] if r["hit"] and t["hit"] else []
            costs=" | ".join(f"{x:+.2%}" for x in delta) if delta else "— | — | —"
            win=bool(delta and max(delta)<0 and test>=0)
            lines.append(f"| {prefix} | {arm} | {test:+.2f} | {budget} | {costs} | {win} |")
            groups.setdefault((prefix.rsplit("_",1)[0],arm),[]).append((test,win,delta))
    lines.extend(["","## Paired means",""])
    for (model,arm),g in groups.items():
        changes=[d for _,_,d in g if d]
        means=", ".join(f"{st.mean(x):+.2%}" for x in zip(*changes)) or "unavailable"
        lines.append(f"- {model} vs {arm} over {len(g)} seeds. Test gap {st.mean(x[0] for x in g):+.2f} pp. "
                     f"Wins {sum(x[1] for x in g)}. Mean kJ, MAC and memory changes across {len(changes)} mutual hits were {means}.")
    lines.extend(["","## Individual trials","","| Name | Batch | Best % | Hit | kJ | PMAC | MiB | Test % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for n,r in s.items():
        if "error" in r:
            lines.append(f'| {n} | failed | {r["error"]} | | | | | |')
            continue
        a=r["hit"] or r["final"]
        hit=a["epoch"] if r["hit"] else "miss"
        test="—" if r["test"] is None else f'{100*r["test"]:.2f}'
        lines.append(f'| {n} | {r["config"]["batch"]} | {100*r["best"]:.2f} | {hit} | {a["kj"]:.2f} | {a["pmac"]:.3f} | {a["mib"]:.1f} | {test} |')
    tmp=root/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(root/"report.md")
    return len(s)


if __name__=="__main__":
    root=Path(sys.argv[1])
    last=None
    for _ in range(8640):
        p=root/"summary.json"
        if p.exists() and p.stat().st_mtime_ns!=last:
            stamp=p.stat().st_mtime_ns
            if report(root)==97:
                break
            last=stamp
        if "--watch" not in sys.argv:
            break
        time.sleep(15)

