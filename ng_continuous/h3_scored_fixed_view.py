"""Standalone interactive energy-to-accuracy comparison from audited runs."""
from pathlib import Path
import json
import sys
from .h3_scored_fixed_report import LABELS, CONTROLS


def export(root):
    verified = json.loads((root/'checkpoints.json').read_text())
    data = []
    for arm,label in LABELS.items():
        path = (root if arm=='scored_fixed' else CONTROLS)/f's7_{arm}'
        rows = [json.loads(line) for line in (path/'epochs.jsonl').read_text().splitlines()][2:]
        assert len(rows)==48
        data.append(dict(label=label,test=verified[arm]['correct']/100,
            p=[[r['epoch'],r['kj'],100*r['rolling'],r['sec'],r['mib']] for r in rows]))
    (root/'comparison.html').write_text(PAGE.replace('__ROWS__',json.dumps(data,allow_nan=False)),encoding='utf-8')


PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Neuron Games · Fixed-count comparison</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f8;color:#172438;font:16px/1.5 system-ui;margin:0}main{max-width:1000px;padding:28px 20px;margin:auto}h1{font-size:clamp(24px,4vw,36px);line-height:1.17;margin:.3em 0}small{letter-spacing:.09em;text-transform:uppercase;font-weight:700;color:#42516a}p{color:#465870;margin:8px 0 18px}section{background:white;border:1px solid #d9e1ea;border-radius:15px;padding:18px;margin:16px 0}.legend{display:flex;flex-wrap:wrap;gap:17px;font-size:14px;font-weight:700}svg{width:100%;height:auto;display:block}svg text{font:14px system-ui;fill:#3c506b}input{width:100%;accent-color:#14695a;cursor:pointer}output{font-weight:800;color:#14695a}label{font-weight:650}h2{font-size:19px;margin:0 0 8px}.scroll{overflow-x:auto}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:9px 8px;border-bottom:1px solid #e5eaf0;text-align:right}th:first-child,td:first-child{text-align:left;font-weight:700}tr:last-child td{border:0}.note{font-size:14px}button{border:1px solid #bac6d3;padding:6px 12px;border-radius:6px;background:white;color:#193858;cursor:pointer}button:hover{background:#f1f6f9}button:focus-visible{outline:3px solid #007564}
</style><main>
<small>Neuron Games · CIFAR-10 · VGG8B</small>
<h1>Does choosing the 13 examples matter?</h1>
<p>Batch 32 · Seed 7 · 50 epochs · RTX 5080 · All three use KP with a dense classifier</p>
<section><div class=legend id=key></div>
<svg viewBox="0 0 900 350" role=img aria-label="Rolling validation accuracy against cumulative training energy" id=chart></svg>
<label for=t>Validation target &nbsp; <output id=goal for=t></output></label>
<input type=range id=t min=75 max=93 step=0.1 value=92>
<div id=buttons></div><div class=scroll><table><thead><tr><th>First crossing</th><th>Epoch</th><th>GPU kJ</th><th>Seconds</th><th>Validation</th></tr></thead><tbody id=hits></tbody></table></div>
</section>
<section><h2>After 50 epochs</h2><div class=scroll><table><thead><tr><th>Method</th><th>Test</th><th>GPU kJ</th><th>Seconds</th><th>Peak MiB</th></tr></thead><tbody id=full></tbody></table></div></section>
<p class=note>Validation curves use trailing three-epoch means. Circles show the first epoch at or above the target. Test accuracy was measured only at epoch 50. Uniform 13 uses a shuffled prefix. H3 scores, 13 uses probability-weighted sampling without replacement. Both take three examples on the short tail. GPU energy covers training only. One seed is exploratory.</p>
</main>
<script>
const data=__ROWS__, colors=['#935214','#007260','#6051bd'];
const get=x=>document.getElementById(x),fmt=x=>x.toFixed(2),tag=(d,i)=>'<td style="color:'+colors[i]+'">'+d.label+'</td>';
get('key').innerHTML=data.map((d,i)=>'<span style="color:'+colors[i]+'">● '+d.label+'</span>').join('');
get('full').innerHTML=data.map((d,i)=>{const v=d.p.at(-1);return '<tr>'+tag(d,i)+'<td>'+fmt(d.test)+'%</td><td>'+fmt(v[1])+'</td><td>'+fmt(v[3])+'</td><td>'+fmt(v[4])+'</td></tr>'}).join('');
const X=x=>60+x*9.45,Y=y=>297-(y-45)*5.5;
function render(){
const target=Number(get('t').value);get('goal').textContent=target.toFixed(1)+'%';
let s='<text x="4" y="14">Validation %</text><text x="467" y="346" text-anchor="middle">Cumulative GPU training energy (kJ)</text>';
for(let i=50;i<=95;i+=5){s+='<path stroke="#e1e7ef" d="M60 '+Y(i)+'h813"/><text x="42" y="'+(Y(i)+4)+'" text-anchor="end">'+i+'</text>'}
for(let i=0;i<=80;i+=10)s+='<text x="'+X(i)+'" y="317" text-anchor="middle">'+i+'</text>';
s+='<path stroke="#435c75" stroke-dasharray="5 4" d="M60 '+Y(target)+'h813"/>';
let tab='',marks='';
data.forEach((d,i)=>{
s+='<polyline stroke="'+colors[i]+'" stroke-width="2.6" fill="none" points="'+d.p.map(v=>X(v[1])+','+Y(v[2])).join(' ')+'"/>';
const v=d.p.find(z=>z[2]>=target-1e-9);tab+='<tr>'+tag(d,i);
if(v){marks+='<circle cx="'+X(v[1])+'" cy="'+Y(v[2])+'" r="5.5" fill="'+colors[i]+'" stroke="#fff" stroke-width="1.5"/>';tab+='<td>'+v[0]+'</td><td>'+fmt(v[1])+'</td><td>'+fmt(v[3])+'</td><td>'+fmt(v[2])+'%</td>'}
else tab+='<td colspan="4">Target missed</td>';tab+='</tr>';
});get('chart').innerHTML=s+marks;get('hits').innerHTML=tab;
}
for(const i of [80,85,88,90,91,92,93]){const b=document.createElement('button');b.textContent=i+'%';b.onclick=()=>{get('t').value=i;render()};get('buttons').append(b,' ')}
get('t').oninput=render;render();
</script></html>"""


if __name__=='__main__':
    export(Path(sys.argv[1]))

