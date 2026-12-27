"""Write a self-contained, offline comparison of test values and training history."""
import json
from html import escape
from pathlib import Path
import sys
from .h3_compact_report import report as check

def build(out):
    data,totals=check(out)
    page="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VGG8B · H3 execution experiment</title>
<style>
:root{font:15px/1.5 system-ui,sans-serif;color:#172e3a;background:#f6f7f4}body{max-width:1040px;padding:3vw;margin:auto}
p{color:#536477;margin:6px 0 22px}h1{letter-spacing:-.045em;line-height:1.1;font-size:clamp(30px,4vw,52px);margin:12px 0}
h2{font-size:20px;margin:0}small{font-weight:650;letter-spacing:.08em;color:#526978}section{border:1px solid #dfe4e1;border-radius:14px;background:white;padding:18px 22px;margin-bottom:18px}table{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:10px 9px;border-bottom:1px solid #edf0ef}th{font-size:13px;color:#66798a}td:first-child,th:first-child{text-align:left;font-weight:bold}tr:last-child td{border:0}tr:nth-child(5),tr:nth-child(7){background:#eef9f4}
b{font-variant-numeric:tabular-nums}svg{width:100%;touch-action:pan-y}input[type=range]{width:100%;accent-color:#007c65}select{font:inherit;padding:5px;border-radius:6px}header{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;align-items:center}.legend{display:flex;gap:14px;flex-wrap:wrap}.tbl{overflow:auto}
</style>
<small>NEURON GAMES &nbsp; / &nbsp; VGG8B &nbsp; · &nbsp; CIFAR-10</small>
<h1>H3 · GPU execution and memory</h1>
<p>Batch 32 &nbsp; · &nbsp; Seed 7 &nbsp; · &nbsp; 50 epochs &nbsp; · &nbsp; RTX 5080</p>
<section><h2>Final results</h2><div class=tbl><table>
<tr><th>Method</th><th>Test</th><th>Val, 3 epochs</th><th>GPU kJ</th><th>PMAC</th><th>Peak MiB</th><th>Seconds</th><th>Avg W</th></tr>
__TABLE__
</table></div></section>
<section>
<header><h2>Training by epoch</h2>
<select id="metric" aria-label="Metric"><option value="energy_kj">Cumulative energy (kJ)</option><option value="validation_pct">Validation accuracy (%)</option><option value="rolling_pct">Three-epoch mean accuracy (%)</option><option value="peak_mib">Peak allocated memory (MiB)</option><option value="ms_step">Time per step (ms)</option><option value="epoch_kj">Energy this epoch (kJ)</option><option value="backward_pct">Backward MACs (% of dense)</option><option value="avg_conv1_rows">Mean Conv1 rows</option><option value="pmac">Cumulative PMAC</option><option value="seconds">Elapsed training time (s)</option><option value="epoch_watts">Mean GPU power (W)</option></select></header>
<p>Choose a metric, toggle methods and move the slider to compare checkpoints.</p>
<p id="switches" class="legend"></p>
<header><b id="epoch"></b><div class="legend" id="legend"></div></header>
<svg id="chart" viewBox="0 0 940 340" role="img" aria-label="Metric versus epoch"></svg>
<input type="range" id="range" min="1" max="50" value="50" aria-label="Training epoch">
</section>
<p>Highlighted rows show the new runs. Gray and gold show BP and fixed KP. Dashed curves show the original H3 runs. Optimized H3 keeps the same learning rule and reuses saved activations, encodes pooling decisions and combines selection operations on the GPU. Energy covers training only. Peak memory uses PyTorch allocated bytes. The same seed and order were used in separate sessions. Small differences may not repeat.</p>
<script>
const rows=__DATA__;
const q=id=>document.getElementById(id);
const names=['BP','Fixed KP','Original q=2','Optimized q=2','Original q=3','Optimized q=3'], colors=['#465062','#a85a0b','#8f69aa','#6a37a0','#319a98','#006b67'];
q('switches').innerHTML=names.map((n,i)=>'<label style="color:'+colors[i]+'"><input type="checkbox" checked id="method'+i+'" onchange="draw()"> '+n+'</label>').join('');
const X=e=>61+855*(e-1)/49;
function draw(){
 const key=q('metric').value, e=+q('range').value, filtered=rows.filter(r=>r[key]!=null);
 const vals=filtered.map(r=>r[key]);
 const lo=['validation_pct','rolling_pct','peak_mib','epoch_watts'].includes(key)?Math.floor(Math.min(...vals)/10)*10:0;
 const hi=key.endsWith('pct')?100:Math.ceil(Math.max(...vals)*1.03);
 const Y=v=>292-260*(v-lo)/(hi-lo);
 let s='';
 for(let j=0;j<=4;j++){
  const v=lo+j*(hi-lo)/4, t=Y(v);
  s+='<path stroke="#dfe6e8" d="M61 '+t+' H916"/><text fill="#516675" x="51" y="'+(t+5)+'" text-anchor="end">'+Number(v.toFixed(2))+'</text>';
 }
 for(const i of [1,10,20,30,40,50])s+='<text fill="#516675" text-anchor="middle" x="'+X(i)+'" y="319">'+i+'</text>';
 s+='<path stroke="#73828e" stroke-dasharray="4 5" d="M'+X(e)+' 22 V292"/>';
 let legend='';
 names.forEach((n,i)=>{
  if(!q('method'+i).checked) return;
  const seq=filtered.filter(r=>r.method===n);
  const m=seq.find(r=>r.epoch===e);
  s+='<polyline stroke-linejoin="round" fill="none" stroke="'+colors[i]+'" stroke-width="'+(i===3||i===5?3.5:2.4)+'" stroke-dasharray="'+(i===2||i===4?'6 4':'none')+'" points="'+seq.map(r=>X(r.epoch)+','+Y(r[key])).join(' ')+'"/>';
  if(m)s+='<circle r="5" cx="'+X(e)+'" cy="'+Y(m[key])+'" fill="'+colors[i]+'" stroke="white"/>';
  legend+='<b style="color:'+colors[i]+'">'+n+' &nbsp; '+(m?m[key].toFixed(2):'—')+'</b>';
 });
 q('epoch').textContent='Epoch '+e;
 q('legend').innerHTML=legend;
 q('chart').innerHTML=s;
}
q('range').oninput=draw;q('metric').onchange=draw;
q('chart').onpointermove=ev=>{const rect=q('chart').getBoundingClientRect();q('range').value=Math.round(1+49*((ev.clientX-rect.left)*940/rect.width-61)/855);draw()};
draw();
</script></html>"""
    summary=''.join(f"<tr><td>{escape(t['method'])}</td><td>{t['test_pct']:.2f}%</td><td>{t['rolling_pct']:.2f}%</td><td>{t['energy_kj']:.2f}</td><td>{t['pmac']:.4f}</td><td>{t['peak_mib']:.2f}</td><td>{t['seconds']:.1f}</td><td>{t['avg_watts']:.1f}</td></tr>" for t in totals)
    (out/'comparison.html').write_text(page.replace('__TABLE__',summary).replace('__DATA__',json.dumps(data,allow_nan=False)),encoding='utf-8')

if __name__=='__main__':
    import torch
    torch.set_num_threads(3)
    build(Path(sys.argv[1]))

