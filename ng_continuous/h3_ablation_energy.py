"""Summarize the observed energy / accuracy tradeoff without a pass threshold."""
import json
import statistics as stats
from pathlib import Path
import sys
from .h3_ablation_report import ARMS, NAMES, SEEDS, folder, lines, validate, write_csv, save


def summarize(root):
    records={}
    for seed in SEEDS:
        for arm in ARMS:
            p=folder(root,seed,arm)
            if (p/'result.json').exists():
                r=validate(root,seed,arm)
                h=lines(p)
                r['curve']=[[round(t['kj'],4),round(100*t['rolling'],5),t['epoch']] for t in h[2:]]
                records[seed,arm]=r
    paired=[s for s in SEEDS if (s,'h3_kp') in records and (s,'bp32') in records]
    if not paired:
        raise ValueError('No matched H3 and BP pair')
    means=[]
    for arm in ARMS:
        a=[records[s,arm] for s in SEEDS if (s,arm) in records]
        if not a: continue
        out=dict(method=NAMES[arm],seeds=len(a))
        for k in ['test_pct','energy_kj','pmac','peak_mib','seconds','watts','conv_pct']:
            vals=[t[k] for t in a]
            out[k]=stats.mean(vals)
            out[k+'_sd']=stats.stdev(vals) if len(vals)>1 else None
        means.append(out)
    write_csv(root/'method_means.csv',means)
    targets=[]
    for threshold in (90,91,92,93):
        for arm in ARMS:
            runs=[records[s,arm] for s in SEEDS if (s,arm) in records]
            hits=[r for r in runs if r[f'kj{threshold}'] is not None]
            if runs:
                targets.append(dict(validation_threshold=threshold,method=NAMES[arm],completed=len(runs),
                       reached=len(hits),energy_kj_all=stats.mean(r[f'kj{threshold}'] for r in hits)
                       if len(hits)==len(runs) else None))
    write_csv(root/'validation_energy.csv',targets)
    print('METHOD MEANS')
    for t in means:
        print(t['method'],t['seeds'],*[round(t[k],5) if t[k] is not None else '-' for k in
                  ('test_pct','test_pct_sd','energy_kj','energy_kj_sd','pmac','peak_mib','seconds','watts','conv_pct')])
    pairs=[]
    for seed in paired:
        a=records[seed,'h3_kp']
        b=records[seed,'bp32']
        pairs.append(dict(seed=seed,h3_test=a['test_pct'],bp_test=b['test_pct'],
                     test_diff_pp=round(a['test_pct']-b['test_pct'],5),
                     h3_kj=a['energy_kj'],bp_kj=b['energy_kj'],
                     saved_kj=b['energy_kj']-a['energy_kj'],
                     saved_pct=100*(1-a['energy_kj']/b['energy_kj'])))
    print('PAIRS',pairs)
    write_csv(root/'h3_vs_bp.csv',pairs)
    print('TARGETS', [t for t in targets if t['method'] in ('BP 32','H3 KP')])
    payload=json.dumps(dict(records=list(records.values()),names=NAMES,arms=ARMS),allow_nan=False,separators=(',',':'))
    page=PAGE.replace('__PAYLOAD__',payload)
    save(root/'energy.html',page)


PAGE="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neuron Games · Accuracy and training energy</title>
<style>
:root{font:15px/1.48 system-ui,sans-serif;color:#172f3e;background:#f2f5f3}
*{box-sizing:border-box}body{max-width:1120px;margin:auto;padding:32px 3%}h1{font-size:clamp(30px,4vw,48px);line-height:1.15;letter-spacing:-.04em;margin:7px 0}
h2{font-size:19px;line-height:1.3;margin:0 0 6px}small{font-weight:700;color:#487063;letter-spacing:.1em}
p{color:#516678;margin:5px 0 15px}section,.card{background:#fff;border:1px solid #dbe4df;border-radius:14px;padding:18px 22px;margin-bottom:14px}
label{font-weight:600}select{font:inherit;background:white;border:1px solid #b7c8c0;border-radius:6px;padding:6px 10px;color:inherit}
header{display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
.cards{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}.card b{font-size:30px;font-weight:650;display:block;letter-spacing:-.03em;color:#006e61}
.card span{color:#5e7081;font-size:13px}.card strong{font-weight:600;font-size:14px}svg{width:100%;height:auto;overflow:visible}
.chart{min-width:670px}.scroll{overflow-x:auto}.tbl{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
.tbl td,.tbl th{border-bottom:1px solid #e7ede9;padding:9px}.tbl th{font-size:13px;color:#476070}.tbl tr:last-child td{border:0}
.tbl td:first-child,.tbl th:first-child{text-align:left;font-weight:600}
tr[data-a="h3_kp"]{background:#e1f5ed}tr[data-a="bp32"]{background:#ebeffa}
input{accent-color:#006e61}#keys{display:flex;gap:8px 17px;flex-wrap:wrap;margin-bottom:14px}#keys label{cursor:pointer}
.info{font-size:13px;color:#5b6b78}#tip{min-height:29px;font-variant-numeric:tabular-nums;color:#273c45;font-weight:600}
@media(max-width:650px){.cards{grid-template-columns:1fr}.card{padding:10px 16px;margin-bottom:0}.cards{margin-bottom:15px}.card b{font-size:24px}section{padding:16px}}
</style></head><body>
<small>NEURON GAMES &nbsp; / &nbsp; VGG8B &nbsp; · &nbsp; CIFAR-10</small>
<h1>Accuracy and training energy</h1>
<header><span id="meta"></span><label>Show &nbsp;<select id="seed"><option value="all">Mean across shared seeds</option><option value="7">Seed 7</option><option value="8">Seed 8</option><option value="9">Seed 9</option></select></label></header>
<div class="cards" id="cards"></div>
<section>
<header><h2 id="heading">Energy and accuracy</h2><label>View &nbsp;<select id="view"><option value="test">Final test accuracy</option><option value="curve">Validation by energy</option></select></label></header>
<p id="desc"></p><div id="keys"></div>
<div class="scroll"><div class="chart"><svg role="img" aria-label="Accuracy in percent against GPU training energy in kilojoules" viewBox="0 0 960 385" id="plot"></svg></div></div>
<div id="tip" aria-live="polite"></div></section>
<section><h2>Matched outcomes</h2><p id="sub"></p><div class="scroll"><table class="tbl" id="table"></table></div></section>
<section><h2>Energy to a validation accuracy target</h2><p>Each cell gives mean training kJ to first reach the target with a three-epoch validation mean. If some runs missed it, the cell gives the number of hits. All 50 epochs were run regardless.</p><div class="scroll"><table class="tbl" id="targets"></table></div></section>
<p class="info">All comparisons use 45,000 training images per epoch. The small BP batch has more optimizer updates per epoch. Other methods use 32 examples per batch. Both fixed controls use 13 of 32 shuffled rows or 3 of 8 in the last batch. Random KP replays the H3 KP counts from the same seed. H3 symmetric adapts independently. Energy excludes evaluation, setup and the cost of obtaining the replay counts. Peak memory measures PyTorch allocation. MACs are estimates. Seed 7 was used in earlier explorations, including the choice of q=3. The seed-7 BP 32 and H3 KP results came from prior sessions.</p>
<script>
const {records,names,arms}=__PAYLOAD__;
const $=id=>document.getElementById(id);
const colors={bp32:'#3651a1',bp16:'#5b6986',dense_kp:'#885ba4',fixed_sym:'#895615',fixed_kp:'#bb4f24',random_kp:'#99395c',h3_sym:'#337f9e',h3_kp:'#006e5a'};
const avg=vs=>vs.reduce((a,b)=>a+b,0)/vs.length;
const signed=v=>(v>0?'+':'')+v.toFixed(2);
const card=(title,big,sub)=>'<div class="card"><strong>'+title+'</strong><b>'+big+'</b><span>'+sub+'</span></div>';
$('keys').innerHTML=arms.map(a=>'<label style="color:'+colors[a]+'"><input id="key_'+a+'" type="checkbox" checked onchange="draw()"> '+names[a]+'</label>').join('');
function draw(){
 const choice=$('seed').value, curve=$('view').value==='curve';
 const seeds=choice==='all'?[7,8,9].filter(s=>arms.every(a=>records.some(r=>r.seed===s&&r.arm===a))):[Number(choice)];
 const items=arms.map(a=>{
  const rr=records.filter(r=>r.arm===a&&seeds.includes(r.seed));
  if(!rr.length)return null;
  const val=k=>avg(rr.map(r=>r[k]));
  const seq=rr[0].curve.map((pt,i)=>[avg(rr.map(r=>r.curve[i][0])),avg(rr.map(r=>r.curve[i][1])),pt[2]]);
  return {a,rr,val,seq,x:val('energy_kj'),y:val('test_pct')};
 }).filter(Boolean);
 const h=items.find(t=>t.a==='h3_kp'), b=items.find(t=>t.a==='bp32');
 $('meta').textContent='50 epochs  ·  RTX 5080  ·  '+records.length+' of 24 results  ·  Seeds shown '+seeds.join(', ');
 $('cards').innerHTML=h&&b?card('H3 KP vs BP 32 · test accuracy',signed(h.y-b.y)+' points',h.y.toFixed(2)+'% vs '+b.y.toFixed(2)+'%')+
     card('Training energy saved',(b.x-h.x).toFixed(2)+' kJ', (100*(1-h.x/b.x)).toFixed(1)+'% of BP energy saved')+
     card('Training time saved',(b.val('seconds')-h.val('seconds')).toFixed(1)+' s','Average across selected runs'):'';
 $('heading').textContent=curve?'Three-epoch validation accuracy':'Final test accuracy';
 $('desc').textContent=curve?'Hover over a curve to compare cumulative energy and validation accuracy. Each curve joins the observed epochs.':'Higher and farther left means higher test accuracy at lower energy. The smaller dots are the individual seeds. Hover for exact values.';
 const visible=items.filter(t=>$('key_'+t.a).checked);
 const xmin=curve?0:70,xmax=142,ymin=curve?30:90,ymax=curve?96:94.5;
 const X=v=>60+853*(v-xmin)/(xmax-xmin),Y=v=>331-302*(v-ymin)/(ymax-ymin);
 const line=(x1,y1,x2,y2,c,w=1)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'"/>';
 const label=(x,y,txt,col='#536c7a',anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+col+'" font-size="13">'+txt+'</text>';
 const dot=(x,y,r,c,attr)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" '+attr+'/>';
 let s=label(59,16,'Accuracy (%)','#40576a','start')+label(494,377,'Cumulative training energy (GPU kJ)');
 for(let x=curve?0:70;x<=140;x+=curve?20:10)s+=line(X(x),29,X(x),331,'#edf1ef')+label(X(x),350,x);
 for(let y=ymin;y<=ymax;y+=curve?10:.5)s+=line(60,Y(y),913,Y(y),'#e4ece9')+label(49,Y(y)+4,y,'#536c7a','end');
 const hover=[];
 for(const t of visible){
  const c=colors[t.a];
  if(curve){
   s+='<polyline fill="none" stroke="'+c+'" stroke-linejoin="round" stroke-width="'+(t.a==='h3_kp'?3.6:2.2)+'" points="'+t.seq.map(([x,y])=>X(x)+','+Y(y)).join(' ')+'"/>';
   for(const [x,y,e] of t.seq)hover.push([X(x),Y(y),names[t.a]+' · Epoch '+e+' · '+x.toFixed(2)+' kJ · '+y.toFixed(2)+'% validation']);
  }else{
   if(t.rr.length>1)for(const r of t.rr){
    s+=line(X(t.x),Y(t.y),X(r.energy_kj),Y(r.test_pct),c+'66',1.6)+dot(X(r.energy_kj),Y(r.test_pct),3.8,c,'opacity=".62"');
    hover.push([X(r.energy_kj),Y(r.test_pct),names[t.a]+' · Seed '+r.seed+' · '+r.energy_kj.toFixed(2)+' kJ · '+r.test_pct.toFixed(2)+'% test']);
   }
  }
 }
 for(const t of visible){
   const c=colors[t.a],x=curve?t.seq.at(-1)[0]:t.x,y=curve?t.seq.at(-1)[1]:t.y;
   s+=dot(X(x),Y(y),curve?4:7,c,'stroke="white" stroke-width="1.7"');
   if(!curve)hover.unshift([X(x),Y(y),names[t.a]+' · '+x.toFixed(2)+' kJ · '+y.toFixed(2)+'% test']);
 }
 $('plot').innerHTML=s;
 $('tip').textContent='Move the pointer over any point for details.';
 $('plot').onpointermove=e=>{
   if(!hover.length)return;
   const rect=$('plot').getBoundingClientRect(),x=(e.clientX-rect.left)*960/rect.width,y=(e.clientY-rect.top)*385/rect.height;
   const d=p=>(x-p[0])**2+(y-p[1])**2;
   $('tip').textContent=hover.reduce((a,b)=>d(a)<=d(b)?a:b)[2];
 };
 const tr=(a,values)=>'<tr data-a="'+a+'"><td style="color:'+colors[a]+'">'+names[a]+'</td>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 const head=vs=>'<tr>'+vs.map(v=>'<th>'+v+'</th>').join('')+'</tr>';
 $('sub').textContent=choice==='all'?'Means use only seeds completed by all eight methods.':'Final values at epoch 50.';
 $('table').innerHTML=head(['Method','Test %','GPU kJ','PMAC','Peak MiB','Seconds','Mean W','Conv %'])+items.map(t=>tr(t.a,['test_pct','energy_kj','pmac','peak_mib','seconds','watts','conv_pct'].map(k=>t.val(k).toFixed(k==='pmac'?4:2)))).join('');
 $('targets').innerHTML=head(['Method','90%','91%','92%','93%'])+items.map(t=>tr(t.a,[90,91,92,93].map(g=>{
    const hits=t.rr.map(r=>r['kj'+g]).filter(v=>v!=null);
    return hits.length===t.rr.length?avg(hits).toFixed(2)+' kJ':hits.length+' / '+t.rr.length+' reached';
 }))).join('');
}
$('seed').onchange=draw;$('view').onchange=draw;draw();
</script></body></html>"""


if __name__=='__main__':
    summarize(Path(sys.argv[1]))

