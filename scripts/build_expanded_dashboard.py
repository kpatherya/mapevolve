"""Build the offline five-policy explorer, keeping the v1 report unchanged."""
import base64
import io
import json
import re
from pathlib import Path
from PIL import Image,ImageOps
from jev_router.dataset import ROOT
from scripts.run_expanded_benchmark import DEFAULT_RUN, STRATEGIES, read, response_dir


def make_template():
    html=(ROOT/'reports/dashboard-template.html').read_text()
    html=html.replace('cheapest_eligible','cheapest_overall').replace('jev_adaptive','adaptive').replace('strongest','best_overall')
    html=re.sub(r"const KEYS=.*?;",'const KEYS='+json.dumps(list(STRATEGIES))+';',html)
    html=re.sub(r"const NAMES=.*?;",'const NAMES='+json.dumps({'best':'Best','adaptive':'Adaptive','cheap':'Cheap','best_overall':'Best overall','cheapest_overall':'Cheapest overall'})+';',html)
    html=re.sub(r"const COLORS=.*?;","const COLORS={best:'var(--best)',adaptive:'var(--adaptive)',cheap:'var(--economy)',best_overall:'var(--strong)',cheapest_overall:'var(--cheap)'};",html)
    html=html.replace('filtered.length*3','filtered.length*KEYS.length')
    html=html.replace("s[1]>s[0]","score(c,'adaptive')>score(c,'cheapest_overall')").replace("s[2]>s[1]","score(c,'best_overall')>score(c,'adaptive')")
    html=html.replace("${['C','A','S'][i]}","${({best:'B',adaptive:'A',cheap:'C',best_overall:'BO',cheapest_overall:'CO'})[k]}")
    html=html.replace('Scores: C / A / S','Scores: B / A / C / BO / CO')
    html=html.replace('All strategies score 4','All five policies score 4').replace('All strategies','All policies')
    html=html.replace('Adaptive beats cheapest','Adaptive beats cheapest overall').replace('Strongest beats adaptive','Best overall beats adaptive')
    html=html.replace('Strongest accuracy','Best overall accuracy').replace('Cases scoring above cheapest','Cases scoring above cheapest overall')
    html=html.replace('Same-model strategy selections','Same-model policy selections')
    html=html.replace('100 / 300','100 / 500').replace('all 300 strategy results','all 500 strategy results')
    html=html.replace('November 15, 2026','November 28, 2026').replace('Georgia Tech · Frozen benchmark','Georgia Tech · Five-policy extension')
    html=html.replace('Benchmark results</h1>','Five-policy benchmark results</h1>')
    html=html.replace('← Previous','Previous').replace('Next →','Next').replace('Browse matching cases →','Browse matching cases')
    html=html.replace('Cheapest baseline','Cheapest overall baseline').replace('Strongest baseline','Best overall baseline')
    html=html.replace('Known VLM + grading cost','Known combined sample cost').replace('DATA.status.known_vlm_and_judge_cost_usd','DATA.status.all_sample_known_cost_usd')
    html=html.replace("['Adaptive preference','Balanced']","['Adaptive modes','Best: Accuracy; Adaptive: Balanced; Cheap: Economy']")
    html=html.replace('Jev classification & adaptive routing','Jev classification & all three adaptive routes')
    options='<option value="">All policies</option>'+''.join(f'<option value="{k}">{label}</option>' for k,(label,_) in STRATEGIES.items())
    html=re.sub(r'(<select id="focus">).*?(</select>)',lambda m:m[1]+options+m[2],html)
    note='<div class="notice"><b>Historical extension</b><span>Best uses Jev Accuracy; Adaptive uses Balanced; Cheap uses Economy. Best overall and Cheapest overall are fixed baselines. Best selects GPT-5.1 on all 100 cases, so its results match Best overall. Matching November 15 samples are reused; 19 missing pairs were collected for this extension.</span></div>'
    html=html.replace('<div class="filters" id="filters">',note+'<div class="filters" id="filters">')
    html=html.replace('VLM cost</th><th>API time / case</th>','VLM $/query</th><th>Mean API s</th><th>Median API s</th><th>p95 API s</th>')
    html=html.replace('${money(m.cost)}</td><td>${Number.isFinite(m.api)?m.api.toFixed(2)+\'s\':\'—\'}</td>', '${money(m.cost/m.n)}</td><td>${Number.isFinite(m.api)?m.api.toFixed(2):\'—\'}</td><td>${Number.isFinite(m.median)?m.median.toFixed(2):\'—\'}</td><td>${Number.isFinite(m.p95)?m.p95.toFixed(2):\'—\'}</td>')
    html=html.replace('function metric(cases,k){',"function quantile(xs,p){const a=xs.filter(x=>x!=null).sort((a,b)=>a-b);if(!a.length)return NaN;const i=(a.length-1)*p,l=Math.floor(i);return a[l]+(a[Math.ceil(i)]-a[l])*(i-l);}\nfunction metric(cases,k){")
    html=html.replace("n:cases.length,accuracy:","n:cases.length,median:quantile(answers.map(a=>a.api_seconds),.5),p95:quantile(answers.map(a=>a.api_seconds),.95),accuracy:")
    # Coincident policies have one accurately placed mark and individually clickable labels.
    start=html.index('function scatter(){');end=html.index('\nfunction heat()',start)
    html=html[:start]+'''function scatter(){if(!filtered.length){$('scatter-chart').innerHTML='<div class="empty">No matching cases</div>';return;}
const pp=KEYS.map(k=>({k,...metric(filtered,k)}));const costs=pp.map(p=>p.cost/p.n).filter(x=>x>0),lo=Math.floor(Math.log10(Math.min(...costs)))-.25,hi=Math.ceil(Math.log10(Math.max(...costs)))+.25,x=v=>68+(Math.log10(Math.max(v,10**lo))-lo)/(hi-lo)*415,y=v=>225-v*185;
let svg='<svg class="scatter" viewBox="0 0 540 285" role="img" aria-label="Policy accuracy versus mean VLM cost; coincident policies are grouped">';
for(const v of [0,.25,.5,.75,1])svg+=`<line x1="68" x2="483" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="57" y="${y(v)+4}" text-anchor="end" class="svg-label">${v*100}%</text>`;
for(let e=Math.ceil(lo);e<=Math.floor(hi);e++)svg+=`<text x="${x(10**e)}" y="248" text-anchor="middle" class="svg-label">$${(10**e).toFixed(e<0?-e:0)}</text>`;
const groups=new Map();for(const p of pp){const key=(p.cost/p.n).toPrecision(10)+'/'+p.accuracy.toPrecision(10);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(p);}
let i=0;for(const group of groups.values()){const p=group[0],name=group.length>1?group.length+' policies':NAMES[p.k],labelY=y(p.accuracy)+(i++%2?-17:24);svg+=`<circle cx="${x(p.cost/p.n)}" cy="${y(p.accuracy)}" r="9" fill="${COLORS[p.k]}" tabindex="0" role="button" data-point="${p.k}" aria-label="${group.map(p=>NAMES[p.k]).join(', ')}: ${pct(p.accuracy)}"><title>${group.map(p=>NAMES[p.k]).join(' + ')} · ${pct(p.accuracy)} · ${money(p.cost/p.n)} per query</title></circle><text x="${x(p.cost/p.n)}" y="${Math.max(18,labelY)}" text-anchor="middle" class="svg-value">${name}</text>`;}
svg+='<text x="275" y="277" text-anchor="middle" class="svg-label">Mean VLM cost per query (USD, log scale)</text></svg>';$('scatter-chart').innerHTML=svg+'<div class="legend">'+KEYS.map(k=>`<button class="link-btn" data-point="${k}">${dot(k)}${NAMES[k]}</button>`).join('')+'</div>';}
''' + html[end:]
    css='''<style>
:root{--best:#3e70b2;--economy:#ad7421}[data-theme=dark]{--best:#8db3ef;--economy:#e5bc67}
body{font-size:16px}.field,.legend,.bar-name,.bar-value,.bar-group-title,.dist-top,.heat,.list-head,.case-item .question,table,.metrics b,.prob{font-size:14px}
.case-item .id,.score-chip,.metrics small,th,.pill,.badge,.small,.panel-head p,.inline-note,.footer{font-size:12px}.answer-text,.reference p{font-size:16px}
.score-chips{flex-wrap:wrap}.heat{grid-template-columns:135px repeat(3,1fr)}.notice{align-items:flex-start}.bar-row{grid-template-columns:135px 1fr 45px}
select{appearance:none;padding-right:30px;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12'%3E%3Cpath d='m2 4 4 4 4-4' fill='none' stroke='%23899cac' stroke-width='1.5'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 10px center}
@media(max-width:760px){.bar-row{grid-template-columns:120px 1fr 42px}.heat{grid-template-columns:125px repeat(3,1fr)}.heat button{padding:13px 3px}.notice{display:block}.notice b{display:block;margin-bottom:4px}.shell{padding-inline:12px}h1{font-size:27px}.hero p{font-size:15px}}
</style>'''
    return html.replace('</head>',css+'</head>')


def build(run=DEFAULT_RUN):
    assert read(run/'status.json')['complete'],'Five-policy run incomplete'
    registry={m['key']:m for m in read(run/'effective_registry.json')['models']};data_cases=[];images={}
    for c in read(run/'frozen_inputs/cases.json')['cases']:
        cp=run/'cases'/c['case_id'];answers={};image=c['images'][0]
        if image not in images:
            with Image.open(ROOT/image) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1000,1000));b=io.BytesIO();im.save(b,'JPEG',quality=82)
                images[image]='data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
        for s,key in read(cp/'strategies.json').items():
            folder=response_dir(run,c['case_id'],key);replies=sorted((folder/'vlm_sdk').glob('response_*.json'),key=lambda p:int(p.stem.split('_')[-1]));sdk=read(replies[-1]) if replies else {}
            answers[s]={'model':key,'model_label':'GPT-5.1 · OpenRouter' if key=='OPENAI_FRONTIER_VISION' else registry.get(key,{}).get('display_name',key or 'Declined'),
                        'result':read(folder/'result.json'),'grade':read(folder/'grade.json'),'check':read(folder/'check.json'),
                        'api_seconds':sdk.get('elapsed_seconds',0),'response_metadata':sdk.get('response',{}).get('response_metadata',{}),
                        'artifact_directory':str(folder.relative_to(ROOT)),'sample_reused':not str(folder).startswith(str(run))}
        data_cases.append({**c,'image':image,'overlap':c['case_id'] in read(run/'run.json')['protocol']['prior_image_overlap_case_ids'],
                           'classification':read(cp/'classification.json'),'routing':read(cp/'routing.json'),'answers':answers})
    data={'cases':data_cases,'images':images,'run':read(run/'run.json'),'status':read(run/'status.json'),'verification':read(run/'verification.json'),
          'completion':read(run/'completion.json'),'macro':[]}
    template=make_template();encoded=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    destination=ROOT/'reports/mapevolve-five-policy-results.html';destination.write_text(template.replace('__BENCHMARK_DATA__',encoded))
    print('Built',destination,round(destination.stat().st_size/2**20,1),'MiB')


if __name__=='__main__':build()
