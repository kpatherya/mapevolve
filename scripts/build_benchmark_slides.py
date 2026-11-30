"""Export slide-ready benchmark figures, a PDF and a PowerPoint deck.

Uses saved binary outcomes only. No API calls or benchmark changes.
Requires matplotlib and python-pptx in addition to the project environment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import textwrap
import zipfile

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'mapevolve-slide-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/benchmarks/mapevolve-binary-aligned-20261130'
OUT=ROOT/'reports/slide-visuals'
POLICIES=['jev_accuracy','jev_balanced','jev_economy','best_single','cheap_only']
NAMES=['Best','Adaptive','Cheap','Best overall','Cheapest overall']
COLORS=['#315EB5','#17806B','#B17C20','#805BB7','#657987']
TYPES=['cross_view_matching','temporal_comparison','landmark_identification','factual_retrieval']
TASK_NAMES=['Cross-view','Time comparison','Landmark','Factual']
INK='#142638';MUTED='#526579';GRID='#DDE4EB';PALE='#EFF4FA';GREEN='#176B50';RED='#B34141'
STYLE={'font.family':'Arial','font.size':18,'axes.labelcolor':INK,'text.color':INK,
       'xtick.color':MUTED,'ytick.color':INK,'svg.fonttype':'none','pdf.fonttype':42,
       'savefig.facecolor':'white','figure.facecolor':'white','axes.spines.top':False,
       'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False}
for name in ['Arial.ttf','Arial Bold.ttf']:
    p=Path('/System/Library/Fonts/Supplemental')/name
    if p.exists():font_manager.fontManager.addfont(str(p))
plt.rcParams.update(STYLE)


def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROWS=read(RUN/'per_case.json')
SUMMARIES=read(RUN/'summary.json')
BY_CASE={}
for r in ROWS:BY_CASE.setdefault(r['case_id'],{})[r['policy']]=r


def summary(policy,qt='overall_micro'):
    return next(s for s in SUMMARIES if s['policy']==policy and s['query_type']==qt and s['split']=='all')


def header(title,subtitle):
    fig=plt.figure(figsize=(16,9),dpi=200)
    fig.text(.06,.963,'MAPEVOLVE  /  BENCHMARK RESULTS',fontsize=12,color=MUTED,weight='bold')
    fig.text(.06,.898,title,fontsize=35,weight='bold',va='baseline')
    fig.text(.06,.845,subtitle,fontsize=18,color=MUTED,va='baseline')
    return fig


def footer(fig,specific=''):
    if specific:fig.text(.06,.055,specific,fontsize=11,color=MUTED)
    fig.text(.06,.026,'Binary task scoring · historical runs with different prompts/providers · landmark/factual keys await human review',fontsize=10.5,color=MUTED)


def takeaway(fig,text):
    fig.add_artist(FancyBboxPatch((.06,.095),.88,.078,boxstyle='round,pad=0.008,rounding_size=0.008',
                                transform=fig.transFigure,facecolor=PALE,edgecolor='none',zorder=0))
    fig.text(.078,.133,text,fontsize=21,va='center',weight='bold')


def overall():
    fig=header('Best and fixed GPT-5.1 tie overall','192 scored cases per policy · 50 cross-view + 42 time + 50 landmark + 50 factual')
    ax=fig.add_axes([.24,.25,.55,.51]);y=np.arange(5)
    vals=[summary(p)['accuracy']*100 for p in POLICIES]
    ax.barh(y,vals,color=COLORS,height=.57,zorder=2)
    for i,p in enumerate(POLICIES):
        s=summary(p);lo=s['accuracy_ci_low']*100;hi=s['accuracy_ci_high']*100
        ax.errorbar(vals[i],i,xerr=[[vals[i]-lo],[hi-vals[i]]],fmt='none',ecolor=INK,elinewidth=1.4,capsize=4,zorder=3)
        ax.text(103,i-.05,f"{vals[i]:.1f}%",fontsize=25,weight='bold',va='center',clip_on=False)
        ax.text(103,i+.25,f"{s['n_correct']} / {s['n']} correct",fontsize=14,color=MUTED,va='center',clip_on=False)
    ax.set_yticks(y,NAMES,fontsize=21);ax.set_ylim(4.65,-.65);ax.set_xlim(0,100)
    ax.set_xticks(np.arange(0,101,20),[f'{v}%' for v in range(0,101,20)],fontsize=15)
    ax.tick_params(axis='both',length=0,pad=12);ax.xaxis.grid(True,color=GRID,zorder=0)
    ax.set_axisbelow(True)
    ratio=summary('best_single')['mean_cost_usd']/summary('jev_balanced')['mean_cost_usd']
    takeaway(fig,f'Adaptive: 65.6% accuracy at ≈{ratio:.0f}× lower VLM cost than fixed GPT-5.1.')
    footer(fig,'Whiskers: 95% case-bootstrap intervals. VLM cost excludes TypeSafe and evaluation charges.')
    return fig


def task_results():
    fig=header('Accuracy varies sharply by task','Binary accuracy by task · each cell shows accuracy and correct / scored cases')
    ax=fig.add_axes([.24,.25,.70,.49])
    matrix=np.array([[summary(p,t)['accuracy']*100 for t in TYPES] for p in POLICIES])
    cmap=LinearSegmentedColormap.from_list('slide_blue',['#F4F7FC','#D7E4F5','#7198CD','#204B89'])
    ax.imshow(matrix,vmin=0,vmax=100,cmap=cmap,aspect='auto')
    ax.set_yticks(np.arange(5),NAMES,fontsize=21)
    counts=[summary('jev_accuracy',t)['n'] for t in TYPES]
    ax.set_xticks(np.arange(4),[f'{name}\nn = {n}' for name,n in zip(TASK_NAMES,counts)],fontsize=19)
    ax.xaxis.tick_top();ax.tick_params(axis='both',which='both',length=0,pad=15)
    ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=5)
    for i,p in enumerate(POLICIES):
        for j,t in enumerate(TYPES):
            s=summary(p,t);v=matrix[i,j];c='white' if v>=63 else INK
            label=f'{v:.1f}'.rstrip('0').rstrip('.')+'%'
            ax.text(j,i-.08,label,ha='center',va='center',fontsize=25,weight='bold',color=c)
            ax.text(j,i+.23,f"{s['n_correct']} / {s['n']}",ha='center',va='center',fontsize=14,color=c)
    takeaway(fig,'Landmark identification remains hardest: only 18–32% accuracy.')
    footer(fig,'Factual retrieval: 30 supplied records + 12 supplied EXIF questions + 8 missing-evidence controls. Darker = higher accuracy.')
    return fig


def cost_accuracy():
    fig=header('Adaptive trades some accuracy for much lower cost','Historical mean VLM cost per 1,000 queries · all 192 cases · logarithmic cost axis')
    ax=fig.add_axes([.12,.27,.79,.49]);ax.set_xscale('log');ax.set_xlim(.045,6.3);ax.set_ylim(25,100)
    ax.set_xticks([.05,.1,.5,1,5],['$0.05','$0.10','$0.50','$1','$5'],fontsize=17)
    ax.set_yticks([30,40,50,60,70,80,90,100],[f'{v}%' for v in [30,40,50,60,70,80,90,100]],fontsize=16)
    ax.minorticks_off();ax.tick_params(length=0,pad=10);ax.grid(axis='y',color=GRID)
    ax.set_xlabel('VLM cost per 1,000 queries (USD)',fontsize=18,labelpad=17)
    ax.set_ylabel('Binary accuracy',fontsize=18,labelpad=14)
    positions={'jev_accuracy':(2.0,89),'jev_balanced':(.087,83),'jev_economy':(.40,42),
               'best_single':(1.28,65),'cheap_only':(.052,35)}
    for i,p in enumerate(POLICIES):
        s=summary(p);x=s['mean_cost_usd']*1000;y=s['accuracy']*100
        ax.scatter(x,y,s=205 if i==0 else 150,marker='D' if i==0 else 'o',
                   facecolor='white' if i==0 else COLORS[i],edgecolor=COLORS[i],linewidth=2.2,zorder=4+i)
        tx,ty=positions[p]
        ax.annotate(f'{NAMES[i]}\n{y:.1f}% · ${x:.3f}',xy=(x,y),xytext=(tx,ty),fontsize=17,weight='bold',
                    color=COLORS[i],ha='left',va='center',arrowprops={'arrowstyle':'-','color':COLORS[i],'lw':1.2,'shrinkA':6,'shrinkB':9})
    gap=(summary('best_single')['n_correct']-summary('jev_balanced')['n_correct'])/192*100
    takeaway(fig,f'Adaptive is ≈31× cheaper in VLM cost, with {gap:.1f} percentage points less accuracy.')
    footer(fig,'VLM-only cost; TypeSafe/evaluation excluded. Pair GPT-5.1 cost is estimated; historical prices and execution differ.')
    return fig


def model_choices():
    fig=header('Equal accuracy can hide different model choices','Different final model from the fixed baseline · counts follow the same cases')
    for panel,(left,right,label,color) in enumerate([
        ('jev_accuracy','best_single','Best vs Best overall',COLORS[0]),
        ('jev_economy','cheap_only','Cheap vs Cheapest overall',COLORS[2])]):
        ax=fig.add_axes([.23+panel*.405,.29,.265,.43])
        ax.set_title(label,fontsize=22,weight='bold',pad=20)
        ax.set_xlim(0,100);ax.set_ylim(3.65,-.6)
        for j,t in enumerate(TYPES):
            cases=[r for r in BY_CASE.values() if r[left]['query_type']==t]
            n=len(cases);d=sum(r[left]['model']!=r[right]['model'] for r in cases);v=100*d/n
            ax.barh(j,100,color='#E7ECF1',height=.55)
            ax.barh(j,v,color=color,height=.55)
            if d:ax.text(v/2,j,str(d),ha='center',va='center',fontsize=23,weight='bold',color='white')
            ax.text(104,j,f'{d} / {n}',fontsize=19,weight='bold',va='center',clip_on=False)
        ax.set_yticks(range(4),TASK_NAMES if panel==0 else ['']*4,fontsize=18)
        ax.set_xticks([0,50,100],['0%','50%','100%'],fontsize=15)
        ax.tick_params(length=0,pad=10)
        ax.set_xlabel('Cases using a different model',fontsize=15,labelpad=14)
    takeaway(fig,'Best differs on 28/192 cases; Cheap differs on 125/192 cases.')
    footer(fig,'Colored portion = different model; gray = same model. Best uses GPT-5.1 on all 100 landmark/factual cases.')
    return fig


def different_outcomes():
    fig=header('Different models often produce the same binary score','Only cases where the routed policy and fixed baseline used different models')
    colors=['#21836F','#DCE3EA','#315EB5','#D47B49']
    names=['Both correct','Both wrong','Only routed policy correct','Only fixed baseline correct']
    ax=fig.add_axes([.08,.37,.84,.39]);ax.set_xlim(0,100);ax.set_ylim(1.5,-.5)
    outcomes=[]
    for i,(left,right,label) in enumerate([('jev_accuracy','best_single','Best vs Best overall'),('jev_economy','cheap_only','Cheap vs Cheapest overall')]):
        cc=[r for r in BY_CASE.values() if r[left]['model']!=r[right]['model']]
        counts=[sum(r[left]['correct'] and r[right]['correct'] for r in cc),
                sum(not r[left]['correct'] and not r[right]['correct'] for r in cc),
                sum(r[left]['correct'] and not r[right]['correct'] for r in cc),
                sum(not r[left]['correct'] and r[right]['correct'] for r in cc)]
        outcomes.append(counts);pos=0
        for j,count in enumerate(counts):
            if not count:continue
            w=count/len(cc)*100
            ax.barh(i,w,left=pos,color=colors[j],height=.49)
            ax.text(pos+w/2,i,str(count),ha='center',va='center',fontsize=25,weight='bold',color=INK if j==1 else 'white')
            pos+=w
        ax.text(0,i-.38,f'{label}  ·  n = {len(cc)}',fontsize=21,weight='bold')
    ax.set_yticks([]);ax.set_xticks([0,25,50,75,100],['0%','25%','50%','75%','100%'],fontsize=16);ax.tick_params(length=0,pad=12)
    for j,(c,n) in enumerate(zip(colors,names)):
        x=.08+(j%2)*.43;y=.275-(j//2)*.045
        fig.add_artist(FancyBboxPatch((x,y-.007),.014,.018,boxstyle='square,pad=0',transform=fig.transFigure,facecolor=c,edgecolor='none'))
        fig.text(x+.023,y,n,fontsize=16,va='center')
    takeaway(fig,'Cheap wins 24 cases and loses 5: net +19 correct answers (+9.9 pp overall).')
    footer(fig,'Segment labels are case counts. Best and Best overall are both correct on all 28 cases with different models.')
    return fig


def add_images(fig,case,rect):
    x,y,w,h=rect
    paths=[ROOT/case['image']] if case.get('image') else [ROOT/'MapEvolve_Images'/p for p in case['images']]
    for i,path in enumerate(paths):
        with Image.open(path) as im:im=ImageOps.exif_transpose(im).convert('RGB');pixels=np.asarray(im)
        gap=.008
        ax=fig.add_axes([x+i*(w+gap)/len(paths),y,(w-gap*(len(paths)-1))/len(paths),h],zorder=2)
        ax.imshow(pixels);ax.axis('off')


def example_cases():
    fig=header('Different model choices can tie, help, or hurt','Three saved examples · answer summaries shown below · scoring keys unchanged')
    examples=[
        {'id':'CV-P01','title':'Same result','question':'Do these photos show the same building?',
         'left':'Best: Gemini 3.1 Pro','left_answer':'Same building · correct','left_good':True,
         'right':'Best overall: GPT-5.1','right_answer':'Same building · correct','right_good':True,
         'key':'Key: same building (George Tower)'},
        {'id':'MEI-FR-042','title':'Cheap wins','question':'Give the capture date. Does IMG_0108 establish its year?',
         'left':'Cheap: Gemma 3 27B','left_answer':'EXIF date; filename not proof · correct','left_good':True,
         'right':'Cheapest: Gemma 3 4B','right_answer':'Says IMG_0108 implies 2026 · incorrect','right_good':False,
         'key':'Key: EXIF records 2026-09-18; filename does not establish year'},
        {'id':'CV-X06','title':'Cheap loses','question':'Do these look-alike buildings match?',
         'left':'Cheap: Gemma 4 31B','left_answer':'Same building · incorrect','left_good':False,
         'right':'Cheapest: Gemma 3 4B','right_answer':'Different buildings · correct','right_good':True,
         'key':'Key: different buildings (Kendeda / Clough)'},
    ]
    for i,e in enumerate(examples):
        x=.06+i*.30;w=.28
        fig.add_artist(FancyBboxPatch((x,.21),w,.58,boxstyle='round,pad=0.008,rounding_size=0.008',
                                    transform=fig.transFigure,facecolor='#F6F8FB',edgecolor=GRID,zorder=0))
        fig.text(x+.015,.763,e['id'],fontsize=13,color=MUTED,weight='bold')
        fig.text(x+.015,.72,e['title'],fontsize=24,weight='bold')
        fig.text(x+.015,.681,textwrap.fill(e['question'],43),fontsize=15,color=MUTED,va='top',linespacing=1.25)
        add_images(fig,next(iter(BY_CASE[e['id']].values())),[x+.015,.475,w-.03,.145])
        fig.text(x+.015,.437,e['left'],fontsize=16,weight='bold')
        fig.text(x+.015,.405,textwrap.fill(e['left_answer'],43),fontsize=14,color=GREEN if e['left_good'] else RED,va='top',linespacing=1.3)
        fig.text(x+.015,.343,e['right'],fontsize=16,weight='bold')
        fig.text(x+.015,.311,textwrap.fill(e['right_answer'],43),fontsize=14,color=GREEN if e['right_good'] else RED,va='top',linespacing=1.3)
        fig.text(x+.015,.253,textwrap.fill(e['key'],49),fontsize=12,color=MUTED,va='top')
    takeaway(fig,'A shared score can hide different model choices and different answer quality.')
    footer(fig,'Examples are task-level binary outcomes. The factual example includes supplied EXIF metadata; the date is not inferred from pixels.')
    return fig


COMMON_NOTES='''These figures use the saved aligned binary benchmark, not the original strict 4/4 rubric threshold. There are 192 scored cases per policy (50 cross-view, 42 temporal, 50 landmark, 50 factual); five temporal examples are excluded. Appropriate abstention earns credit for unanswerable cases. MEI references are AI drafted and need human review. Pair verdicts were imported unchanged from policy-benchmark commit eaa16aaa86ae4c867adc343863fa08c35ae55711. MEI binary adjudication is reference-based and differs from the pair benchmark's label-blind verdict extraction. Historical providers, prompts, dates and failover differ; this is a descriptive comparison. Cases share images/buildings; case-bootstrap intervals are exploratory. Same case/model answers are cached and reused across policies, not independent replications. Best means Jev Accuracy; Adaptive means Jev Balanced; Cheap means Jev Economy. Best overall is the fixed GPT-5.1 prior-registry baseline, and Cheapest overall is fixed Gemma 3 4B. Factual tasks comprise 30 supplied building records, 12 supplied EXIF records and eight missing-evidence controls.'''


def check_layout(fig):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height();outside=[]
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():continue
        box=artist.get_window_extent(renderer)
        if box.x0 < -2 or box.y0 < -2 or box.x1>w+2 or box.y1>h+2:outside.append(artist.get_text())
    if outside:raise ValueError('Text outside slide bounds: '+str(outside))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    saved_hashes=read(RUN/'output_checksums.json')['sha256']
    for name in ['per_case.json','summary.json']:
        assert digest(RUN/name)==saved_hashes[name],'Saved benchmark source changed: '+name
    for p,expected in zip(POLICIES,[140,126,116,140,97]):
        rr=[r for r in ROWS if r['policy']==p]
        assert len(rr)==192 and sum(r['correct'] for r in rr)==expected==summary(p)['n_correct']
    figures=[('01_overall_accuracy',overall,'Overall micro accuracy (equal weight per scored case). Whiskers are saved 95% case-bootstrap intervals, 2000 resamples, seed 20261115. Adaptive vs GPT-5.1 cost ratio uses pooled saved mean VLM costs; TypeSafe and evaluation costs excluded.'),
             ('02_accuracy_by_task',task_results,'The task matrix shows binary accuracy and exact correct/case counts. Factual performance reflects supplied records/metadata and abstention, not unaided historical knowledge. Landmark accuracy is 18–32% across policies.'),
             ('03_accuracy_vs_cost',cost_accuracy,'Cost is historical VLM-only USD per 1000 queries at the observed task mix, not current pricing or 1000 newly run queries. Pair GPT-5.1 cost is estimated, MEI GPT-5.1 cost is OpenRouter-reported. Pooled values come from a rounded per-case export. Point labels are rounded. Accuracy is overall micro accuracy.'),
             ('04_model_choice_differences',model_choices,'Counts compare final model identifiers per case, not initial choices or answer wording. Best differs from GPT-5.1 on 22 cross-view and 6 temporal cases, and 0 landmark/factual. Cheap differs from Gemma 3 4B on 34 cross-view, 40 temporal, 32 landmark and 19 factual cases.'),
             ('05_outcomes_when_models_differ',different_outcomes,'Bars normalize each comparison to its number of different-model cases. Best n=28: both correct on 28. Cheap n=125: both correct 37, both wrong 59, only Cheap correct 24, only fixed baseline correct 5. Net gain is 19/192 = 9.8958 percentage points over all scored cases. Same-model cases necessarily reuse their cached outcome.'),
             ('06_concrete_examples',example_cases,'Answer text is paraphrased in this figure, not quoted verbatim. See original per_case.json for full text. CV-P01: Best Gemini 3.1 Pro and fixed GPT-5.1 both correctly match George Tower. MEI-FR-042: Gemma 3 27B uses supplied EXIF and rejects the filename as proof; Gemma 3 4B attributes a year to IMG_0108 and fails the filename distinction. CV-X06: Cheap selected Gemma 4 31B and incorrectly matched Kendeda with Clough; Gemma 3 4B correctly rejected the match.')]
    manifest=[];notes={}
    with PdfPages(OUT/'mapevolve_benchmark_figures.pdf') as pdf:
        for stem,build,note in figures:
            fig=build();check_layout(fig);files=[]
            for ext in ['png','svg','pdf']:
                path=OUT/f'{stem}.{ext}';fig.savefig(path,dpi=200);files.append(path.name)
            pdf.savefig(fig);plt.close(fig)
            notes[stem]=note+'\n\n'+COMMON_NOTES
            manifest.append({'figure':stem,'files':files,'notes':notes[stem]})
    deck=Presentation();deck.slide_width=Inches(16);deck.slide_height=Inches(9)
    deck.core_properties.title='MapEvolve benchmark results and policy comparison'
    for stem,_,_ in figures:
        slide=deck.slides.add_slide(deck.slide_layouts[6]);slide.shapes.add_picture(str(OUT/f'{stem}.png'),0,0,width=deck.slide_width,height=deck.slide_height)
        slide.notes_slide.notes_text_frame.text=notes[stem]
    deck.save(OUT/'mapevolve_benchmark_visualizations.pptx')
    # Quick visual index; full-resolution images remain separate.
    contact=Image.new('RGB',(1600,1450),'#E8EDF3');draw=ImageDraw.Draw(contact)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
    for i,(stem,_,_) in enumerate(figures):
        with Image.open(OUT/f'{stem}.png') as im:im=im.resize((760,428),Image.Resampling.LANCZOS)
        x=20+(i%2)*800;y=15+(i//2)*480;contact.paste(im,(x,y));draw.text((x,y+437),stem.replace('_',' '),fill=INK,font=font)
    contact.save(OUT/'preview.png')
    shutil.copyfile(RUN/'summary.csv',OUT/'source_binary_summary.csv')
    shutil.copyfile(ROOT/'reports/policy-model-comparison/summary.csv',OUT/'source_model_comparison.csv')
    shutil.copyfile(__file__,OUT/'build_benchmark_slides.py')
    source_files=[RUN/'per_case.json',RUN/'summary.json',ROOT/'reports/policy-model-comparison/summary.json']
    metadata={'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in source_files},'source_pair_commit':'eaa16aaa86ae4c867adc343863fa08c35ae55711',
              'size_pixels':[3200,1800],'aspect_ratio':'16:9','figures':manifest,'new_api_calls':0,
              'tools':{'matplotlib':matplotlib.__version__,'python-pptx':__import__('pptx').__version__}}
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (OUT/'speaker_notes.json').write_text(json.dumps(notes,indent=2)+'\n')
    (OUT/'README.txt').write_text('''MapEvolve slide visuals

Use the PNG files to insert figures into Google Slides, or upload mapevolve_benchmark_visualizations.pptx to import all six slides. Each PNG is 3200 x 1800, 16:9. SVG files preserve vector text/shapes for editing; PDFs are vector exports. The PPTX uses full-slide PNGs with methodology and interpretation in speaker notes.

Suggested short presentation: 01 overall accuracy, 02 task results, 04 model choices, and 05 differing-model outcomes. Use 03 for cost discussion and 06 for concrete examples.

All charts use saved binary outcomes. Original 0-4 grades and benchmark outputs are unchanged. Costs are VLM-only, not full-system costs. Factual questions mostly include supplied evidence. Historical execution differs between benchmark sets; MEI answer keys still await human review.

Source CSVs, hashes, notes and generator are included. Rebuild from the repository with: .venv/bin/python -m scripts.build_benchmark_slides
Additional figure dependencies: matplotlib and python-pptx.
''')
    from dotenv import dotenv_values
    secrets=[v.encode() for k,v in dotenv_values(ROOT/'.env').items() if k.endswith('API_KEY') and v]
    files=[p for p in OUT.iterdir() if p.is_file()]
    assert not any(key in p.read_bytes() for p in files for key in secrets),'Credential found in figure artifacts'
    for stem,_,_ in figures:
        with Image.open(OUT/f'{stem}.png') as im:assert im.size==(3200,1800)
    assert len(Presentation(OUT/'mapevolve_benchmark_visualizations.pptx').slides)==6
    assert all(digest(ROOT/p)==h for p,h in metadata['source_sha256'].items())
    assert all(digest(RUN/name)==saved_hashes[name] for name in ['per_case.json','summary.json'])
    (OUT/'verification.json').write_text(json.dumps({'status':'passed','data_counts_verified':True,'source_inputs_unchanged':True,
          'figure_count':6,'slide_count':6,'size_pixels':[3200,1800],'text_inside_slide_bounds':True,'configured_credential_scan':'passed'},indent=2)+'\n')
    archive=OUT.parent/'mapevolve-slide-visuals.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():z.write(p,str(Path('mapevolve-slide-visuals')/p.name))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'figures':len(figures),'directory':str(OUT),'deck':str(OUT/'mapevolve_benchmark_visualizations.pptx'),'archive_MiB':round(archive.stat().st_size/2**20,1)},indent=2))


if __name__=='__main__':main()
