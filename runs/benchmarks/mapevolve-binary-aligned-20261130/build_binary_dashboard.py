"""Build one offline HTML explorer for the four binary-scored tasks."""
import base64
import io
import json
from pathlib import Path
from PIL import Image, ImageOps
from scripts.align_binary_benchmarks import RUN, ROOT, TYPES, LABELS, read


def build():
    rows=read(RUN/'per_case.json');images={};missing=[]
    for r in rows:
        paths=[r['image']] if r.get('image') else ['MapEvolve_Images/'+p for p in r.get('images',[])]
        r['image_paths']=paths
        for name in paths:
            if name in images:continue
            p=ROOT/name
            if not p.exists():missing.append(name);continue
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((900,900));buf=io.BytesIO();im.save(buf,'JPEG',quality=80)
                images[name]='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
    registry=read(RUN/'upstream/config/model_registry.json')['models']
    model_labels={m['key']:m.get('display_name',m['key']).replace(' (direct OpenAI API)','') for m in registry}
    data={'rows':rows,'summaries':read(RUN/'summary.json'),'protocol':read(RUN/'protocol.json'),'model_labels':model_labels,
          'verification':read(RUN/'verification.json'),'images':images,'types':TYPES,'policies':LABELS,
          'missing_images':sorted(set(missing))}
    template=(ROOT/'reports/binary-dashboard-template.html').read_text()
    encoded=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    out=ROOT/'reports/mapevolve-aligned-binary-results.html';out.write_text(template.replace('__BINARY_DATA__',encoded))
    print(json.dumps({'file':str(out),'MiB':round(out.stat().st_size/2**20,1),'embedded_images':len(images),'missing_images':sorted(set(missing))}))


if __name__=='__main__':build()
