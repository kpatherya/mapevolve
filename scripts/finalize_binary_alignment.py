"""Verify immutable sources, scan credentials, and package the aligned report."""
from pathlib import Path
import json
import shutil
import zipfile
from dotenv import dotenv_values
from scripts.align_binary_benchmarks import RUN, ROOT, SOURCE, read, save, digest
from scripts.verify_mapevolve_freeze import load_frozen


def main():
    load_frozen()
    original=ROOT/read(SOURCE/'run.json')['source_run']
    verified={}
    for run in [original,SOURCE]:
        hashes=read(run/'output_checksums.json')['sha256']
        changed=[name for name,h in hashes.items() if not (run/name).is_file() or digest(run/name)!=h]
        if changed:raise ValueError('Source run changed: '+str(changed[:5]))
        verified[str(run.relative_to(ROOT))]=len(hashes)
    meta=read(RUN/'protocol.json')
    for name,h in meta['sources'].items():
        if digest(RUN/name)!=h:raise ValueError('Pinned upstream snapshot changed: '+name)
    rows=read(RUN/'per_case.json');assert len(rows)==960
    for r in rows:
        assert type(r['correct']) is bool and type(r['answered']) is bool
        assert r['in_metrics'] and r['status'] in ('answered','abstained','declined')
    html=ROOT/'reports/mapevolve-aligned-binary-results.html'
    qa=read(ROOT/'reports/aligned-binary-dashboard-qa.json')
    assert qa['status']=='passed' and qa['html_sha256']==digest(html)
    for name in ['align_binary_benchmarks.py','build_binary_dashboard.py','check_binary_dashboard.py','finalize_binary_alignment.py','analyze_policy_choices.py']:
        shutil.copyfile(ROOT/'scripts'/name,RUN/name)
    analysis=ROOT/'reports/policy-model-comparison'
    if analysis.exists():
        assert read(analysis/'provenance.json')['source_sha256']==digest(RUN/'per_case.json')
        shutil.copytree(analysis,RUN/'model_choice_analysis',dirs_exist_ok=True)
    shutil.copyfile(ROOT/'reports/binary-dashboard-template.html',RUN/'dashboard-template.html')
    secrets=[v.encode() for k,v in dotenv_values(ROOT/'.env').items() if k.endswith('API_KEY') and v]
    files=[p for p in RUN.rglob('*') if p.is_file() and p.name not in ('output_checksums.json','finalization.json')]
    public_files=files+[html,ROOT/'reports/binary-dashboard-template.html',ROOT/'reports/aligned-binary-dashboard-qa.json']
    if any(key in p.read_bytes() for p in public_files for key in secrets):raise ValueError('Configured API key found in an artifact')
    info={'status':'passed','original_run_files_verified':verified,'source_snapshots_verified':len(meta['sources']),
          'frozen_input_audit':'passed','configured_credential_scan':'passed','browser_qa':'passed',
          'html_sha256':digest(html),'binary_policy_rows':960,'unique_mei_adjudications':310}
    save(RUN/'finalization.json',info)
    files.append(RUN/'finalization.json')
    save(RUN/'output_checksums.json',{'sha256':{str(p.relative_to(RUN)):digest(p) for p in sorted(files)}})
    archive=RUN.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(RUN.rglob('*')):
            if p.is_file():z.write(p,str(Path('binary_alignment')/p.relative_to(RUN)))
        z.write(html,'mapevolve-aligned-binary-results.html')
        z.write(ROOT/'reports/aligned-binary-dashboard-qa.json','dashboard-qa.json')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(info,indent=2));print('Archive:',archive,round(archive.stat().st_size/2**20,1),'MiB')


if __name__=='__main__':main()
