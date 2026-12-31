"""Summarize verified motion windows and create a self-contained, filterable HTML report."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'checks'/'camera_motion'
out.mkdir(exist_ok=True)
def write_csv(name,rows):
    with open(out/name,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        writer.writeheader();writer.writerows(rows)
def report(rows):
    ok=[x for x in rows if 'max_mm' in x]
    for x in rows:
        x['original_qc']=x.get('original_qc','')
        x['flagged']=bool(x['original_qc'] or x['status']!='ok')
    thresholds=[(.1,.01),(.5,.05),(1,.1),(2,.2),(5,.5),(10,1),(20,2)]
    measures={}
    for split in ['all','train','validation','eligible','clean','flagged']:
        s=[x for x in ok if split=='all' or x['split']==split or (split=='eligible' and x['split'] in ('train','validation')) or (split=='clean' and not x['flagged']) or (split=='flagged' and x['flagged'])]
        if not s:continue
        stats={}
        for k in ['max_mm','max_deg','step_mm','step_deg']:
            v=np.array([r[k] for r in s])
            stats[k]=dict(zip(['p50','p90','p95','p99','p99.9','max'],np.percentile(v,[50,90,95,99,99.9,100]).tolist()))
        n=len(s)
        measures[split]=dict(episodes=n,frames=sum(x['window_frames'] for x in s),thresholds=[],stats=stats)
        for mm,deg in thresholds:
            passed=sum(x['max_mm']<=mm and x['max_deg']<=deg for x in s)
            measures[split]['thresholds'].append(dict(mm=mm,deg=deg,fixed=passed,over=n-passed,percent=100*passed/n))
    for x in ok:
        d=x['max_mm']>1;a=x['max_deg']>.1
        x['classification']='both' if d and a else 'translation' if d else 'rotation' if a else 'fixed'
    over=sorted([x for x in ok if x['classification']!='fixed'],key=lambda r:-max(r['max_mm'],10*r['max_deg']))
    skip=[x for x in rows if x['flagged']]
    assessed=[r for r in rows if r['status'] in ['ok','suspect']]
    info=dict(windowed_including_flagged=len(assessed),
              fixed_including_flagged=sum(x['max_mm']<=1 and x['max_deg']<=.1 for x in assessed),
              suspect_reasons=Counter(r['reason'] for r in rows if r['status']=='suspect'),
              matched=len(rows),measured=len(ok),flagged=len(skip),original_qc=Counter(x['original_qc'] for x in rows if x['original_qc']),
              checked_against_BAAI=sum(x['baai_crosscheck'] for x in ok),splits=measures,
              flags=Counter(x['classification'] for x in ok),affected_tasks=Counter(x['task'] for x in over),
              outside_only=sum(x['classification']=='fixed' and (x['full_mm']>1 or x['full_deg']>.1) for x in ok),
              one_frame_over=sum(x['over_1mm_or_01deg']==1 for x in over))
    write_csv('episodes.csv',rows)
    write_csv('fixed.csv',[r for r in ok if r['classification']=='fixed'])
    write_csv('over_limit.csv',over)
    write_csv('flagged.csv',skip)
    write_csv('tasks.csv',[dict(task=t,measured=len(s),fixed=sum(x['classification']=='fixed' for x in s),
        over=sum(x['classification']!='fixed' for x in s),max_mm=max(x['max_mm'] for x in s),max_deg=max(x['max_deg'] for x in s))
        for t in sorted({x['task'] for x in ok}) if (s:=[x for x in ok if x['task']==t])])
    (out/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k!='splits'}))
    print(measures['all'])
    payload=[[x[k] for k in ['task','v3_index','episode','max_mm','max_deg','mm_frame','deg_frame','start','end','over_1mm_or_01deg']]+[{'train':0,'validation':1}.get(x['split'],2),int(x['flagged'])] for x in ok]
    html=Path(__file__).with_name('camera_report.html').read_text().replace('__ROWS__',json.dumps(payload,separators=(',',':'))).replace('__EXCLUDED__',str(len(skip))).replace('__TOTAL__',str(len(rows)))
    (out/'index.html').write_text(html)

if __name__=='__main__':
    source=Path(sys.argv[1])
    rows=[r for f in sorted((source/'stats').glob('*.json')) for r in json.load(open(f))]
    if '--preview' not in sys.argv:
        assert len(rows)==len({(r['task'],r['v3_index']) for r in rows})==65843
        assert all('max_mm' in r for r in rows)
        assert sum(bool(r.get('original_qc')) for r in rows)==17
    if (out/'crosscheck.json').exists():
        audit={(int(e['task']),int(e['episode'])):e for e in json.load(open(out/'crosscheck.json'))}
        for row in rows:
            key=(row['task'],row['episode'])
            if key in audit:
                assert all(abs(row[k]-audit[key][k])<1e-6 for k in ('max_mm','max_deg'))
                row['baai_crosscheck']=True
    report(rows)
