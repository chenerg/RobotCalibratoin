"""Collect exact DreamTrue head profiles for the strict v3 subset, without extracting videos."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import math
import numpy as np

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT / "assets/dreamtrue/calibration-data.tar.gz"
if hashlib.sha256(archive.read_bytes()).hexdigest() != '7cd17f087c8aa88757b34c785288cbc4f2f2747e344c8dc58cbc9be4077ea83e':
    raise ValueError("DreamTrue archive checksum mismatch")
with (ROOT / "metadata/strict.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
records, need = {}, {}
for r in rows:
    t,i,e = (int(r[key]) for key in ('task_id','standard_episode_index','agibot_episode_id'))
    path = f"AgibotWorld/param/{t}/{e}/optimize/"
    if path != r['dreamtrue_directory'] or r['id_method'] != 'unique_action' or (t,i) in records:
        raise ValueError(path)
    records[t,i]=dict(task_id=t,episode_index=i,agibot_episode_id=e,frames=int(r['standard_frames']),
                      action_sha256=r['action_sha256'],path=path)
    for file in ('intrinsic_best.json','local_pose_best.json'):
        need[path+file]=records[t,i]
if len(need)!=2*len(records):
    raise ValueError('Ambiguous paths')
# Only read the two named JSON members per selected path. Never extract arbitrary archive paths.
with gzip.open(archive) as f:
    while need:
        h=f.read(512)
        if not h or not h[0]:
            raise ValueError(f"{len(need)} members missing")
        n=int(h[124:136].strip(b' \0') or b'0',8)
        name=h[:100].split(b'\0')[0].decode()
        raw=f.read((n+511)//512*512)[:n]
        if name not in need:
            continue
        record=need.pop(name)
        cal=json.loads(raw)
        head=cal['head']
        if name.endswith("local_pose_best.json"):
            record.update(p_m=head['p'],q_wxyz=head['q'])
            for wrist in ('hand_left','hand_right'):
                pos=cal.get(wrist,{}).get('p')
                record[wrist+'_p_m']=pos if isinstance(pos,list) and len(pos)==3 else None
        else:
            record["K_raw"]={key:float(head[key]) for key in ('w','h','fx','fy','cx','cy','k1','k2','p1','p2','k3')}
for rec in records.values():
    k,p,q=rec['K_raw'],rec['p_m'],rec['q_wxyz']
    rec['numeric_ok']=(len(p)==3 and len(q)==4 and all(math.isfinite(x) for x in [*p,*q,*k.values()])
        and abs(math.sqrt(sum(x*x for x in q))-1)<1e-4 and min(k['fx'],k['fy'],k['w'],k['h'])>0)
print('records',len(records),'numeric_ok',sum(r['numeric_ok'] for r in records.values()))
tcp=json.loads((ROOT/'assets/g1/tcp_frame.json').read_text())
audit=dict(episodes=len(records),convention=tcp['convention'],hands={})
for key,spec in tcp['transforms'].items():
    field=spec['wrist']+'_p_m'
    p=np.asarray([rec[field] or [np.nan]*3 for rec in records.values()])
    T=np.asarray(spec['T_gripper_base_tcp'])
    y=((p-T[:3,3])@T[:3,:3])[:,1]
    ok=np.isfinite(y)&(y < -1e-6)
    for rec,valid in zip(records.values(),ok):
        rec['wrist_side_ok']=bool(rec.get('wrist_side_ok',True) and valid)
    audit['hands'][key]=dict(valid=int(ok.sum()),missing=int((~np.isfinite(y)).sum()),
        wrong_side=int((~ok & np.isfinite(y)).sum()),y_tcp_mm_range=(np.nanpercentile(y,[0,100])*1000).tolist())
audit['both_valid']=sum(r['wrist_side_ok'] for r in records.values())
print(audit)
(ROOT/'checks/wrist_sides.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
pq.write_table(pa.Table.from_pylist(list(records.values())),ROOT/'metadata/head.parquet',compression='zstd')
