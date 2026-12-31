"""Measure the head optical frame in base_link over each admitted [start,end) window.
Usage: python tools/camera_motion.py WORK. WORK contains qc.tsv and verified q/TASK.npz.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,sys,time
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from g1 import ROOT,chain,joints,mount_optical

def geodesic(A,B):
    # ||A-B||_F = 2 sqrt(2) sin(theta/2) for proper rotation matrices.
    return np.rad2deg(2*np.arcsin(np.minimum(np.linalg.norm(A-B,axis=(1,2))/np.sqrt(8.),1.)))

def camera_fk(q,mount):
    v=joints(np.zeros((len(q),14)),q[:,:2],q[:,2:])
    return chain('base_link','head_link2',v,len(q))@mount

def metrics(q,rec,l,r):
    pose=mount_optical(dict(p=rec['p_m'],q=rec['q_wxyz']))
    assert r>l and len(q)==rec['frames'] and rec['numeric_ok'] and np.isfinite(q[l:r]).all()
    # Compute the full series to check for movement outside the published training window.
    T=camera_fk(q.astype('f8'),pose)
    p,R=T[:,:3,3],T[:,:3,:3]
    mm=np.linalg.norm(p-p[l],axis=1)*1000
    deg=geodesic(R,R[l])
    d=mm[l:r]; a=deg[l:r]
    step=np.linalg.norm(np.diff(p[l:r],axis=0),axis=1)*1000
    ang=geodesic(R[l+1:r],R[l:r-1])
    ext=np.ptp(q[l:r].astype('f8'),axis=0)
    return dict(max_mm=d.max(),max_deg=a.max(),mm_frame=int(l+d.argmax()),deg_frame=int(l+a.argmax()),
        step_mm=step.max(initial=0),step_deg=ang.max(initial=0),
        over_1mm_or_01deg=int(np.sum((d>1)|(a>.1))),
        full_mm=mm.max(),full_deg=deg.max(),
        head_1_range_deg=np.degrees(ext[0]),head_2_range_deg=np.degrees(ext[1]),
        waist_range_deg=np.degrees(ext[2]),lift_range_mm=1000*ext[3])

def check(row,q,meta,lo,hi):
    # Independent reference via the cached BAAI trajectories and SciPy rotations.
    task=meta['task_id']
    d=ROOT.parents[1]/'standard_v3'/'data'/str(task)
    if not (d/'meta.json').exists():return
    meta0=json.loads((d/'meta.json').read_text())
    if meta0['idx']['episode_index']!=meta['episode_index']:return
    assert np.array_equal(q,np.load(d/'supplement.npz')['q'])
    U=camera_fk(q[lo:hi].astype('f8'),mount_optical(json.loads((d/'local_pose_best.json').read_text())['head']))
    rot=Rotation.from_matrix(U[:,:3,:3])
    assert abs(row['max_deg']-np.degrees((rot[0].inv()*rot).magnitude()).max())<1e-8
    assert abs(row['max_mm']-np.linalg.norm(U[:,:3,3]-U[0,:3,3],axis=1).max()*1000)<1e-7
    row['baai_crosscheck']=True

def run(work):
    cache=work/'stats';cache.mkdir(exist_ok=True)
    qc={(int(x[0]),int(x[1])):x for x in csv.reader(open(work/'qc.tsv'),delimiter='\t')}
    assert len(dropped)==46
    profiles=defaultdict(dict)
    fields=['task_id','episode_index','agibot_episode_id','p_m','q_wxyz','frames','numeric_ok']
    for batch in pq.ParquetFile(ROOT/'metadata/head.parquet').iter_batches(4096,columns=fields):
        for r in batch.to_pylist():profiles[r['task_id']][r['episode_index']]=r
    assert sum(map(len,profiles.values()))==65843
    while True:
        remaining=[]
        for t,records in profiles.items():
            f=work/'q'/f'{t}.npz'
            target=cache/f'{t}.json'
            if not f.exists():
                remaining.append(t);continue
            if target.exists() and target.stat().st_mtime>=max(f.stat().st_mtime,Path(__file__).stat().st_mtime):continue
            with np.load(f) as arr:
                keys=arr['keys'];q=arr['q'];err=json.loads(str(arr['errors']))
            errors={int(e[0]):e[2] for e in err}
            by={};offset=0
            for i,n in keys:
                by[int(i)]=q[offset:offset+n];offset+=n
            assert offset==len(q)
            result=[]
            for i,meta in records.items():
                x=qc[t,i];l,r,n=map(int,x[6:9])
                assert n==meta['frames'] and 0<=l<r<=n
                row=dict(task=t,v3_index=i,episode=meta['agibot_episode_id'],split=x[3],start=l,end=r,frames=n,window_frames=r-l,
                         status='ok',reason='',baai_crosscheck=False)
                if x[2]!='True':row['original_qc']=x[9]
                if i not in by:row.update(status='unverified',reason=errors.get(i,'missing'))
                else:
                    row.update(metrics(by[i],meta,l,r))
                    check(row,by[i],meta,l,r)
                result.append(row)
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(target)
            print(t,len(by),len(errors),flush=True)
        if not remaining or '--watch' not in sys.argv:break
        time.sleep(5)
    print('remaining',remaining)
if __name__=='__main__':run(Path(sys.argv[1]))
