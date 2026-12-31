"""Check exported browser poses against the separate Python implementation."""
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

replay, out=map(Path,sys.argv[1:3])
read=lambda path:json.loads(path.read_text())
legacy=Path(sys.argv[3]) if len(sys.argv)>3 else None
if legacy:
    assert read(legacy/'info.json')['version']=='tcp-tip-v2'
info=read(out/'info.json')
assert info['version']=='tcp-tip-v3' and info['transform']=='T_head_optical_from_tcp'
legacy_deg=[]
items=[json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
views=read(replay/'tools/tcp-20.json')
views.append(dict(task='709',episode='910291',frame=0,centers=read(replay/'tools/tcp-709.json')))
error_mm=[]
error_deg=[]
frames=0
for row in items:
    views_here=[v for v in views if int(v['task'])==row['task_id'] and int(v['episode'])==row['agibot_episode_id']]
    assert views_here and not row['train_ready']
    b=pq.read_table(out/row['eef_path'])
    assert b['frame_index'].to_pylist()==list(range(row['frames']))
    if legacy:
        old=pq.read_table(legacy/row['eef_path'])
        assert all(b[k].equals(old[k]) for k in ['frame_index','timestamp'])
    frames+=len(b)
    for link in ('left_tcp','right_tcp'):
        x=np.array(b[link].to_pylist())
        assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x[:,3:],axis=1),1,atol=1e-6)
        assert np.all((x[1:,3:]*x[:-1,3:]).sum(1)>=0)
        hand=link.split('_')[0]
        opening=np.array(b[hand+'_opening'].to_pylist())
        assert np.all((opening>=0)&(opening<=1))
        rot=Rotation.from_quat(x[:,3:])
        R=rot.as_matrix()
        assert np.allclose(R.transpose(0,2,1)@R,np.eye(3)) and np.allclose(np.linalg.det(R),1.)
        if legacy:
            before=np.array(old[link].to_pylist())
            assert np.array_equal(before[:,:3],x[:,:3])
            expected=Rotation.from_quat(before[:,3:])*Rotation.from_euler('z',90,degrees=True)
            legacy_deg.append(float(np.rad2deg((expected.inv()*rot).magnitude()).max()))
            assert legacy_deg[-1]<0.0001
        for v in views_here:
            y=next(p for p in v['centers'] if p['link']==link)
            z=x[v['frame']]
            T=np.asarray(y['T_head_optical_from_tcp'])
            assert np.allclose(T[:3,:3],R[v['frame']],atol=1e-6) and np.allclose(T[:3,3],z[:3])
            p=np.array(row['head_profile']['hand_'+hand+'_p_m'])
            m=np.array(info['tcp']['transforms'][link]['T_gripper_base_tcp'])
            assert np.allclose(y['wrist_center_tcp_m'],(p-m[:3,3])@m[:3,:3]) and y['wrist_center_tcp_m'][1]<0
            error_mm.append(float(1000*np.linalg.norm(z[:3]-y['position_m'])))
            a,bq=Rotation.from_quat([z[3:],y['quaternion_xyzw']])
            error_deg.append(float(np.rad2deg((a.inv()*bq).magnitude())))
assert max(error_mm)<0.001 and max(error_deg)<0.001
assert all(p.suffix in {'.parquet','.jsonl','.json','.md'} for p in out.rglob('*') if p.is_file())
print(json.dumps(dict(episodes=len(items),frames=frames,poses_checked=len(error_mm),
                      rotations_checked=2*frames,unchanged_positions=2*frames if legacy else None,
                      max_v2_post_rotation_90deg_error_deg=max(legacy_deg,default=None),
                      max_browser_python_mm=max(error_mm),max_browser_python_deg=max(error_deg)),indent=2))
