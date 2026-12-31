"""Generate inspection-only EEF sidecars. No RGB decoding, training acceptance or writes to source."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1 import ROOT, URDF, TCP, head_tcp
import unified55

SOURCE = '/mnt/sfs/public/datasets/agibot/standard_v3'
def require(test, message):
    if not test:
        raise ValueError(message)


def episode(rec, source, out, layout):
    t, i, n = rec['task_id'], rec['episode_index'], rec['frames']
    meta=json.loads((source/'meta.json').read_text())
    idx=meta['idx']
    signature=hashlib.sha256(json.dumps(meta['ep']['action_config'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    require(rec['numeric_ok'] and signature==rec['action_sha256'], 'Calibration or signature mismatch')
    require(int(meta['task'])==t and idx['episode_index']==meta['ep']['episode_index']==i and meta['ep']['length']==n, 'Index mismatch')
    b=pq.read_table(source/'state.parquet')
    require(b['frame_index'].to_pylist()==list(range(n)) and set(b['episode_index'].to_pylist())=={i}, 'Invalid frame key')
    st=np.asarray(b['state_unified'].to_pylist(), dtype=float)
    raw=np.asarray(b['source.state_unified'].to_pylist(), dtype=float)
    require(np.all(st[:,:14]==raw[:,:14]) and np.all(np.array(b['mask_state'].to_pylist())[:,:14]==1), 'Missing or transformed inputs')
    proof=json.loads((source/'supplement.json').read_text())
    require(proof['arm_max_error']==proof['gripper_max_error']==0 and proof['start']==0 and proof['frames']>=n,'Body mismatch')
    with np.load(source/'supplement.npz', allow_pickle=False) as supplement:
        head = supplement['q'][:, :2]
    pose=dict(p=rec['p_m'],q=rec['q_wxyz'])
    cal=json.loads((source/'local_pose_best.json').read_text())
    require(pose==cal['head'],'Head pose mismatch')
    require(TCP['convention']=='tcp-tip-v3' and rec['wrist_side_ok'], 'Unverified tool frame')
    for spec in TCP['transforms'].values():
        wrist=spec['wrist']
        p=rec[wrist+'_p_m']
        require(p==cal[wrist]['p'], 'Wrist pose mismatch')
        T=np.asarray(spec['T_gripper_base_tcp'])
        require(((np.asarray(p)-T[:3,3]) @ T[:3,1]) < -1e-6, 'Wrist must be on the negative TCP Y side')
    opening=st[:,28:30]
    require(np.all(np.array(b['mask_state'].to_pylist())[:,28:30]==1)
            and np.all((opening>=0)&(opening<=1)), 'Missing or invalid opening')
    tcp=head_tcp(st[:,:14],head,pose)
    path=Path(f'task_{t}/episode_{i:06d}.parquet')
    (out/path).parent.mkdir(exist_ok=True)
    extra = {}
    schema = {}
    if layout == '55d':
        cols, extra = unified55.pack(b, meta, tcp, opening)
        schema = {'layout': unified55.INFO['layout'], 'action_pose': unified55.INFO['action_pose'],
                  'opening': unified55.INFO['opening'], 'command_source': extra['gripper_action_source']}
    else:
        cols={'frame_index':b['frame_index'],'timestamp':b['timestamp']}
        for link,x in tcp.items():
            cols[link]=pa.FixedSizeListArray.from_arrays(pa.array(x.astype(np.float32).ravel()),7)
        for j,hand in enumerate(('left','right')):
            cols[hand+'_opening']=pa.array(opening[:,j],type=pa.float32())
    table=pa.table(cols).replace_schema_metadata({'frame':'head_optical','axes':'right down forward',
        'transform':'T_head_optical_from_tcp','opening':'state_unified[28:30], 0 closed to 1 open',
        'pose':'x_m y_m z_m qx qy qz qw','task_id':str(t),'episode_index':str(i),
        'agibot_episode_id':str(rec['agibot_episode_id']),'status':'review_only','tcp':json.dumps(TCP),**schema})
    pq.write_table(table,out/path,compression='zstd')
    return dict(task_id=t,episode_index=i,agibot_episode_id=rec['agibot_episode_id'],frames=n,
                eef_path=str(path),source_task=f'task_{t}',source_index=idx,head_profile=rec,
                body=proof,calibration_status='pending_visual_review',train_ready=False,**extra)


def run(replay,out,layout='55d'):
    require(not out.exists(), 'Use a new output directory')
    require(replay.resolve() not in out.resolve().parents,'Output must be separate')
    entries=json.loads((replay/'sample.json').read_text())['entries']
    requested={(int(e['task']),e['index']):int(e['ep']) for e in entries}
    require(len(requested)==len(entries),'Duplicate episode')
    profiles={}
    for batch in pq.ParquetFile(ROOT/'metadata/head.parquet').iter_batches(2048):
        for key,ix in zip(zip(batch.column(0).to_pylist(),batch.column(1).to_pylist()),range(batch.num_rows)):
            if key in requested:
                rec=batch.slice(ix,1).to_pylist()[0]
                require(requested[key]==rec['agibot_episode_id'] and key not in profiles,'Ambiguous id')
                profiles[key]=rec
    require(requested.keys()==profiles.keys(),'Missing exact calibration')
    out.mkdir(parents=True)
    items=[episode(profiles[k],replay/'data'/str(k[0]),out,layout) for k in requested]
    (out/'episodes.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in items))
    info=dict(version=TCP['convention'],tcp=TCP,transform='T_head_optical_from_tcp',
              opening='left_opening, right_opening from state_unified[28:30], 0 closed to 1 open',source_root=SOURCE,source_host='ascend-29',videos_copied=False,
              frame='head_optical',axes=['right','down','forward'],pose=['x_m','y_m','z_m','qx','qy','qz','qw'],
              urdf_sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(),frames=sum(x['frames'] for x in items),
              episodes=len(items),train_ready=False)
    if layout == '55d':
        info.update(unified55.INFO)
        info['valid_eef_pairs'] = sum(x['valid_eef_pairs'] for x in items)
        info['valid_eef_actions'] = sum(x['valid_eef_actions'] for x in items)
        info['window_eef_pairs'] = sum(x['window_eef_pairs'] for x in items)
    (out/'info.json').write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--format', choices=['55d','tcp'], default='55d',
                   help='55d exports sparse State and Action, tcp exports the legacy pose-only preview')
    args=p.parse_args()
    run(args.replay,args.out,args.format)
