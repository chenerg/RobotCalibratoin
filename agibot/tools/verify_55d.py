"""Cross-check 55D outputs against the input cache and the independent TCP preview."""
from pathlib import Path
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from unified55 import INFO, pack


def check_edges():
    # One vetoed transition, an invalid command and a last frame with a valid command.
    b = pa.table(dict(frame_index=[0,1,2,3], timestamp=[0.,1.,2.,3.],
                      episode_index=[0]*4, task_index=[1]*4))
    a = np.full((4,55), .25, dtype=np.float32)
    m = np.ones_like(a)
    joints = np.arange(4*55, dtype=np.float32).reshape(4,55)
    b = b.append_column('state_unified', pa.array(joints.tolist())).append_column('mask_state', pa.array(m.tolist()))
    m[2,29] = 0
    b = b.append_column('action_unified', pa.array(a.tolist())).append_column('mask_action', pa.array(m.tolist()))
    tcp = {k: np.arange(28).reshape(4,7)+offset for k,offset in [('left_tcp',1),('right_tcp',31)]}
    out,counts = pack(b, {'idx':{'window':[1,3]}}, tcp, np.ones((4,2)), [True,False,True])
    assert counts['valid_eef_pairs']==2 and counts['window_eef_pairs']==0
    cmd = np.array(out['action_unified'].to_pylist())
    mask = np.array(out['mask_action'].to_pylist())
    assert np.all(mask[:,:28] == np.array([1,0,1,1])[:,None])
    assert counts['valid_eef_actions']==3
    state = np.array(out['state_unified'].to_pylist())
    assert np.array_equal(state[:,:14], joints[:,:14])
    assert not cmd[1,:28].any()
    assert np.array_equal(cmd[[0,2,3],:28], state[[1,3,3],:28])
    assert cmd[2,29] == mask[2,29] == 0
    assert np.all(cmd[:,28] == .25) and np.all(mask[:,28] == 1)
    single,counts = pack(b.slice(0,1), {'idx':{'window':[0,1]}},
                         {k:v[:1] for k,v in tcp.items()}, np.ones((1,2)))
    assert counts['valid_eef_pairs']==counts['window_eef_pairs']==0
    assert np.array_equal(single['action_unified'][0].as_py()[:28],state[0,:28])
    assert all(x==1 for x in single['mask_action'][0].as_py()[:28])
    assert counts['valid_eef_actions']==1


def check(replay, poses, out):
    check_edges()
    info = json.loads((out/'info.json').read_text())
    assert info['layout']==INFO['layout'] and not info['videos_copied']
    rows = [json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
    frames = actions = pairs = window_pairs = 0
    for row in rows:
        d = replay/'data'/str(row['task_id'])
        src = pq.read_table(d/'state.parquet')
        ref = pq.read_table(poses/row['eef_path'])
        dst = pq.read_table(out/row['eef_path'])
        assert len(dst)==len(src)==len(ref)==row['frames']
        for k in ('frame_index','timestamp','episode_index','task_index'):
            assert dst[k].equals(src[k])
        assert 'source_pose_suspect' not in dst.column_names and 'source_pose_warnings' not in row
        assert not any(k.startswith('source.') for k in dst.column_names)
        vals = []
        for k in ('state_unified','action_unified','mask_state','mask_action'):
            assert dst[k].type == pa.list_(pa.float32(),55)
            x = np.array(dst[k].to_pylist())
            assert np.isfinite(x).all() and not x[:,30:].any()
            vals.append(x)
        s,a,ms,ma = vals
        assert np.all(ms[:,:30]==1)
        assert np.array_equal(s[:,:14],np.array(src['state_unified'].to_pylist())[:,:14])
        assert np.array_equal(s[:,14:21],ref['left_tcp'].to_pylist())
        assert np.array_equal(s[:,21:28],ref['right_tcp'].to_pylist())
        assert np.array_equal(s[:,28:30],np.array(src['state_unified'].to_pylist())[:,28:30])
        lo,hi = row['source_index']['window']
        assert np.all(ma[:,:28]==1)
        assert row['valid_eef_actions']==len(src)
        assert np.array_equal(a[:-1,:28], s[1:,:28])
        assert np.array_equal(a[-1,:28], s[-1,:28])
        assert row['valid_eef_pairs']==len(src)-1
        assert row['window_eef_pairs']==hi-lo-1
        window_pairs += hi-lo-1
        cmd = np.array(src['source.action_unified'].to_pylist())[:,28:30]
        assert np.all(ma[:,28:30]==1)
        np.testing.assert_allclose(a[:,28:30], 1-cmd, rtol=0, atol=6e-8)
        actions += int(np.all(ma[:,:28]==1,axis=1).sum())
        pairs += len(src)-1
        frames += len(dst)
    assert (len(rows),frames,pairs)==(info['episodes'],info['frames'],info['valid_eef_pairs'])
    assert window_pairs==info['window_eef_pairs']
    assert actions==info['valid_eef_actions']
    print(json.dumps(dict(episodes=len(rows),frames=frames,valid_eef_pairs=pairs,
                          window_eef_pairs=window_pairs,
                          valid_eef_actions=actions,masked_eef_actions=frames-actions,padding_dims=25,passed=True)))


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
