"""Pack arm joints, re-calibrated TCP poses and gripper openness in standard_v3 slots."""
import numpy as np
import pyarrow as pa

MOTION = slice(0, 28)
GRIP = slice(28, 30)
FIELDS = ('state_unified', 'action_unified', 'mask_state', 'mask_action')
INFO = {
    'layout': 'agibot-joint-tcp-gripper-55d-v2',
    'features': {k: {'shape': [55], 'dtype': 'float32'} for k in FIELDS},
    'slots': {'left_arm_joint': [0, 7], 'right_arm_joint': [7, 14],
              'left_tcp': [14, 21], 'right_tcp': [21, 28], 'opening': [28, 30]},
    'indexing': 'zero-based, end exclusive',
    'padding': 'values and masks zero outside [0:30]',
    'arm_joints': 'radians, current measured state and next measured action, same hold and breaks as TCP',
    'state_pose': 'fixed closed tips in Camera[t]',
    'action_pose': 'next State TCP in Camera[t+1] for continuous episode pairs, independent of training window. Last row repeats current State TCP with EEF mask 1. Internal breaks use zeros with EEF mask 0.',
    'opening': 'left, right. State: current feedback. Action: current command. 0 closed, 1 open',
}


def values(table, name, slots):
    col = table[name].combine_chunks()
    if col.type == pa.list_(pa.float32(), 55) and not col.null_count:
        return col.flatten().to_numpy().reshape(len(table), 55)[:, slots]
    return np.asarray(col.to_pylist(), dtype=np.float32)[:, slots]


def gripper_command(table, meta):
    """Cache may omit standardized actions. Only invert verified native commands."""
    if 'action_unified' in table.column_names:
        key, mask = 'action_unified', 'mask_action'
        source = 'action_unified[t,28:30]'
    else:
        rule = meta['info']['custom']['action']['grippers']
        if rule != '1 - current native command':
            raise ValueError(f'Unknown gripper mapping: {rule}')
        key, mask = 'source.action_unified', 'source.mask_action'
        source = '1 - source.action_unified[t,28:30]'
    command = values(table, key, GRIP)
    valid = values(table, mask, GRIP) == 1
    valid &= np.isfinite(command) & (command >= 0) & (command <= 1)
    if key.startswith('source.'):
        command = 1 - command
    return np.where(valid, command, 0), valid, source


def pack(table, meta, tcp, opening, pair_ok=None):
    """One aligned episode at a time. pair_ok[t] can veto a transition at a source break."""
    n = len(table)
    lo, hi = meta['idx']['window']
    if not 0 <= lo < hi <= n:
        raise ValueError('Invalid training window')
    state, action, ms, ma = (np.zeros((n, 55), dtype=np.float32) for _ in FIELDS)
    state[:, :14] = values(table, 'state_unified', slice(0, 14))
    if not np.all(values(table, 'mask_state', slice(0, 14)) == 1):
        raise ValueError('Missing arm joint state')
    state[:, 14:21] = tcp['left_tcp']
    state[:, 21:28] = tcp['right_tcp']
    state[:, GRIP] = opening
    if not np.isfinite(state).all() or np.any((opening < 0) | (opening > 1)):
        raise ValueError('Invalid joint, TCP or opening')
    ms[:, :30] = 1

    frames = table['frame_index'].to_numpy()
    ids = table['episode_index'].to_numpy()
    ts = table['timestamp'].to_numpy()
    pairs = (np.diff(frames) == 1) & (ids[1:] == ids[:-1]) & (np.diff(ts) > 0)
    if pair_ok is not None:
        if np.shape(pair_ok) != pairs.shape:
            raise ValueError('Invalid transition mask')
        pairs &= np.asarray(pair_ok, dtype=bool)
    t = np.flatnonzero(pairs)
    action[t, MOTION] = state[t+1, MOTION]
    ma[t, MOTION] = 1
    # The terminal hold is a valid target, counted separately from measured pairs.
    action[-1, MOTION] = state[-1, MOTION]
    ma[-1, MOTION] = 1
    action[:, GRIP], ma[:, GRIP], source = gripper_command(table, meta)
    cols = {k: table[k] for k in ('frame_index', 'timestamp', 'episode_index', 'task_index')}
    for name, data in zip(FIELDS, (state, action, ms, ma)):
        cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(data.ravel()), 55)
    return cols, dict(gripper_action_source=source, valid_eef_pairs=len(t),
                      valid_eef_actions=len(t)+1,
                      window_eef_pairs=int(pairs[lo:hi-1].sum()))
