"""Audit RoboTwin 50 Hz inputs or export full-frame 30 Hz LeRobot v3 datasets.
With --out swap red and blue on all three cameras and export joint-only 55D with 14 active channels.
Use --sidecar for the previous numbers-only output on the source clock.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from shutil import get_terminal_size
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

NAMES = [side + '_' + name for side in ('left', 'right') for name in
         ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'gripper')]
KEYS = ['index', 'episode_index', 'frame_index', 'timestamp', 'task_index']
# RoboTwin assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf
# xyz (metres), fixed rpy (radians), joint axis. fl and fr share this chain.
BASE = [([.2305, .297, .782], .02), ([.2315, -.3063, .781], .01)]
CHAIN = [
    ([0, 0, .058], [0, 0, 0], [0, 0, 1]),
    ([.025013, .00060169, .042], [0, 0, 0], [0, 1, 0]),
    ([-.26396, .0044548, 0], [-3.1416, 0, -.015928], [0, 1, 0]),
    ([.246, -.00025, -.06], [0, 0, 0], [0, 1, 0]),
    ([.06775, .0015, -.0855], [0, 0, -.015928], [0, 0, 1]),
    ([.03095, 0, .0855], [-3.1416, 0, 0], [1, 0, 0]),
]
HEAD_FROM_WORLD = np.array([[1, 0, 0, .032], [0, -.8, -.6, .45], [0, .6, -.8, 1.35]])
# Both fingertips at x = .08457 + .071. Wrist camera on link6 +Z side.
TIP = np.array([.15557, -.0000015, 0])
LINK_FROM_TOOL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def fk(q, arm, pose):
    from scipy.spatial.transform import Rotation as R
    base, yaw = BASE[arm]
    p = np.asarray(base)
    r = R.from_euler('z', yaw)
    for k, (xyz, rpy, axis) in enumerate(CHAIN):
        p = p + r.apply(xyz)
        r = r * R.from_euler('xyz', rpy) * R.from_rotvec(q[:, k, None] * axis)
    if pose == 'head-tip':
        world = R.from_euler('z', np.pi / 2)
        optical = R.from_matrix(HEAD_FROM_WORLD[:, :3])
        p = optical.apply(world.apply(p + r.apply(TIP)) + [0, -.65, 0]) + HEAD_FROM_WORLD[:, 3]
        r = optical * world * r * R.from_matrix(LINK_FROM_TOOL)
    elif pose != 'base-link6':
        raise ValueError(pose)
    return np.column_stack((p, r.as_quat()))


def pack(x, pose, starts, ref=None):
    y = np.zeros((len(x), 55), dtype=np.float32)
    mask = np.zeros_like(y)
    cols = np.r_[0:6, 28, 7:13, 29]
    y[:, cols], mask[:, cols] = x, 1
    if pose != 'none':
        for arm in (0, 1):
            j, k = 7 * arm, 14 + 7 * arm
            y[:, k:k+7] = fk(x[:, j:j+6], arm, pose)
            mask[:, k:k+7] = 1
            quat = y[:, k+3:k+7]
            if ref is None:
                for section in np.split(quat, starts[1:]):
                    if section[0, 3] < 0:
                        section *= -1
                    flips = (section[1:] * section[:-1]).sum(axis=1) < 0
                    section[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
            else:
                # Align each target with the current state, including terminal commands.
                quat[(quat * ref[:, k+3:k+7]).sum(axis=1) < 0] *= -1
    return y, mask


def read(root, folder, columns):
    files = sorted((root / folder).glob('chunk-*/file-*.parquet'))
    if not files:
        raise FileNotFoundError(root / folder)
    return pa.concat_tables([pq.ParquetFile(f).read(columns=columns) for f in files])


def load_task(root):
    info = json.loads((root / 'meta/info.json').read_text())
    if info['robot_type'] != 'aloha' or info['fps'] != 50:
        raise ValueError('Expected aloha at 50 Hz')
    vectors = ['observation.state', 'action']
    for key in vectors:
        feature = info['features'][key]
        names = feature['names']
        if isinstance(names, dict):
            names = names.get('motors')
        if feature['shape'] != [14] or names not in (NAMES, [NAMES]):
            raise ValueError(f'Check motor order for {key}')
    data = read(root, 'data', KEYS + vectors)
    meta = read(root, 'meta/episodes', ['episode_index', 'length'])
    if len(data) != info['total_frames'] or not len(data) or len(meta) != info['total_episodes']:
        raise ValueError('Invalid counts')
    if any(col.null_count for col in list(data.columns) + list(meta.columns)):
        raise ValueError('Null data')
    e, f, ts = (data[k].to_numpy() for k in KEYS[1:4])
    same = e[1:] == e[:-1]
    starts = np.flatnonzero(np.r_[True, ~same])
    ends = np.r_[starts[1:], len(e)] - 1
    expected = sorted(zip(meta['episode_index'].to_pylist(), meta['length'].to_pylist()))
    if (len(starts) != len(np.unique(e)) or sorted(zip(e[starts], ends-starts+1)) != expected
            or np.any(f[starts] != 0) or np.any(np.diff(f)[same] != 1)):
        raise ValueError('Episode boundaries or frame order disagree with meta/episodes')
    if not np.isfinite(ts).all() or not np.allclose(np.diff(ts)[same], .02, atol=1e-5):
        raise ValueError('Timestamp discontinuity within episode')
    s, a = [np.stack(data[k].to_numpy()).astype(np.float32) for k in vectors]
    for x in (s, a):
        if x.shape != (len(e), 14) or not np.isfinite(x).all():
            raise ValueError('Expected finite vectors of length 14')
        if np.any((x[:, [6, 13]] < 0) | (x[:, [6, 13]] > 1)):
            raise ValueError('Grip outside [0,1]')
    d = abs(a[:-1][same] - s[1:][same])
    report = dict(dataset=root.name, frames=len(e), episodes=len(starts), fps=info['fps'],
                  within_episode_pairs=len(d), next_mismatch_1e6=int((d.max(axis=1) > 1e-6).sum()),
                  max_abs_next_delta=float(d.max(initial=0)),
                  terminal_action_equals_state=int((abs(a[ends]-s[ends]).max(axis=1) <= 1e-6).sum()),
                  grip_ranges={k: [x[:, [6, 13]].min(0).tolist(), x[:, [6, 13]].max(0).tolist()]
                               for k, x in zip(vectors, (s, a))})
    return info, data, s, a, starts, report


def process(root, out, pose='none'):
    info, data, s, a, starts, report = load_task(root)
    if out is not None:
        state, sm = pack(s, pose, starts)
        action, am = pack(a, pose, starts, state)
        table = data.select(KEYS).replace_schema_metadata(None)
        for key, y in zip(('state_unified', 'action_unified', 'mask_state', 'mask_action'),
                          (state, action, sm, am)):
            table = table.append_column(key, pa.FixedSizeListArray.from_arrays(pa.array(y.ravel()), 55))
        report.update(pose=pose, source=str(root.resolve()), target='original action, including terminal',
                      fk_proxy=pose != 'none', measured_eef=False, active_slots=np.flatnonzero(sm[0]).tolist())
        table = table.replace_schema_metadata({'robotwin55': json.dumps(report)})
        pq.write_table(table, out / (root.name + '.parquet'), compression='zstd')
    return report


FPS = 30
SOURCE_FPS = 50
BLOCK = 32
SLOTS = np.r_[0:6, 28, 7:13, 29]
VIEWS = ('observation.images.cam_high', 'observation.images.cam_left_wrist',
         'observation.images.cam_right_wrist')
EXPORT_VERSION = 3
WORKER_THREADS = 0  # Keep the codec defaults for a serial run.
DATA_PATH = 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
VIDEO_PATH = 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save_json(path, record):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def checked_frames(path, fps, count, shape):
    """Decode in presentation order, checking timestamps on the actual frames."""
    import av
    with av.open(str(path)) as container:
        require(len(container.streams) == len(container.streams.video) == 1, f'{path}: expected one video only')
        video = container.streams.video[0]
        require((video.height, video.width) == shape, f'{path}: shape mismatch')
        require(video.average_rate == fps and video.frames in (0, count),
                f'{path}: expected {count} frames at {fps}, got {video.frames} at {video.average_rate}')
        require(video.duration is not None and abs(video.duration * video.time_base * fps - count) < .01,
                f'{path}: video duration does not match episode spans')
        if fps == FPS:
            require(video.codec_context.name == 'h264' and video.format.name == 'yuv420p',
                    f'{path}: unexpected output video format')
        video.thread_type = 'AUTO'
        if WORKER_THREADS:
            video.codec_context.thread_count = WORKER_THREADS
        n = 0
        for frame in container.decode(video):
            require(frame.pts is not None and abs(frame.pts * frame.time_base * fps - n) < .001,
                    f'{path}: irregular PTS at frame {n}')
            require(n < count and (frame.height, frame.width) == shape, f'{path}: unexpected frame {n}')
            yield frame.to_ndarray(format='rgb24')
            n += 1
        require(n == count, f'{path}: decoded {n} of {count} frames')


def encode_rgb(src, dest, count, shape):
    """Correct the source's BGR channel order exactly once, before YUV conversion."""
    import av
    dest.parent.mkdir(parents=True, exist_ok=True)
    samples = {}
    with av.open(str(dest), 'w', options={'video_track_timescale': '30000'}) as output:
        stream = output.add_stream('libx264', rate=FPS, options={'crf': '16', 'preset': 'veryfast'})
        if WORKER_THREADS:
            stream.codec_context.thread_count = WORKER_THREADS
        stream.height, stream.width = shape
        stream.pix_fmt = 'yuv420p'
        stream.gop_size = FPS
        for i, image in enumerate(checked_frames(src, SOURCE_FPS, count, shape)):
            rgb = np.ascontiguousarray(image[:, :, ::-1])
            if i in (0, count//2, count-1):
                samples[i] = rgb
            frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
            frame.pts, frame.time_base = i, Fraction(1, FPS)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return samples


def rgb_stats(hist, frames):
    """Per-channel population moments in [0,1], with LeRobot's (3,1,1) layout."""
    weights = hist / hist.sum(axis=1, keepdims=True)
    levels = np.arange(256) / 255.
    mean = weights @ levels
    var = (weights * (levels - mean[:, None])**2).sum(axis=1)
    values = dict(min=hist.astype(bool).argmax(axis=1)/255.,
                  max=(255-hist[:, ::-1].astype(bool).argmax(axis=1))/255.,
                  mean=mean, std=np.sqrt(var))
    return dict(count=[frames], **{k: v[:, None, None].tolist() for k,v in values.items()})


def convert_videos(root, dest, plan, rows, stats):
    totals = {key: np.zeros((3,256), dtype=np.int64) for key in VIEWS}
    errors = []
    for number, (rel, key, spans, shape) in enumerate(plan, 1):
        if WORKER_THREADS:  # Redirected to this process's log by init_worker.
            print(f'{root.name} [{number}/{len(plan)}] {rel}', file=sys.stderr, flush=True)
        count = spans[-1][1]
        samples = encode_rgb(root/rel, dest/rel, count, shape)
        # Compute statistics on decoded output, including the effects of chroma subsampling.
        hist = np.zeros_like(totals[key])
        section = 0
        for i, rgb in enumerate(checked_frames(dest/rel, FPS, count, shape)):
            if i in samples:
                ref = samples[i].astype(np.int16)
                corrected = np.abs(rgb - ref).mean()
                unchanged = np.abs(rgb - ref[:, :, ::-1]).mean()
                require(corrected <= unchanged + 1, f'{rel}: red/blue check failed at frame {i}')
                errors.append(float(corrected))
            for channel in range(3):
                hist[channel] += np.bincount(rgb[:, :, channel].ravel(), minlength=256)
            lo, hi, ep = spans[section]
            if i + 1 == hi:
                for metric, value in rgb_stats(hist, hi-lo).items():
                    rows[ep][f'stats/{key}/{metric}'] = value
                totals[key] += hist
                hist.fill(0)
                section += 1
        require(section == len(spans), f'{rel}: incomplete episode spans')
    frames = sum(row['length'] for row in rows)
    for key in VIEWS:
        stats[key] = rgb_stats(totals[key], frames)
    return dict(samples=len(errors), mean_mae=float(np.mean(errors)), max_mae=max(errors))


def video_plan(root, info, episodes):
    files = defaultdict(list)
    features = {}
    for key in VIEWS:
        feature = info['features'][key]
        header = feature['info']
        require(feature['dtype'] == 'video' and header['video.fps'] == SOURCE_FPS
                and not header.get('has_audio'), f'Unexpected source stream: {key}')
        shape = [header['video.height'], header['video.width'], header['video.channels']]
        features[key] = dict(dtype='video', shape=shape, names=['height', 'width', 'rgb'],
                             info={**header, 'video.fps': float(FPS), 'video.codec': 'h264',
                                   'video.pix_fmt': 'yuv420p'})
        prefix = f'videos/{key}/'
        for ep in episodes:
            chunk, file = (int(ep[prefix + k]) for k in ('chunk_index', 'file_index'))
            rel = VIDEO_PATH.format(video_key=key, chunk_index=chunk, file_index=file)
            lo, hi = [ep[prefix + k + '_timestamp'] * SOURCE_FPS for k in ('from', 'to')]
            require(abs(lo - round(lo)) < .1 and abs(hi - round(hi)) < .1
                    and round(hi) - round(lo) == ep['length'], f'{rel}: off-grid span EP {ep["episode_index"]}')
            lo, hi = round(lo), round(hi)
            files[rel].append((lo, hi, ep['episode_index']))
            ep[prefix + 'from_timestamp'], ep[prefix + 'to_timestamp'] = lo / FPS, hi / FPS
    inventory = {p.relative_to(root).as_posix() for key in VIEWS
                 for p in (root/'videos'/key).glob('*/*.mp4')}
    require(set(files) == inventory, f'{root}: referenced RGB videos do not match MP4 inventory')
    plan = []
    for rel, spans in sorted(files.items()):
        last = 0
        spans.sort()
        for lo, hi, _ in spans:
            require(lo == last and hi > lo, f'{rel}: gap/overlap near frame {lo}')
            last = hi
        key = rel.split('/')[1]
        plan.append((rel, key, spans, tuple(features[key]['shape'][:2])))
    return features, plan


def basic_stats(values):
    x = values.reshape(len(values), -1)
    return dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0, dtype=np.float64).tolist(),
                std=x.std(0, dtype=np.float64).tolist(), count=[len(x)])


def fit_blocks(s, a, spans, path):
    # Exactly N-32 start frames per episode, with a state after the final target.
    starts = np.concatenate([np.arange(lo, max(lo, hi-BLOCK), dtype=np.int64) for lo, hi in spans])
    if not len(starts):
        return None
    mask = np.zeros(55, dtype=bool)
    mask[SLOTS] = True
    prov = dict(kind='fitted', population='all_valid_single_block_starts', start_stride=1, split='train',
                template_id='unified55-xyzw-absolute-gripper-hand-v4',
                geometry=dict(temporal_compression_factor=4, actions_per_block=BLOCK, video_stride=4),
                blocks=len(starts), available_blocks=len(starts), partial=False, max_action_steps=BLOCK,
                overlap_action_steps=BLOCK-1, method='exact', quantiles=[.01, .99], interpolation='linear',
                std_ddof=0, bounds='q01_q99', sources=[dict(source=str(path), split='train',
                    blocks=len(starts), available_blocks=len(starts), state_mask=mask.tolist(),
                    action_mask=mask.tolist(), read_options=dict(state_key='state_unified',
                        action_key='action_unified', state_mask_key='mask_state', action_mask_key='mask_action',
                        action_from_state=False, action_time_offset_steps=0))])
    result = dict(provenance=prov)
    # Process one channel at a time to avoid materializing N x 32 x 55.
    for field, n in [('state', len(starts)), ('action', len(starts)*BLOCK)]:
        counts = (mask * n).tolist()
        item = dict(count=[n], valid_counts=counts, valid=mask.tolist())
        for key in ('min', 'max', 'mean', 'std', 'q01', 'q99', 'low', 'high'):
            item[key] = [0.] * 55
        for j, slot in enumerate(SLOTS):
            x = s[starts, j]
            if field == 'action':
                window = np.lib.stride_tricks.sliding_window_view(a[:, j], BLOCK)[starts]
                if slot not in (28, 29):
                    window -= x[:, None]
                x = window.ravel()
            low, high = np.quantile(x.astype(np.float64), [.01, .99])
            for key, value in zip(('min','max','mean','std','q01','q99','low','high'),
                                  (x.min(), x.max(), x.mean(dtype=np.float64), x.std(dtype=np.float64),
                                   low, high, np.float32(low), np.float32(high))):
                item[key][slot] = float(value)
        result[field] = item
        prov[field] = dict(rows=n, valid_counts=counts, sampled_counts=counts, approximate=False)
    return result


def as_table(arrays):
    return pa.table({key: pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1])
                     if x.ndim == 2 else pa.array(x) for key, x in arrays.items()})


def data_columns(data, s, a, starts):
    state, sm = pack(s, 'none', starts)
    action, am = pack(a, 'none', starts)
    idx, e, f, task = (data[k].to_numpy().astype(np.int64) for k in ('index','episode_index','frame_index','task_index'))
    require(np.array_equal(idx, np.arange(len(e))) and np.array_equal(e[starts], np.arange(len(starts))),
            'Expected ordered, contiguous source indexes')
    return dict(frame_index=f, episode_index=e, timestamp=(f / FPS).astype(np.float32),
                task_index=task, subtask_index=task, index=idx, state_unified=state,
                action_unified=action, mask_state=sm, mask_action=am, reliability=sm,
                **{'observation.state': s}, action=a, source_episode_index=e, source_index=idx,
                source_task_index=task, source_timestamp=data['timestamp'].to_numpy().astype(np.float64),
                source_variant_index=np.full(len(e), -1, dtype=np.int64))


def task_labels(root, meta):
    import pandas as pd
    table = pd.read_parquet(root/'meta/tasks.parquet')
    require('task_index' in table, 'Missing task_index in tasks.parquet')
    if 'task' in table:
        table = table.set_index('task')
    require(table.index.is_unique and table['task_index'].is_unique
            and all(isinstance(t, str) for t in table.index), 'Missing or ambiguous task names')
    labels = {int(i): t for t, i in table['task_index'].items()}
    for name in ('task', 'subtask'):
        out = pd.DataFrame({name + '_index': np.array(list(labels), dtype=np.int64)},
                           index=pd.Index(list(labels.values()), name=name))
        out.to_parquet(meta/(name+'s.parquet'), engine='pyarrow')
    return labels


def export_tables(root, dest, final, info, data, s, a, starts):
    meta = dest/'meta'
    meta.mkdir(parents=True)
    labels = task_labels(root, meta)
    arrays = data_columns(data, s, a, starts)
    features = {}
    for key, x in arrays.items():
        feature = dict(dtype=str(x.dtype), shape=[x.shape[1] if x.ndim == 2 else 1], names=None)
        if key in KEYS + ['observation.state', 'action']:
            feature['fps'] = FPS
        if key in ('observation.state', 'action'):
            feature['names'] = dict(motors=NAMES)
        features[key] = feature
    stats = {k: basic_stats(x) for k, x in arrays.items()}
    ep_path = next((root/'meta/episodes').glob('chunk-*/file-*.parquet'))
    prefixes = tuple(f'videos/{key}/' for key in VIEWS)
    ep_cols = [k for k in pq.ParquetFile(ep_path).schema_arrow.names
               if k in ('episode_index', 'dataset_from_index', 'dataset_to_index', 'length', 'tasks')
               or k.startswith(prefixes)]
    episodes = sorted(read(root, 'meta/episodes', ep_cols).to_pylist(), key=lambda ep: ep['episode_index'])
    video_features, plan = video_plan(root, info, episodes)
    features.update(video_features)
    train_lo, train_hi = map(int, info['splits']['train'].split(':'))
    require(0 <= train_lo < train_hi <= len(episodes), 'Unexpected train split')
    spans = []
    training = []
    table = as_table(arrays)
    # Pack entire episodes together even when an input episode crosses data files.
    file_start, file_number = 0, 0
    max_rows = max(1, int(info.get('data_files_size_in_mb', 100)*1e6 / (table.nbytes/len(table))))
    rows = []
    with (meta/'episodes.jsonl').open('w', encoding='utf-8') as log:
        for i, (ep, lo, hi) in enumerate(zip(episodes, starts.tolist(), starts[1:].tolist()+[len(data)])):
            length = hi-lo
            require(ep['episode_index'] == i and ep['length'] == length
                    and ep['dataset_from_index'] == lo and ep['dataset_to_index'] == hi,
                    f'Invalid source offsets for EP {i}')
            ids = arrays['task_index'][lo:hi]
            require((ids == ids[0]).all(), f'Multiple instructions within EP {i}')
            label = labels[int(ids[0])]
            tasks = ep.get('tasks') or [label]
            require(label in tasks, f'EP {i} task label mismatch')
            if train_lo <= i < train_hi and length > BLOCK:
                spans.append((lo, hi))
                training.append(i)
            chunk, file = divmod(file_number, info.get('chunks_size', 1000))
            row = {'episode_index': i, 'data/chunk_index': chunk, 'data/file_index': file,
                   'dataset_from_index': lo, 'dataset_to_index': hi, 'tasks': tasks, 'length': length,
                   'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0,
                   'data/file_from_offset': lo-file_start, 'data/file_to_offset': hi-file_start}
            for key in VIEWS:
                prefix = f'videos/{key}/'
                for k in ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp'):
                    row[prefix+k] = ep[prefix+k]
            for name, x in arrays.items():
                for metric, value in basic_stats(x[lo:hi]).items():
                    row[f'stats/{name}/{metric}'] = value
            rows.append(row)
            # The training reader consumes source_fps as the playback clock.
            record = dict(episode_index=i, tasks=tasks, length=length, source_fps=float(FPS),
                          source_duration_s=length/FPS, original_fps=SOURCE_FPS, source_dataset=str(root),
                          source_episode_index=i, source_task_index=int(ids[0]), source_variant='unknown',
                          annotation_granularity='episode_task_instruction_fallback',
                          action_config=[dict(action_text=label, skill=None, start_frame=0, end_frame=length)])
            log.write(json.dumps(record, ensure_ascii=False) + '\n')
            if hi == len(data) or hi-file_start + episodes[i+1]['length'] > max_rows:
                path = dest/DATA_PATH.format(chunk_index=chunk, file_index=file)
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table.slice(file_start, hi-file_start), path, compression='zstd',
                               row_group_size=hi-file_start)
                file_number += 1
                file_start = hi
    color_check = convert_videos(root, dest, plan, rows, stats)
    index = meta/'episodes/chunk-000/file-000.parquet'
    index.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), index, compression='zstd')
    save_json(meta/'stats.json', stats)
    if spans:
        save_json(meta/'causal_action_stats.json', fit_blocks(s, a, spans, final))
    custom = dict(converter='robotwin55.py', source=dict(path=str(root), fps=SOURCE_FPS),
                  time_axis='full frames, 30 Hz playback, original 50 Hz timestamps in source_timestamp',
                  mapping_55d=dict(available_dimensions=sorted(SLOTS.tolist()), pose='none',
                                   action='original action including terminal', reliability='availability mask'),
                  source_variant_index='-1 = unknown', subtask_annotation='whole-episode task instruction',
                  color_correction='swap_red_blue', video_encoding='libx264 yuv420p CRF 16')
    result = dict(codebase_version='v3.0', robot_type=info['robot_type'], total_episodes=len(rows),
                  total_frames=len(data), total_tasks=len(labels), chunks_size=info.get('chunks_size',1000),
                  fps=FPS, splits=info['splits'], data_path=DATA_PATH, video_path=VIDEO_PATH,
                  data_files_size_in_mb=info.get('data_files_size_in_mb',100),
                  video_files_size_in_mb=info.get('video_files_size_in_mb',200),
                  total_videos=len(plan), total_chunks=chunk+1, total_subtasks=len(labels),
                  features=features, custom=custom)
    save_json(meta/'info.json', result)
    return len(plan), training, color_check


def check_tables(dest, data, s, a):
    """Read back all numeric rows and test episode-local offsets, not just row totals."""
    meta = read(dest, 'meta/episodes', None).to_pylist()
    expected = np.zeros(55, dtype=np.float32)
    expected[SLOTS] = 1
    key = None
    cursor = 0
    for ep in meta:
        path = dest/DATA_PATH.format(chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])
        if key != path:
            key = path
            part = pq.ParquetFile(path).read()
            require(not any('eef' in col for col in part.column_names), 'Unexpected EEF columns')
        lo, hi = ep['dataset_from_index'], ep['dataset_to_index']
        row = ep['data/file_from_offset']
        x = part.slice(row, ep['length'])
        require(cursor == lo and hi-lo == len(x) and ep['data/file_to_offset'] == row+len(x),
                f'Row offset mismatch in {path}')
        for name in KEYS:
            values = x[name].to_numpy()
            original = data[name].slice(lo, hi-lo).to_numpy()
            if name == 'timestamp':
                require(np.array_equal(values, (np.arange(len(x))/FPS).astype(np.float32))
                        and np.array_equal(x['source_timestamp'].to_numpy(), original), f'Bad timestamps in {path}')
            else:
                require(np.array_equal(values, original), f'Bad {name} in {path}')
        for name, orig, ref in [('state_unified','observation.state',s), ('action_unified','action',a)]:
            val = x[name].combine_chunks().flatten().to_numpy().reshape(len(x),55)
            raw = x[orig].combine_chunks().flatten().to_numpy().reshape(len(x),14)
            require(np.array_equal(raw,ref[lo:hi]) and np.array_equal(val[:,SLOTS],raw)
                    and not val[:,expected==0].any(), f'Bad {name} in {path}')
        for name in ('mask_state','mask_action','reliability'):
            mask = x[name].combine_chunks().flatten().to_numpy().reshape(len(x),55)
            require((mask == expected).all(), f'Bad {name} in {path}')
        cursor = hi
    require(cursor == len(data), 'Unaccounted rows')


def file_stamp(root):
    records = []
    for folder in ('data', 'meta', *(f'videos/{key}' for key in VIEWS)):
        for p in sorted((root/folder).rglob('*')):
            if p.is_file():
                st = p.stat()
                records.append((p.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def export_task(root, output):
    task = root.name.removesuffix('_depth_flow_v3')
    final = output/('RoboTwin__'+task)
    source_stamp = file_stamp(root)
    if final.exists():
        report = json.loads((final/'conversion.json').read_text())
        require(report['source'] == str(root) and report['input_stamp'] == source_stamp
                and report['output_stamp'] == file_stamp(final) and report['version'] == EXPORT_VERSION,
                f'{final}: inputs or output changed, select a fresh output directory')
        return dict(report, _resumed=True)
    info, data, s, a, starts, report = load_task(root)
    with TemporaryDirectory(dir=output, prefix='.building-') as tmp:
        dest = Path(tmp)/final.name
        dest.mkdir()
        videos, train, color_check = export_tables(root, dest, final, info, data, s, a, starts)
        check_tables(dest, data, s, a)
        require(file_stamp(root) == source_stamp, f'{root} changed during conversion')
        report.update(source=str(root), input_stamp=source_stamp, output_stamp=file_stamp(dest), version=EXPORT_VERSION,
                      lerobot_path=str(final), train=train, pose='none', fps=FPS, original_fps=SOURCE_FPS,
                      videos=videos, duration_per_view_s=len(data)/FPS,
                      color_correction='swap_red_blue', rgb_check=color_check)
        save_json(dest/'conversion.json', report)
        dest.rename(final)
    return report


def init_worker(workers, log_dir):
    """Bound nested parallelism while each process decodes and encodes a video."""
    global WORKER_THREADS
    if log_dir is not None:
        # Native codec/Arrow diagnostics can bypass Python's sys.stderr.
        with (log_dir / f'worker-{os.getpid()}.log').open('ab') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    WORKER_THREADS = max(1, min(4, (cpus or 1) // (2 * workers)))
    pa.set_cpu_count(WORKER_THREADS)
    pa.set_io_thread_count(WORKER_THREADS)


def run_task(task, out, pose, full):
    # Only paths and small reports cross process boundaries.
    try:
        return export_task(task, out) if full else process(task, out, pose)
    except Exception as exc:
        return dict(dataset=task.name, error=f'{type(exc).__name__}: {exc}')


def task_reports(tasks, out, pose, full, workers):
    if workers == 1:
        for task in tasks:
            yield run_task(task, out, pose, full)
        return
    # Spawn avoids inheriting PyAV and Arrow threads from the parent on Linux.
    log_dir = out/'logs' if full else None
    if log_dir is not None:
        log_dir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=(workers, log_dir)) as pool:
        jobs = [pool.submit(run_task, task, out, pose, full) for task in tasks]
        for future in as_completed(jobs):
            yield future.result()


@contextmanager
def task_progress(total):
    """Keep elapsed time live even during long intervals between completed tasks."""
    with tqdm(total=total, desc='RoboTwin', file=sys.stderr, disable=not sys.stderr.isatty(),
              mininterval=0, smoothing=0, ncols=get_terminal_size().columns or 80,
              bar_format='{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                         'elapsed {elapsed} ETA {remaining}{postfix}') as bar:
        if bar.disable:
            yield bar
            return
        stop = Event()

        def refresh():
            while not stop.wait(1):
                bar.refresh()

        timer = Thread(target=refresh, daemon=True)
        timer.start()
        try:
            yield bar
        finally:
            stop.set()
            timer.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Input task or parent of *_depth_flow_v3 tasks')
    ap.add_argument('--out', type=Path, help='Output root. Omit to audit source numeric data only')
    ap.add_argument('--workers', type=int, default=1,
                    help='Number of parallel task processes (default: 1, capped at the task count)')
    ap.add_argument('--sidecar', action='store_true', help='Legacy numeric Parquet only, source timestamps')
    ap.add_argument('--pose', choices=('none', 'base-link6', 'head-tip'), default='none',
                    help='Default: none (joints and grippers only). FK options require --sidecar')
    args = ap.parse_args()
    if args.workers < 1:
        ap.error('--workers must be a positive integer')
    root = args.root.resolve()
    tasks = ([root] if (root/'meta/info.json').is_file() else
             sorted(p for p in root.glob('*_depth_flow_v3') if p.is_dir()))
    if not tasks or (args.sidecar and not args.out) or (args.pose != 'none' and not args.sidecar):
        ap.error('Check input root. FK requires --sidecar and --out.')
    full = args.out is not None and not args.sidecar
    if args.out:
        args.out = args.out.resolve()
        if any(args.out == p or p in args.out.parents or args.out in p.parents for p in tasks):
            ap.error('Keep output separate from input tasks.')
        marker = args.out/'.robotwin55-30hz-rgb-swap-rb'
        if full and (args.out/'.robotwin55-30hz-rgb').exists():
            ap.error('This output predates color correction. Use a new --out for corrected RGB videos.')
        if args.out.exists() and (not full or (any(args.out.iterdir()) and not marker.is_file())):
            ap.error('Choose a new directory or an existing 30 Hz export root.')
        args.out.mkdir(parents=True, exist_ok=True)
        if full:
            if marker.exists() and marker.read_text() != str(root):
                ap.error('This output directory belongs to another input root.')
            marker.write_text(str(root))
    failures, manifests, summaries = [], [], []
    workers = min(args.workers, len(tasks))
    print(f'{len(tasks)} datasets, workers={workers}', file=sys.stderr, flush=True)
    started = monotonic()
    resumed = 0
    reports = task_reports(tasks, args.out, args.pose, full, workers)
    with task_progress(len(tasks)) as bar:
        for done, report in enumerate(reports, 1):
            skipped = report.pop('_resumed', False)
            resumed += int(skipped)
            if 'error' in report:
                failures.append(report)
                tqdm.write(f'{report["dataset"]} failed: {report["error"]}', file=sys.stderr)
            elif full:
                if report['train']:
                    manifests.append(dict(lerobot_path=report['lerobot_path'], episodes=report['train']))
                report = {k:v for k,v in report.items() if k not in ('train','input_stamp','output_stamp')}
                summaries.append(report)
            # Cached tasks and quick failures should not inflate the estimated conversion rate.
            excluded = resumed + len(failures)
            if bar.disable:
                elapsed = monotonic() - started
                remaining = len(tasks) - done
                completed = done - excluded
                eta = '?' if remaining else '00:00'
                if completed:
                    eta = tqdm.format_interval(elapsed * remaining / completed)
                print(f'[{done}/{len(tasks)}] elapsed {tqdm.format_interval(elapsed)} ETA {eta} '
                      f'skipped={resumed} failed={len(failures)} {report["dataset"]}', file=sys.stderr, flush=True)
            else:
                bar.initial = excluded if done < len(tasks) else 0
                bar.set_postfix_str(f'skipped={resumed} failed={len(failures)}', refresh=False)
                bar.update()
            if not sys.stdout.isatty():
                print(json.dumps(report, ensure_ascii=False), flush=True)
            elif not full:
                tqdm.write(json.dumps(report, ensure_ascii=False), file=sys.stdout)
    if full:
        # Completion order varies. Only the parent publishes the two shared files.
        summaries.sort(key=lambda r: r['dataset'])
        failures.sort(key=lambda r: r['dataset'])
        manifests.sort(key=lambda r: r['lerobot_path'])
        save_json(args.out/'summary.json', dict(tasks=summaries, failures=failures, fps=FPS, pose='none'))
        save_json(args.out/'train.json', manifests)
    print(f'{len(tasks)} datasets, {resumed} skipped, {len(failures)} failed, '
          f'elapsed {tqdm.format_interval(monotonic() - started)}', file=sys.stderr)
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
