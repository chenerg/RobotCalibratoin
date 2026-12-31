"""Offline integration tests. Requires FFmpeg with libsvtav1 for fixture creation."""
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import robotwin55 as rt


class Export30(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.src = base/'input/demo_depth_flow_v3'
        self.output = base/'output'
        self.dest = self.output/'RoboTwin__demo'
        self.epfile = self.src/'meta/episodes/chunk-000/file-000.parquet'
        self.epfile.parent.mkdir(parents=True)
        data_dir = self.src/'data/chunk-000'
        data_dir.mkdir(parents=True)
        names = ['lift bottle', 'put down bottle']
        pd.DataFrame({'task_index': [0,1]}, index=pd.Index(names, name='task')).to_parquet(
            self.src/'meta/tasks.parquet')
        features = {k: dict(names=[rt.NAMES], shape=[14], dtype='float32') for k in ['observation.state','action']}
        self.episodes = [dict(episode_index=i, length=40, dataset_from_index=i*40,
                              dataset_to_index=i*40+40, tasks=[label]) for i,label in enumerate(names)]
        for n in [40, 80]:
            subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i',
                            'testsrc2=size=128x96:rate=50','-frames:v',str(n),'-g','15',
                            '-c:v','libsvtav1','-preset','12',str(base/f'{n}.mp4')], check=True,
                           stderr=subprocess.PIPE)
        self.rgb = ('observation.images.cam_high', 'observation.images.cam_left_wrist',
                    'observation.images.cam_right_wrist')
        self.ignored = []
        for i,key in enumerate(self.rgb):
            features[key] = dict(dtype='video', shape=[3,96,128], info={'video.fps':50,'video.codec':'av1',
                                 'video.height':96, 'video.width':128, 'video.channels':3, 'has_audio':False})
            for j,ep in enumerate(self.episodes):
                split = i%2 == 1
                file = j if split else 0
                first = 0 if split else j*40
                rel = rt.VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=file)
                path = self.src/rel
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    shutil.copyfile(base/('40.mp4' if split else '80.mp4'), path)
                prefix = f'videos/{key}/'
                ep[prefix+'chunk_index'] = 0
                ep[prefix+'file_index'] = file
                ep[prefix+'from_timestamp'] = first/50
                ep[prefix+'to_timestamp'] = (first+40)/50
                ep[f'stats/{key}/count'] = [40]
        for mode in ('depth', 'flow3d'):
            for view in ('high', 'left_wrist', 'right_wrist'):
                key = f'observation.images.{mode}_{view}'
                features[key] = dict(dtype='video')
                path = self.src/rt.VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=0)
                path.parent.mkdir(parents=True)
                path.write_bytes(b'non-RGB input must never be decoded')
                self.ignored.append(path)
                for ep in self.episodes:
                    ep[f'videos/{key}/from_timestamp'] = -1
                    ep[f'stats/{key}/count'] = [40]
        pq.write_table(pa.Table.from_pylist(self.episodes), self.epfile)
        info = dict(codebase_version='v3.0', fps=50, robot_type='aloha', total_frames=80,
                    total_episodes=2, splits={'train':'0:2'}, features=features)
        rt.save_json(self.src/'meta/info.json', info)
        rt.save_json(self.src/'meta/stats.json', {k: {'count':[80], 'mean':[[[1]],[[0]],[[0]]]}
                                                  for k in features})
        f = np.arange(80)%40
        ep = np.arange(80)//40
        q = np.random.default_rng(7).random((82,14),dtype=np.float32)
        self.s, self.a = q[np.arange(80)+ep], q[np.arange(80)+ep+1]
        data = rt.as_table(dict(index=np.arange(80),frame_index=f, episode_index=ep,
                                task_index=ep, timestamp=(f/50).astype(np.float32),
                                **{'observation.state':self.s, 'action':self.a}))
        pq.write_table(data[:53],data_dir/'file-000.parquet')
        pq.write_table(data[53:],data_dir/'file-001.parquet')

    def run_cli(self, *flags):
        argv = ['robotwin55.py',str(self.src.parent),'--out',str(self.output), *flags]
        with patch.object(sys,'argv',argv), patch.object(rt,'fk',side_effect=AssertionError('FK invoked')) as fk:
            code = rt.main()
            fk.assert_not_called()
        return code

    def test_export_and_resume(self):
        self.assertEqual(self.run_cli(), 0)
        info = json.loads((self.dest/'meta/info.json').read_text())
        self.assertEqual((info['fps'], info['total_frames'], info['total_videos']), (30,80,4))
        outputs = ('observation.images.head', 'observation.images.left_wrist', 'observation.images.right_wrist')
        self.assertEqual({k for k,v in info['features'].items() if v['dtype']=='video'}, set(outputs))
        self.assertEqual({p.name for p in (self.dest/'videos').iterdir()}, set(outputs))
        stats = json.loads((self.dest/'meta/stats.json').read_text())
        self.assertEqual({k for k in stats if k.startswith('observation.images.')}, set(outputs))
        table = rt.read(self.dest,'data',None)
        self.assertFalse(any('eef' in name for name in table.column_names))
        np.testing.assert_allclose(table['timestamp'].to_numpy(), np.arange(80)%40/30)
        np.testing.assert_allclose(table['source_timestamp'].to_numpy(), np.arange(80)%40/50)
        for name, expected in [('state_unified',self.s), ('action_unified',self.a)]:
            data = np.stack(table[name].to_numpy())
            np.testing.assert_array_equal(data[:,np.r_[0:6,28,7:13,29]],expected)
            self.assertFalse(data[:,14:28].any())
        for name in ('mask_state','mask_action','reliability'):
            mask = np.stack(table[name].to_numpy())
            self.assertTrue((mask.sum(1)==14).all() and not mask[:,14:28].any())
        stats = json.loads((self.dest/'meta/causal_action_stats.json').read_text())
        self.assertEqual(stats['state']['count'], [16])
        self.assertEqual(stats['action']['count'], [512])
        for slot, j in [(0,0),(28,6),(9,9),(29,13)]:
            delta = [self.a[i:i+32,j]-(self.s[i,j] if j not in (6,13) else 0)
                     for lo in (0,40) for i in range(lo,lo+8)]
            self.assertAlmostEqual(stats['action']['q99'][slot], np.quantile(np.array(delta,dtype=float),.99))
        ep = rt.read(self.dest,'meta/episodes',None).to_pylist()[1]
        self.assertFalse(any('.depth_' in k or '.flow3d_' in k for k in ep))
        self.assertFalse(any('observation.images.cam_' in k for k in ep))
        for i,key in enumerate(outputs):
            rel = info['video_path'].format(video_key=key, chunk_index=ep[f'videos/{key}/chunk_index'],
                                            file_index=ep[f'videos/{key}/file_index'])
            self.assertTrue((self.dest/rel).is_file())
            self.assertEqual(ep[f'stats/{key}/count'], [40])
            self.assertEqual(ep[f'videos/{key}/from_timestamp'],0 if i%2 else 40/30)
            self.assertEqual(info['features'][key]['info']['video.fps'],30)
        self.assertEqual(info['custom']['color_correction'], 'swap_red_blue')
        image_stats = json.loads((self.dest/'meta/stats.json').read_text())
        for source, key in zip(self.rgb, outputs):
            header = info['features'][key]['info']
            self.assertEqual((header['video.codec'],header['video.pix_fmt']), ('h264','yuv420p'))
            frames = []
            for path in sorted((self.dest/'videos'/key).glob('*/*.mp4')):
                with av.open(str(self.src/'videos'/source/path.relative_to(self.dest/'videos'/key))) as before, av.open(str(path)) as after:
                    self.assertEqual(after.streams.video[0].average_rate, 30)
                    pairs = zip(before.decode(video=0), after.decode(video=0), strict=True)
                    for i,(a,b) in enumerate(pairs):
                        self.assertEqual(b.pts*b.time_base*30, i)
                        original = a.to_ndarray(format='rgb24').astype(np.int16)
                        rgb = b.to_ndarray(format='rgb24')
                        frames.append(rgb)
                        # Test each channel independently, including unchanged green.
                        error = np.abs(rgb - original[:,:,[2,1,0]]).mean(axis=(0,1))
                        self.assertLess(error.max(), 15)
                        self.assertLess(error.mean(), np.abs(rgb-original).mean()/2)
            self.assertEqual(len(frames), 80)
            decoded = np.asarray(frames)/255.
            for metric in ('min','max','mean','std'):
                reduce = getattr(np,metric)
                np.testing.assert_allclose(np.ravel(image_stats[key][metric]), reduce(decoded,axis=(0,1,2)))
                np.testing.assert_allclose(np.ravel(ep[f'stats/{key}/{metric}']), reduce(decoded[40:],axis=(0,1,2)))
        self.ignored[0].write_bytes(b'changes to ignored videos must not break resume')
        with patch.object(rt,'encode_rgb',side_effect=AssertionError('repeat encode')):
            self.assertEqual(self.run_cli('--pose','none'),0)

        next((self.dest/'videos'/outputs[0]).glob('*/*.mp4')).unlink()
        self.assertEqual(self.run_cli(), 1)

    def test_reject_old_camera_names(self):
        self.output.mkdir()
        (self.output/'.robotwin55-30hz-rgb-swap-rb').write_text(str(self.src.parent))
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertFalse((self.output/'train.json').exists())

    def test_reject_uncorrected_export_root(self):
        self.output.mkdir()
        (self.output/'.robotwin55-30hz-rgb').write_text(str(self.src.parent))
        with self.assertRaises(SystemExit):
            self.run_cli()
        self.assertFalse((self.output/'train.json').exists())

    def test_invalid_offset(self):
        self.episodes[1][f'videos/{rt.VIEWS[0]}/from_timestamp'] += .02
        pq.write_table(pa.Table.from_pylist(self.episodes), self.epfile)
        self.assertEqual(self.run_cli(),1)
        self.assertFalse(self.dest.exists())
        self.assertEqual(json.loads((self.output/'train.json').read_text()), [])

    def test_parallel_export_failure_and_resume(self):
        second = self.src.parent/'other_depth_flow_v3'
        shutil.copytree(self.src, second)
        bad = self.src.parent/'bad_depth_flow_v3'
        bad.mkdir()
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(self.run_cli('--workers', '2'), 1)
        reports = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertCountEqual([r['dataset'] for r in reports], [self.src.name, second.name, bad.name])
        self.assertNotIn('\r', stderr.getvalue())
        self.assertNotIn('videos/observation.', stderr.getvalue())
        self.assertIn('[3/3] elapsed ', stderr.getvalue())
        self.assertIn('ETA 00:00 skipped=0 failed=1', stderr.getvalue())
        logs = list((self.output/'logs').glob('worker-*.log'))
        self.assertTrue(any('videos/observation.' in f.read_text(errors='replace') for f in logs))
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual([r['dataset'] for r in summary['failures']], [bad.name])
        self.assertEqual([r['dataset'] for r in summary['tasks']], [self.src.name, second.name])
        manifest = json.loads((self.output/'train.json').read_text())
        self.assertEqual([Path(r['lerobot_path']).name for r in manifest],
                         ['RoboTwin__demo', 'RoboTwin__other'])
        for item in manifest:
            self.assertEqual(item['episodes'], [0, 1])
            root = Path(item['lerobot_path'])
            self.assertEqual(rt.read(root, 'data', None).num_rows, 80)
            self.assertEqual(len(list((root/'videos').glob('*/*/*.mp4'))), 4)
        self.assertFalse((self.output/'RoboTwin__bad').exists())

        # Fix just the failed task. Changing concurrency must preserve both successes.
        stamp = (self.dest/'conversion.json').stat().st_mtime_ns
        shutil.copytree(self.src, bad, dirs_exist_ok=True)
        self.assertEqual(self.run_cli('--workers', '8'), 0)
        self.assertEqual((self.dest/'conversion.json').stat().st_mtime_ns, stamp)
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['failures'], [])
        self.assertEqual([r['dataset'] for r in summary['tasks']], [bad.name, self.src.name, second.name])
        complete = (self.output/'train.json').read_bytes()
        self.assertEqual(len(json.loads(complete)), 3)
        self.assertEqual(self.run_cli('--workers', '1'), 0)
        self.assertEqual((self.output/'train.json').read_bytes(), complete)
        self.assertEqual(json.loads((self.output/'summary.json').read_text()), summary)

    def test_invalid_workers(self):
        for workers in ('0', '-1', '1.5'):
            with self.subTest(workers=workers), self.assertRaises(SystemExit) as error:
                self.run_cli('--workers', workers)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())


class ProgressTest(unittest.TestCase):
    def test_interactive_progress_includes_resumed_and_failed_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'tasks'
            for name in ('cached', 'broken', 'new'):
                (root/(name+'_depth_flow_v3')).mkdir(parents=True)
            reports = [
                dict(dataset='cached', train=[], _resumed=True),
                dict(dataset='broken', error='bad frame'),
                dict(dataset='new', train=[]),
            ]
            stdout, stderr = io.StringIO(), io.StringIO()
            stdout.isatty = stderr.isatty = lambda: True
            argv = ['robotwin55.py', str(root), '--out', str(Path(tmp)/'out'), '--workers', '2']
            with (patch.object(sys, 'argv', argv), patch.object(rt, 'task_reports', return_value=reports),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                self.assertEqual(rt.main(), 1)
            self.assertEqual(stdout.getvalue(), '')
            text = stderr.getvalue()
            self.assertIn('0/3 elapsed', text)
            self.assertIn('3/3 elapsed', text)
            self.assertIn('ETA 00:00', text)
            self.assertIn('skipped=1 failed=1', text)
            self.assertEqual(text.count('broken failed: bad frame'), 1)


if __name__ == '__main__':
    unittest.main()
