"""Two synthetic episodes in one source shard. No real dataset needed."""
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from export_lerobot import CAMERAS, WINDOW, export, jsonl, write
from check_lerobot import verify
from unified55 import INFO, pack


def video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as f:
        stream = f.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64,48,"yuv420p"
        for t in range(220):
            rgb = np.full((48,64,3), 40 if t<110 else 190, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb,format="rgb24")):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)


def run(base, stats, nested=False):
    src, cache, out = base/"src",base/"tcp",base/"export"
    root = src/"task_7"
    if nested:
        root = root/"canonical_55d"
    (root/"meta").mkdir(parents=True)
    (root/"data").mkdir()
    cache.mkdir()
    video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    views=[]
    for key in CAMERAS.values():
        path=video_path.format(video_key=key,chunk_index=0,file_index=4)
        video(root/path)
        views.append(dict(path=path,ok=True,frames=220,fps=30,irregular_pts=0))
    pq.write_table(pa.table(dict(task_index=[0],task=["Test two files"])), root/"meta/tasks.parquet")
    pq.write_table(pa.table(dict(subtask_index=[0],subtask=["Check offsets"])),root/"meta/subtasks.parquet")
    rows, entries, sources, windows = [],[],[],[]
    for old, n, offset in [(8,94,110),(2,90,0)]:
        idx=dict(episode_index=old,window=[2,n-2],row_group=0,data_path="data/input.parquet",
                 views=[dict(v,frame_offset=offset) for v in views])
        windows.append(idx)
        annotations=[dict(start_frame=0,end_frame=n,action_text=f"Check offset {old}")]
        entries.append(dict(episode_index=old,action_config=annotations,tasks=["Test two files"],length=n))
        state = np.zeros((n,55))
        state[:,:14] = np.arange(n)[:,None]*.001 + np.arange(14)*.01
        b=pa.table(dict(episode_index=[old]*n,task_index=[0]*n,timestamp=np.arange(n)/30,
                        frame_index=np.arange(n),state_unified=state.tolist(),
                        mask_state=np.ones_like(state).tolist(),action_unified=np.zeros((n,55)).tolist(),
                        mask_action=np.ones((n,55)).tolist()))
        tcp=np.zeros((n,7))
        tcp[:,0]=old+np.arange(n)*.001
        tcp[:,6]=1
        cols,_=pack(b,dict(idx=idx),dict(left_tcp=tcp,right_tcp=tcp),np.ones((n,2)))
        table=pa.table(cols)
        # Re-export one legacy preview and one current preview together.
        sidecar = table.append_column("source_pose_suspect", pa.array([True]*n)) if old == 8 else table
        pq.write_table(sidecar,cache/f"{old}.parquet")
        sources.append(table.append_column("subtask_index",pa.array([0]*n)))
        profile=dict(task_id=7,episode_index=old,agibot_episode_id=old+100,numeric_ok=True,
                     wrist_side_ok=True,path=f"fixture/{old}",action_sha256=hashlib.sha256(
                         json.dumps(annotations,sort_keys=True,separators=(",",":")).encode()).hexdigest())
        rows.append(dict(task_id=7,episode_index=old,frames=n,source_index=idx,agibot_episode_id=old+100,
                         head_profile=profile,eef_path=f"{old}.parquet",calibration_status="fixture",
                         train_ready=False))
    pq.write_table(pa.concat_tables(sources),root/"data/input.parquet")
    features={k:{"dtype":"int64","shape":[1]} for k in sources[0].column_names}
    features["index"]={"dtype":"int64","shape":[1]}
    features["timestamp"]={"dtype":"float64","shape":[1]}
    for key in ("state_unified","action_unified","mask_state","mask_action"):
        features[key]={"dtype":"float32","shape":[55]}
    for key in CAMERAS.values():
        features[key]={"dtype":"video","shape":[48,64,3],"names":["height","width","rgb"]}
    write(root/"meta/info.json",dict(codebase_version="v3.0",video_path=video_path,fps=30,features=features))
    jsonl(root/"meta/episodes.jsonl",entries)
    jsonl(root/WINDOW,windows)
    jsonl(root/"episode-qc.jsonl",[dict(episode_index=x,is_trainable=True,split="train") for x in (2,8)])
    jsonl(cache/"episodes.jsonl",rows)
    write(cache/"info.json",dict(layout=INFO["layout"],version="tcp-tip-v3"))
    export(Namespace(out=out,source=src,sidecars=[cache],offline_cache=None,stats_script=stats,workers=1))
    dest=out/"task_7"
    assert (dest/"videos").is_symlink()
    assert (dest/"videos").samefile(root/"videos")
    assert json.loads((dest/"meta/info.json").read_text())["custom"]["source_task"] == str(root.resolve())
    metadata=pq.read_table(dest/"meta/episodes/chunk-000/file-000.parquet").to_pylist()
    assert [m["source_episode_index"] for m in metadata]==[2,8]
    assert [m["episode_index"] for m in metadata]==[2,8]
    assert json.loads((out/"train.json").read_text())[0]["episodes"]==[2,8]
    assert [m["data/file_from_offset"] for m in metadata]==[0,0]
    assert [m["data/file_index"] for m in metadata]==[0,1]
    assert [m["dataset_from_index"] for m in metadata]==[0,90]
    assert [m["videos/observation.images.head/from_timestamp"] for m in metadata]==[0,110/30]
    paths = ["data/chunk-000/file-000000.parquet", "data/chunk-000/file-000001.parquet"]
    assert sorted(str(p.relative_to(dest)) for p in (dest/"data").glob("*/*.parquet")) == paths
    for manifest in (dest/WINDOW, out/"episode_mapping.jsonl"):
        assert [r["data_path"] for r in map(json.loads,manifest.read_text().splitlines())] == paths
    assert "source_pose_suspect" not in json.loads((dest/"meta/info.json").read_text())["features"]
    assert "source_pose_warnings" not in (dest/"episode-qc.jsonl").read_text()
    for path in paths:
        assert "source_pose_suspect" not in pq.read_schema(dest/path).names
    assert not list(out.glob("action_*.yaml"))
    verify(out/"train.json",True)
    # Batch publishing must keep validation and review IDs out of train.json.
    from convert_task import publish
    batch = base/"batch"
    meta = batch/"task_7/meta"
    meta.mkdir(parents=True)
    write(meta/"complete.json", {})
    jsonl(meta/"episode_mapping.jsonl", [
        dict(episode_index=i, length=90, source_split=split)
        for i, split in [(2, "train"), (8, "validation"), (9, None)]])
    publish(batch, src, {})
    assert json.loads((batch/"train.json").read_text())[0]["episodes"] == [2]
    assert not list(batch.glob("action_*.yaml"))
    assert not (batch/"review.json").exists() and not (batch/"validation.json").exists()


if __name__=="__main__":
    for nested in (False, True):
        with TemporaryDirectory() as tmp:
            run(Path(tmp), Path(sys.argv[1]), nested)
