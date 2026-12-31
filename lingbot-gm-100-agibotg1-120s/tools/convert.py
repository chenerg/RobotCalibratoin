"""Export GM100 AgiBot G1 from standard_v3. Run from any working directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kinematics import ROOT, TCP, head_tcp, mount_optical

sys.path.append(str(ROOT.parent))
from conversion_progress import Progress

IDS = ["episode_index", "frame_index", "timestamp", "task_index"]
FIELDS = ["state_unified", "action_unified", "mask_state", "mask_action"]
VIEWS = ["observation.images." + k for k in ("head", "left_wrist", "right_wrist")]
HEAD = "source.observation.state.head.position"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:06d}.parquet"
WINDOW = "meta/unified_train_index.jsonl"
CONFIG = json.loads((ROOT / "conversion.json").read_text())
CAMERAS = json.loads((ROOT / "metadata/cameras.json").read_text())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def lines(path, records):
    with path.open("w") as f:
        for row in records:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def index(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return by_episode(rows, path)


def by_episode(rows, path):
    lookup = {r["episode_index"]: r for r in rows}
    require(len(lookup) == len(rows), f"Duplicate IDs in {path}")
    return lookup


def inventory():
    groups = {}
    with (ROOT / "metadata/episodes.csv").open() as f:
        for row in csv.DictReader(f):
            t, i = row["task"], int(row["episode_index"])
            group = groups.setdefault(t, {})
            require(i not in group, f"Duplicate {t}/{i}")
            group[i] = int(row["length"])
    require(groups.keys() == CAMERAS.keys(), "Task / calibration mismatch")
    for t, c in CAMERAS.items():
        h = CONFIG["height"]
        require(c["source"] == t and c["parent"] == "head_link2" and c["axes"] == "SAPIEN"
                and [c[k] for k in ("width","height","fx","fy","cx","cy")] == [1280,h,640,640,640,h/2],
                f"Wrong camera {t}")
        mount_optical(c)
    return groups


def pack(s, a, ms, ma, head, camera, continuous):
    """Keep current joint and opening slots. Copy TCP in the next camera frame."""
    n = len(s)
    state, action, sm, am = [np.zeros((n,55), dtype=np.float32) for _ in FIELDS]
    keep = np.r_[0:14,28:30]
    for src, mask, dst, valid in [(s,ms,state,sm),(a,ma,action,am)]:
        require(np.isin(mask[:,keep], [0,1]).all(), "Nonbinary source mask")
        valid[:,keep] = mask[:,keep]
        dst[:,keep] = np.where(mask[:,keep], src[:,keep], 0)
        require(np.isfinite(dst).all(), "Nonfinite active joint or opening")
        require(((dst[:,28:30]>=0)&(dst[:,28:30]<=1)).all(), "Expected open_01")
    tcp = head_tcp(state[:,:14], head, camera)
    for j, side in enumerate(("left_tcp","right_tcp")):
        good = sm[:,7*j:7*j+7].all(axis=1)
        k = slice(14+7*j,21+7*j)
        state[good,k] = tcp[side][good]
        sm[good,k] = 1
    target = np.minimum(np.arange(n)+1,n-1)
    action[:,14:28] = state[target,14:28]
    am[:,14:28] = sm[target,14:28]
    breaks = np.flatnonzero(~continuous)
    action[breaks,14:28] = 0
    am[breaks,14:28] = 0
    return dict(zip(FIELDS,(state,action,sm,am)))


def matrix(b, k, width=55):
    col = b[k].combine_chunks()
    fixed = col.type == pa.list_(pa.float32(),width)
    variable = (k == HEAD and col.type == pa.list_(pa.float32())
                and np.all(pc.list_value_length(col).to_numpy() == width))
    require((fixed or variable) and not col.null_count and not col.values.null_count,
            f"Invalid column {k}")
    return col.flatten().to_numpy().reshape(len(b),width)


def episode_index(meta):
    path = meta / "episodes.jsonl"
    if path.exists():
        return index(path)

    directory = meta / "episodes"
    files = sorted(directory.glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"Missing {path} and {directory}/chunk-*/*.parquet")
    rows = []
    for file in files:
        rows.extend(pq.read_table(file, columns=["episode_index", "length", "tasks"]).to_pylist())
    return by_episode(rows, directory)


def metadata(src, task, wanted):
    root = src / ("AgiBotG1__" + task)
    meta = root / "meta"
    info = json.loads((meta/"info.json").read_text())
    ep = episode_index(meta)
    qc = index(meta / "qc_index.jsonl")
    win = index(meta / "unified_train_index.jsonl")
    require(info["codebase_version"]=="v3.0" and info["fps"]==30 and
            info["splits"] == {"train":f"0:{len(ep)}"} and ep.keys()==qc.keys()
            and win.keys()<=qc.keys(), f"Unexpected source snapshot {task}")
    for i,n in wanted.items():
        row = qc[i]
        require(ep[i]["length"]==n and 0<n<=row["original_frames"], f"Length mismatch {task}/{i}")
        if i in win:
            require(all(row[k]==win[i][k] for k in ("window","views","data_path","row_group"))
                    and not row["reasons"], f"Train/QC mismatch {task}/{i}")
            lo,hi=win[i]["window"]
            require(0<=lo<hi<=n, f"Invalid window {task}/{i}")
    return root,info,ep,qc,win


def videos(root, info, row, n, cache, reasons):
    import av
    result = {}
    require([Path(v["path"]).parts[1] for v in row["views"]] == VIEWS, "Camera order")
    for k,v in zip(VIEWS,row["views"]):
        path = Path(v["path"])
        chunk, file = int(path.parent.name.split("-")[-1]), int(path.stem.split("-")[-1])
        require(str(path)==info["video_path"].format(video_key=k,chunk_index=chunk,file_index=file),
                f"Unexpected video reference {path}")
        if path not in cache:
            with av.open(str(root/path)) as video:
                stream = video.streams.video[0]
                cache[path] = (stream.width,stream.height,stream.frames,stream.average_rate)
        w,h,count,rate = cache[path]
        if k == VIEWS[0]:
            require((w,h)==(1280,CONFIG["height"]), f"Wrong gripper or head resolution {root/path}")
        feature = info["features"][k]
        feature["shape"]=[h,w,3]
        for name in ("info","video_info"):
            if name in feature:
                feature[name].update({"video.width":w,"video.height":h})
        off = v["frame_offset"]
        if rate!=info["fps"] or not 0<=off<=count-n:
            reasons.append("video_interval_or_clock:"+k)
        for label,value in dict(chunk_index=chunk,file_index=file,frame_offset=off,
                                from_timestamp=off/info["fps"],to_timestamp=(off+n)/info["fps"]).items():
            result[f"videos/{k}/{label}"]=value
    return result


def export_task(job, counts):
    src,stage,task,wanted = job
    root,info,eps,qc,win = metadata(src,task,wanted)
    dest = stage / ("task_"+task)
    meta = dest/"meta"
    (meta/"episodes/chunk-000").mkdir(parents=True)
    (dest/"videos").symlink_to(root/"videos", target_is_directory=True)
    shutil.copyfile(root/"meta/tasks.parquet",meta/"tasks.parquet")
    tasks = {r["task_index"]:r["task"] for r in pq.read_table(meta/"tasks.parquet").to_pylist()}
    camera = CAMERAS[task]
    save(meta/"cameras.json",dict(camera, T_head_link2_from_optical=mount_optical(camera).tolist()))
    save(meta/"tcp_frame.json",TCP)
    entries,metadata_rows,windows,reports,mapping,train=[],[],[],[],[],[]
    offset=0
    cache={}
    for ordinal,(i,n) in enumerate(sorted(wanted.items())):
        row=qc[i]
        reasons=list(row["reasons"])
        video=videos(root,info,row,n,cache,reasons)
        source=Path(row["data_path"])
        require(not source.is_absolute() and ".." not in source.parts, "Invalid data path")
        with pq.ParquetFile(root/source) as pf:
            b=pf.read_row_group(row["row_group"],columns=IDS+FIELDS+[HEAD],use_threads=False)
        b=b.filter(pc.equal(b["episode_index"],i))
        require(len(b)==n and np.array_equal(b["frame_index"].to_numpy(),np.arange(n)),
                f"Frame mismatch {task}/{i}")
        tid=int(b["task_index"][0].as_py())
        require(tid in tasks and np.all(b["task_index"].to_numpy()==tid), "Task mismatch")
        times=b["timestamp"].to_numpy()
        require(np.isfinite(times).all(),"Invalid timestamps")
        continuous=np.isclose(np.diff(times),1/info["fps"],rtol=0,atol=1e-4)
        values=pack(*(matrix(b,k) for k in FIELDS),matrix(b,HEAD,2),camera,continuous)
        breaks=np.flatnonzero(~continuous).tolist()
        if i in win:
            lo,hi=win[i]["window"]
            if not continuous[lo:hi-1].all():
                reasons.append("timestamp_gap")
            for key in ("mask_state","mask_action"):
                if not values[key][lo:hi,:30].all():
                    reasons.append(key+"_incomplete")
        else:
            reasons.append("no_upstream_train_window")
        b=b.select(IDS).replace_schema_metadata({b"episode_index":str(i).encode(),
                   b"source_episode_index":str(i).encode(),b"camera_class":task.encode()})
        for key,value in values.items():
            b=b.append_column(key,pa.FixedSizeListArray.from_arrays(pa.array(value.ravel()),55))
        b=b.append_column("index",pa.array(np.arange(offset,offset+n,dtype=np.int64)))
        chunk,file=divmod(ordinal,1000)
        path=DATA.format(chunk_index=chunk,file_index=file)
        (dest/path).parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(b,dest/path,compression="zstd",row_group_size=n)
        refs=dict(episode_index=i,source_episode_index=i,camera_class=task)
        entries.append({**eps[i],**refs,"source_fps":info["fps"]})
        metadata_rows.append({**refs,**video,"length":n,"tasks":eps[i]["tasks"],"task_index":tid,
            "task":tasks[tid],"source_fps":float(info["fps"]),"dataset_from_index":offset,
            "dataset_to_index":offset+n,"data/chunk_index":chunk,"data/file_index":file,
            "data/file_from_offset":0,"data/file_to_offset":n,"meta/episodes/chunk_index":0,
            "meta/episodes/file_index":0})
        if i in win:
            windows.append({**win[i],**refs,"data_path":path,"row_group":0,"kind":"tcp_next_state_terminal_hold"})
        if not reasons:
            train.append(i)
        mapping.append(dict(**refs,task=task,length=n,source_data_path=str(source),
            source_row_group=row["row_group"],data_path=path,train=not reasons))
        reports.append(dict(**refs,train=not reasons,source_qc=row,breaks=breaks,review_reasons=reasons))
        offset+=n
        counts.add(episodes=1, frames=n)
    pq.write_table(pa.Table.from_pylist(metadata_rows),meta/"episodes/chunk-000/file-000.parquet")
    lines(meta/"episodes.jsonl",entries)
    lines(dest/WINDOW,windows)
    lines(dest/"episode-qc.jsonl",reports)
    save(meta/"info.json",dict(codebase_version="v3.0",robot_type=CONFIG["robot"],fps=info["fps"],
         total_frames=offset,total_tasks=len(tasks),total_episodes=len(entries),chunks_size=1000,
         total_chunks=chunk+1,total_videos=len(cache),data_path=DATA,video_path=info["video_path"],
         features={k:info["features"][k] for k in [*b.column_names,*VIEWS]},
         custom=dict(source_task=str(root),layout="gm100-joint-tcp-open-55d-v1",camera_class=task,
            eef="head optical fixed closed tips, metres, xyzw",action="current commands, next measured TCP, terminal hold")))
    counts.add(tasks=1)
    return task,train,mapping


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(CONFIG["source"]))
    p.add_argument("--out", type=Path)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--episodes", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stats-script", type=Path, default=CONFIG["stats_script"])
    p.add_argument("--skip-stats", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    groups = inventory()
    selected = {}
    for t in args.tasks or groups:
        if t not in groups:
            p.error(f"{t} is outside {CONFIG['robot']}")
        ids = args.episodes or groups[t]
        if not set(ids) <= groups[t].keys():
            p.error(f"Unknown episode in {t}")
        selected[t] = {i:groups[t][i] for i in ids}
    src = args.source.resolve()
    summary = dict(robot=CONFIG["robot"], source=str(src), tasks=len(selected),
                   episodes=sum(map(len,selected.values())),
                   frames=sum(sum(g.values()) for g in selected.values()))
    if args.dry_run:
        summary["upstream_train"] = sum(len(g.keys() & metadata(src,t,g)[-1].keys())
                                        for t,g in selected.items())
        print(json.dumps(summary))
        return
    if not args.out:
        p.error("--out required")
    out = args.out.resolve()
    if args.out.is_symlink() or out.exists() or src in out.parents:
        p.error("Choose a new output directory outside the source")
    stats = args.stats_script or ROOT.parent / "common/compute_action_stats.py"
    if not args.skip_stats and not stats.is_file():
        p.error(f"Missing statistics script: {stats}. Provide --stats-script or use --skip-stats")
    out.parent.mkdir(parents=True, exist_ok=True)
    with Progress(summary["robot"], min(args.workers, len(selected)), len(selected),
                  summary["episodes"], summary["frames"]) as progress:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)/"dataset"
            with ThreadPoolExecutor(args.workers) as pool:
                jobs = ((src, stage, t, g) for t, g in selected.items())
                results = list(pool.map(partial(export_task, counts=progress.counts), jobs))
            train = [dict(lerobot_path=str(out/("task_"+t)),episodes=ids) for t,ids,_ in results if ids]
            summary["train"] = sum(len(r["episodes"]) for r in train)
            summary["excluded_from_train"] = summary["episodes"]-summary["train"]
            summary["stats"] = "skipped" if args.skip_stats or not train else "pending"
            save(stage/"train.json",train)
            lines(stage/"episode_mapping.jsonl",(r for _,_,rows in results for r in rows))
            save(stage/"summary.json",summary)
            stage.rename(out)
        if summary["stats"] == "pending":
            progress.report("statistics")
            subprocess.run([sys.executable,str(stats),str(out/"train.json"),"--workers",str(args.workers),
                            "--block","32","--episode-window-index",WINDOW],check=True)
            for r in train:
                json.loads((Path(r["lerobot_path"])/"meta/causal_action_stats.json").read_text())
            summary["stats"] = "complete"
            save(out/"summary.json",summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
