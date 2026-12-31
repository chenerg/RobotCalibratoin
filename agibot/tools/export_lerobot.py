"""Package verified 55D sidecars as independent per-task Causal-WAM LeRobot v3 roots."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from unified55 import INFO

CAMERAS = dict(head="observation.images.head", left="observation.images.left_wrist",
               right="observation.images.right_wrist")
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:06d}.parquet"
WINDOW = "meta/unified_train_index.jsonl"
DEFAULT_STATS = Path(__file__).resolve().parents[2] / "common/compute_action_stats.py"


def task_root(source, task):
    """Prefer the canonical LeRobot root independently for each source task."""
    root = source / f"task_{task}"
    canonical = root / "canonical_55d"
    return canonical if canonical.is_dir() else root


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def indexed(path, wanted):
    found = {}
    with path.open() as f:
        for row in map(json.loads, f):
            key = row["episode_index"]
            if key in wanted:
                require(key not in found, f"Duplicate episode {key} in {path}")
                found[key] = row
    require(wanted == found.keys(), f"Missing episodes in {path}: {wanted - found.keys()}")
    return found


def matrix(b, name):
    col = b[name].combine_chunks()
    require(col.type == pa.list_(pa.float32(), 55) and not col.null_count, name)
    return col.flatten().to_numpy(zero_copy_only=False).reshape(len(b), 55)


def check(b, row, ep, idx):
    i, n = row["episode_index"], row["frames"]
    profile = row["head_profile"]
    sig = hashlib.sha256(json.dumps(ep["action_config"], sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()
    require(profile["numeric_ok"] and profile["wrist_side_ok"] and profile["action_sha256"] == sig
            and profile["task_id"] == row["task_id"] and profile["episode_index"] == i
            and profile["agibot_episode_id"] == row["agibot_episode_id"], "Calibration mismatch")
    require(n == len(b) == ep["length"] and i == idx["episode_index"] == ep["episode_index"]
            and idx == row["source_index"], "Source index changed")
    require(np.array_equal(b["frame_index"].to_numpy(), np.arange(n))
            and np.all(b["episode_index"].to_numpy() == i), "Frame order changed")
    lo, hi = idx["window"]
    require(0 <= lo < hi <= n, "Invalid source window")
    s, a, ms, ma = (matrix(b, k) for k in ("state_unified", "action_unified", "mask_state", "mask_action"))
    mask = np.zeros(55, np.float32)
    mask[:30] = 1
    require(np.isfinite(s).all() and np.isfinite(a).all() and not s[:, mask==0].any()
            and not a[:, mask==0].any(), "Invalid 55D values or padding")
    for q in (s[:,17:21], s[:,24:28]):
        require(np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5), "Invalid xyzw")
    for g in (s[:,28:30], a[:,28:30]):
        require(((0 <= g) & (g <= 1)).all(), "Invalid gripper openness")
    expected = np.broadcast_to(mask, ma.shape).copy()
    target = s[np.minimum(np.arange(n)+1, n-1),:28]
    for t in row.get("breaks", []):
        require(0 <= t < n-1 and row.get("review_reasons"), "Invalid source break")
        expected[t,:28] = 0
        target[t] = 0
    require(np.all(ms == mask) and np.array_equal(ma, expected), "Unexpected feature mask")
    require(np.array_equal(a[:,:28], target), "Expected next joints and TCP and terminal hold")


def source_labels(root, idx, b):
    cols = ["episode_index", "frame_index", "timestamp", "task_index", "subtask_index",
            "state_unified", "action_unified", "mask_action"]
    with pq.ParquetFile(root / idx["data_path"]) as pf:
        part = pf.read_row_group(idx["row_group"], columns=cols)
    part = part.filter(pc.equal(part["episode_index"], idx["episode_index"]))
    for k in cols[:4]:
        require(part[k].equals(b[k]), f"Source mismatch: {k}")
    require(np.array_equal(matrix(part, "state_unified")[:, :14], matrix(b, "state_unified")[:, :14]),
            "Arm joint state mismatch")
    for k in ("state_unified", "action_unified", "mask_action"):
        require(np.allclose(matrix(part,k)[:,28:30], matrix(b,k)[:,28:30], rtol=0, atol=1e-7),
                f"Gripper mismatch: {k}")
    return part["subtask_index"]


def video_columns(root, idx, info, n, offline, review=False):
    values = {}
    fps = info["fps"]
    for v in idx["views"]:
        p = Path(v["path"])
        key = p.parts[1]
        require(key in CAMERAS.values() and (review or (
                v["fps"] == fps and v["ok"] and not v["irregular_pts"]
                and 0 <= v["frame_offset"] <= v["frames"] - n)),
                f"Unaligned video {p}")
        chunk, file = int(p.parent.name.removeprefix("chunk-")), int(p.stem.removeprefix("file-"))
        require(str(p) == info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file),
                f"Bad video path {p}")
        if not offline:
            require((root / p).is_file(), f"Missing video: {root / p}")
        prefix = f"videos/{key}/"
        require(prefix+"file_index" not in values, f"Duplicate view {key}")
        values.update({prefix+"chunk_index": chunk, prefix+"file_index": file,
                       prefix+"from_timestamp": v["frame_offset"]/fps,
                       prefix+"to_timestamp": (v["frame_offset"]+n)/fps})
    require(len(values)==12, "Missing camera")
    return values


def export_task(src, out, task, records, cache):
    name = f"task_{task}"
    root, dest = task_root(src, task), out / name
    meta = dest / "meta"
    wanted = {r["episode_index"] for _, r in records}
    require(len(wanted)==len(records), f"Duplicate source episode in {name}")
    if cache:
        m = read(cache / "data" / str(task) / "meta.json")
        require(wanted == {m["ep"]["episode_index"]}, "Offline cache supports one episode per task")
        info, eps, indices = m["info"], {m["ep"]["episode_index"]:m["ep"]}, {m["idx"]["episode_index"]:m["idx"]}
        qc = {}
        tasks = None
    else:
        info = read(root / "meta/info.json")
        eps = indexed(root / "meta/episodes.jsonl", wanted)
        indices = indexed(root / WINDOW, wanted)
        qc = indexed(root / "episode-qc.jsonl", wanted)
        tasks = pq.read_table(root / "meta/tasks.parquet",columns=["task_index","task"])
        subtasks = pq.read_table(root / "meta/subtasks.parquet",columns=["subtask_index","subtask"])
    require(info["codebase_version"]=="v3.0", "Expected standard_v3")
    (meta / "episodes/chunk-000").mkdir(parents=True)
    (dest / "videos").symlink_to(root / "videos", target_is_directory=True)
    frames = 0
    entries, metadata, windows, mapping, reports = [], [], [], [], []
    for ordinal, (path, row) in enumerate(sorted(records, key=lambda x:x[1]["episode_index"])):
        old = row["episode_index"]
        ep, idx = eps[old], indices[old]
        b = pq.read_table(path)
        # Older preview sidecars may include the retired diagnostic column.
        if "source_pose_suspect" in b.column_names:
            b = b.drop(["source_pose_suspect"])
        check(b, row, ep, idx)
        n = len(b)
        require(np.allclose(b["timestamp"].to_numpy(), np.arange(n)/info["fps"], rtol=0, atol=1e-4),
                "Timestamp must be episode-relative")
        tids = np.unique(b["task_index"].to_numpy())
        require(len(tids)==1, "Expected one task per episode")
        tid = int(tids[0])
        if cache:
            tasks = pa.table({"task_index":[tid], "task":[ep["tasks"][0]]})
        else:
            b = b.append_column("subtask_index", source_labels(root, idx, b))
        texts = dict(zip(tasks["task_index"].to_pylist(), tasks["task"].to_pylist()))
        require(tid in texts and texts[tid].strip(), "Missing task text")
        b = b.append_column("index",pa.array(np.arange(frames, frames+n,dtype=np.int64)))
        b = b.replace_schema_metadata({**(b.schema.metadata or {}),b"episode_index":str(old).encode(),
                                     b"source_episode_index":str(old).encode()})
        # Physical files are dense within each chunk. Episode IDs stay source-relative.
        chunk, file = divmod(ordinal,1000)
        data_path = DATA.format(chunk_index=chunk,file_index=file)
        (dest / data_path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(b,dest / data_path,compression="zstd",row_group_size=n)
        refs = dict(episode_index=old, source_episode_index=old, agibot_episode_id=row["agibot_episode_id"])
        entries.append({**ep, **refs, "source_fps":info["fps"]})
        windows.append({**idx, **refs, "data_path":data_path, "row_group":0,
                        "kind":"tcp_next_state_terminal_hold"})
        q = qc.get(old,{})
        reasons = list(row.get("review_reasons", []))
        clock_issue = not cache and not q.get("is_trainable") and any(
            not v["ok"] or v["irregular_pts"] or v["fps"] != info["fps"]
            or not 0 <= v["frame_offset"] <= v["frames"]-n for v in idx["views"])
        if clock_issue:
            reasons.append("video_interval_or_clock_mismatch")
        metadata.append({**refs,"length":n,"tasks":ep["tasks"],"task_index":tid,"task":texts[tid],
                         "dataset_from_index":frames,"dataset_to_index":frames+n,
                         "data/chunk_index":chunk,"data/file_index":file,"data/file_from_offset":0,
                         "meta/episodes/chunk_index":0,"meta/episodes/file_index":0,
                         "source_fps":float(info["fps"]),**video_columns(root,idx,info,n,bool(cache),clock_issue)})
        split = q.get("split") if q.get("is_trainable") and not reasons else None
        mapping.append({**refs,"task_id":task,"source_split":split,"source_data_path":idx["data_path"],
                        "source_row_group":idx["row_group"],"data_path":data_path,
                        "calibration":row["head_profile"]["path"],"length":n})
        reports.append({**refs,"source_qc":q,"review_reasons":reasons,"breaks":row.get("breaks",[]),"calibration_status":row["calibration_status"],
                        "train_ready":row["train_ready"]})
        frames += n
    pq.write_table(tasks,meta/"tasks.parquet")
    if not cache:
        pq.write_table(subtasks,meta/"subtasks.parquet")
    pq.write_table(pa.Table.from_pylist(metadata),meta/"episodes/chunk-000/file-000.parquet")
    jsonl(meta/"episodes.jsonl",entries)
    jsonl(dest/WINDOW, windows)
    jsonl(dest/"episode-qc.jsonl",reports)
    features = {k: info["features"][k] for k in [*b.column_names, *CAMERAS.values()]}
    write(meta/"info.json", dict(codebase_version="v3.0",robot_type="agibot_g1",fps=info["fps"],
          chunks_size=1000,total_episodes=len(records),total_frames=frames,total_tasks=len(tasks),
          data_path=DATA,video_path=info["video_path"],features=features,
          custom=dict(source_task=str(root),layout=INFO["layout"],
                      eef="head optical fixed closed tips, xyz metres and xyzw",
                      action="next measured arm joints (rad) and TCP, terminal hold valid, current gripper command",
                      review_only=any(not r["train_ready"] for r in reports))))
    return mapping


def export(args):
    out, src = args.out.resolve(), args.source.resolve()
    require(not out.exists() and src not in out.parents, "Use a new directory outside standard_v3")
    groups = defaultdict(list)
    for sidecars in args.sidecars:
        info = read(sidecars / "info.json")
        require(info["layout"]==INFO["layout"] and info["version"]=="tcp-tip-v3",
                "Regenerate calibrated 55D sidecars with arm joints")
        with (sidecars / "episodes.jsonl").open() as f:
            for row in map(json.loads, f):
                groups[int(row["task_id"])].append((sidecars / row["eef_path"], row))
    require(groups,"No episodes")
    out.mkdir(parents=True)
    mapping = []
    for task in sorted(groups):
        mapping += export_task(src,out,task,groups[task],args.offline_cache)
    jsonl(out/"episode_mapping.jsonl",mapping)
    stats = args.stats_script.resolve()
    require(stats.is_file(),"Missing Causal-WAM compute_action_stats.py")
    # Respect the original split. Only isolated offline inspection uses all preview rows.
    manifests = defaultdict(list)
    for task in sorted(groups):
        root = str(out/f"task_{task}")
        for split in ("train","validation","review"):
            ids = [m["episode_index"] for m in mapping if m["task_id"]==task
                   and (m["source_split"] or "review")==split]
            if ids:
                manifests[split].append(dict(lerobot_path=root,episodes=ids))
    write(out/"train.json", manifests["train"])
    selection = manifests["review"] if args.offline_cache else manifests["train"]
    require(selection, "No eligible episodes for statistics")
    # Offline review samples must never enter the public training manifest.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        manifest = out/"train.json"
        if args.offline_cache:
            manifest = Path(tmp)/"offline.json"
            write(manifest, selection)
        subprocess.run([sys.executable,str(stats),str(manifest),"--workers",str(args.workers),
                        "--block","32","--episode-window-index",WINDOW],check=True)
    require(all((Path(r["lerobot_path"])/"meta/causal_action_stats.json").is_file()
                for r in selection), "Missing training statistics")
    write(out/"summary.json",dict(tasks=len(groups),episodes=len(mapping),frames=sum(m["length"] for m in mapping),
                                  source=str(src),offline=bool(args.offline_cache),videos_copied=False,
                                  train_ready=all(r["train_ready"] for rows in groups.values() for _,r in rows)))
    print((out/"summary.json").read_text())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sidecars",type=Path,nargs="+",help="55D outputs from preview.py")
    cli.add_argument("--source",type=Path,required=True,help="Parent of task_* directories (canonical_55d takes precedence)")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--stats-script",type=Path,default=DEFAULT_STATS,help="Override bundled compute_action_stats.py")
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--offline-cache",type=Path,help="Local sample metadata, task captions only, no video validation")
    export(cli.parse_args())
