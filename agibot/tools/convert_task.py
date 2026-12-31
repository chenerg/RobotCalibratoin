"""Convert one, several or all strictly matched standard_v3 tasks to calibrated LeRobot roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import multiprocessing
import os
import subprocess
import sys
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from export_lerobot import WINDOW, check, export_task, indexed, jsonl, matrix, read, require, task_root, write
from joint_cache import fingerprint, trajectories
from g1 import ROOT, TCP, URDF, head_tcp
from unified55 import INFO, pack

sys.path.append(str(ROOT.parent))
from conversion_progress import Progress


def init_worker(counts):
    global worker_counts
    worker_counts = counts


def convert(args, stage):
    task = args.task
    src = task_root(args.source, task)
    profiles = pq.read_table(args.profiles, filters=[("task_id", "=", task)]).to_pylist()
    records = {r["episode_index"]: r for r in profiles}
    require(len(records) == len(profiles) > 0, "Missing or duplicate profiles")
    actual = {i: (r["agibot_episode_id"], r["frames"], r["path"], r["action_sha256"])
              for i, r in records.items()}
    require(actual == args.expected, f"Strict profile mismatch for task_{task}")
    eps = indexed(src / "meta/episodes.jsonl", set(records))
    indices = indexed(src / WINDOW, set(records))
    heads, details, joints = trajectories(args, records, indices)
    cols = ["frame_index", "episode_index", "timestamp", "task_index", "state_unified",
            "mask_state", "source.state_unified", "action_unified", "mask_action"]
    rows, total = [], 0
    for i in sorted(records):
        rec, idx = records[i], indices[i]
        require(rec["numeric_ok"] and rec["wrist_side_ok"] and rec["path"] ==
                f"AgibotWorld/param/{task}/{rec['agibot_episode_id']}/optimize/", f"Bad profile {i}")
        require(idx["source_episode_id"] == i, f"Source ID mismatch {i}")
        with pq.ParquetFile(src / idx["data_path"]) as pf:
            b = pf.read_row_group(idx["row_group"], columns=cols)
        b = b.filter(pc.equal(b["episode_index"], i))
        n = len(b)
        require(n == rec["frames"] and n == eps[i]["length"], f"Source length {i}")
        st = matrix(b, "state_unified")
        raw = matrix(b, "source.state_unified")
        mask = matrix(b, "mask_state")
        require(np.all(mask[:, :14] == 1) and np.all(mask[:, 28:30] == 1)
                and np.array_equal(st[:, :14], raw[:, :14]), f"Missing or changed input {i}")
        tcp = head_tcp(st[:, :14].astype(float), heads[i].astype(float),
                       dict(p=rec["p_m"], q=rec["q_wxyz"]))
        audit = details.get(i, {"breaks": [], "reasons": []})
        if details:
            require(audit["fingerprint"] == fingerprint(raw),
                    f"Cached joints no longer match source episode {i}")
        pairs = np.ones(n-1, dtype=bool)
        pairs[audit["breaks"]] = False
        values, counts = pack(b, {"idx": idx}, tcp, st[:,28:30], pair_ok=pairs)
        data = pa.table(values).replace_schema_metadata(dict(
            frame="head_optical", axes="right down forward", transform="T_head_optical_from_tcp",
            task_id=str(task), episode_index=str(i), agibot_episode_id=str(rec["agibot_episode_id"]),
            pose="x_m y_m z_m qx qy qz qw", tcp=json.dumps(TCP), layout=INFO["layout"],
            action_pose=INFO["action_pose"], opening=INFO["opening"],
            command_source=counts["gripper_action_source"], status="review_only"))
        row = dict(task_id=task, episode_index=i, frames=n, eef_path=f"ep_{i:06d}.parquet",
                   agibot_episode_id=rec["agibot_episode_id"], source_index=idx, head_profile=rec,
                   calibration_status="pending_visual_review",
                   train_ready=False, breaks=audit["breaks"], review_reasons=audit["reasons"], **counts)
        check(data, row, eps[i], idx)
        pq.write_table(data, stage / row["eef_path"], compression="zstd")
        total += n
        rows.append(row)
        worker_counts.add(episodes=1, frames=n)
    mapping = export_task(args.source, stage, task, [(stage/r["eef_path"], r) for r in rows], None)
    jsonl(stage / f"task_{task}/meta/episode_mapping.jsonl", mapping)
    write(stage / f"task_{task}/meta/tcp_conversion.json", dict(
        **INFO, tcp=TCP, urdf_sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(),
        head_source="matched observation.states.head.position", calibration="DreamTrue local_pose_best",
        profiles_sha256=hashlib.sha256(args.profiles.read_bytes()).hexdigest(),
        joints_sha256=hashlib.sha256(joints.read_bytes()).hexdigest(),
        episodes=len(rows), frames=total,
        **{key:sum(r[key] for r in rows) for key in ("valid_eef_pairs","valid_eef_actions","window_eef_pairs")}))
    return mapping


def run_task(args):
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    task = args.task
    dest = args.out/f"task_{task}"
    meta = dest/"meta"
    if dest.exists():
        require(not dest.is_symlink() and (meta/"tcp_conversion.json").is_file(), f"Unknown output {dest}")
        source_task = task_root(args.source, task)
        require(read(meta/"info.json")["custom"]["source_task"] == str(source_task),
                f"Source layout changed for task_{task}. Use a new --out directory.")
        # A process interrupted after installation can resume just the statistics step.
        mapping = list(map(json.loads, (meta/"episode_mapping.jsonl").read_text().splitlines()))
        require({r["episode_index"]: r["agibot_episode_id"] for r in mapping} ==
                {i: row[0] for i, row in args.expected.items()} and
                all((dest/r["data_path"]).is_file() for r in mapping), f"Incomplete {dest}")
        worker_counts.add(episodes=len(mapping), frames=sum(r[1] for r in args.expected.values()), reused=True)
        if (meta/"complete.json").is_file():
            require(not any(r["source_split"] == "train" for r in mapping)
                    or (meta/"causal_action_stats.json").is_file(), f"Missing statistics in {dest}")
            return "reused"
    else:
        with tempfile.TemporaryDirectory(dir=args.out, prefix=f".build_{task}_") as tmp:
            stage = Path(tmp)
            mapping = convert(args, stage)
            (stage/dest.name).rename(dest)
    train = [r["episode_index"] for r in mapping if r["source_split"] == "train"]
    if train:
        # Use the installed location. The branch's statistics signature includes absolute paths.
        with tempfile.TemporaryDirectory(dir=meta) as temp:
            manifest = Path(temp)/"train.json"
            write(manifest, [dict(lerobot_path=str(dest), episodes=train)])
            worker_counts.add(stats=1)
            try:
                subprocess.run([sys.executable, str(args.stats_script), str(manifest), "--workers", "1",
                                "--block", "32", "--episode-window-index", WINDOW], check=True)
            finally:
                worker_counts.add(stats=-1)
        require((meta/"causal_action_stats.json").is_file(), f"No statistics in {dest}")
    write(meta/"complete.json", dict(task=task, episodes=len(mapping)))
    return "converted"


def publish(out, source, failed):
    """Only the parent publishes manifests. Retain completed tasks from previous runs."""
    groups = {key: [] for key in ("train", "validation", "review")}
    roots = sorted(p.parent.parent for p in out.glob("task_*/meta/complete.json"))
    frames = episodes = 0
    with tempfile.TemporaryDirectory(dir=out, prefix=".publish_") as tmp:
        stage = Path(tmp)
        with (stage/"episode_mapping.jsonl").open("w") as dst:
            for root in roots:
                if root.name in failed:
                    continue
                splits = {k: [] for k in groups}
                with (root/"meta/episode_mapping.jsonl").open() as f:
                    for line in f:
                        row = json.loads(line)
                        splits[row["source_split"] or "review"].append(row["episode_index"])
                        episodes += 1
                        frames += row["length"]
                        dst.write(line)
                for key, ids in splits.items():
                    if ids:
                        groups[key].append(dict(lerobot_path=str(root), episodes=ids))
        write(stage/"train.json", groups["train"])
        summary = dict(tasks=sum(r.name not in failed for r in roots), episodes=episodes, frames=frames,
                       source=str(source), offline=False, videos_copied=False, train_ready=False,
                       splits={k: sum(len(r["episodes"]) for r in v) for k, v in groups.items()})
        write(stage/"summary.json", summary)
        write(stage/"failures.json", failed)
        for path in stage.iterdir():
            os.replace(path, out/path.name)
    print(json.dumps(summary), flush=True)


def plan(args):
    tasks = {}
    with args.strict.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            task, i = int(r["task_id"]), int(r["standard_episode_index"])
            if args.tasks and task not in args.tasks:
                continue
            records = tasks.setdefault(task, {})
            require(i not in records and r["dreamtrue_match"] == "1", f"Invalid strict row {task}/{i}")
            records[i] = (int(r["agibot_episode_id"]), int(r["standard_frames"]),
                          r["dreamtrue_directory"], r["action_sha256"])
    missing = set(args.tasks or []) - tasks.keys()
    require(tasks and not missing, f"No strict matches for {sorted(missing)}")
    if args.expect is not None or args.joints:
        require(len(tasks) == 1, "--expect and --joints are single-task options")
    if args.expect is not None:
        require(args.expect == len(next(iter(tasks.values()))), "Unexpected strict match count")
    counts = {t: sum(r[1] for r in rows.values()) for t, rows in tasks.items()}
    print(f"{len(tasks)} tasks, {sum(map(len, tasks.values()))} episodes, {sum(counts.values())} frames, "
          f"{min(len(tasks), args.workers)} workers", flush=True)
    for t in sorted(tasks, key=lambda t: -counts[t]):
        if args.dry_run:
            print(f"task_{t}: {len(tasks[t])} episodes, {counts[t]} frames")
        yield argparse.Namespace(**vars(args), task=t, expected=tasks[t],
                                 legacy_cache=None if args.joints or not args.legacy else
                                 ROOT.parents[1]/f"work/camera_motion/q/{t}.npz")


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=ROOT/"conversion.yaml")
    which = cli.add_mutually_exclusive_group(required=True)
    which.add_argument("--task", "--tasks", dest="tasks", type=int, nargs="+", action="extend")
    which.add_argument("--all", "--all-tasks", action="store_true", help="All tasks in strict.csv")
    cli.add_argument("--dry-run", action="store_true", help="List counts only, no downloads or writes")
    cli.add_argument("--workers", type=int, help="Maximum simultaneous tasks")
    cli.add_argument("--expect", type=int, help="Extra assertion for one task")
    cli.add_argument("--joint-source", help="Amap LeRobot directory or rclone remote")
    cli.add_argument("--source", type=Path, help="Parent of task_* directories (canonical_55d takes precedence)")
    for key in ("out", "strict", "profiles", "joints", "cache-dir", "stats-script"):
        cli.add_argument("--"+key, type=Path)
    args = cli.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    args.legacy = args.cache_dir is None and args.config == ROOT/"conversion.yaml"
    for k in ("source", "strict", "profiles", "cache_dir", "stats_script", "out", "joints"):
        path = getattr(args, k)
        if not path and cfg.get(k):
            path = args.config.parent/cfg[k]
        if path:
            setattr(args, k, path.expanduser().resolve())
    base = Path.cwd() if args.joint_source else args.config.parent
    args.joint_source = args.joint_source or cfg["joint_source"]
    if ":" not in args.joint_source:
        args.joint_source = str((base/args.joint_source).resolve())
    if args.joints:
        require(args.joints.suffix == ".npz", "--joints expects an NPZ file")
    if args.workers is None:
        args.workers = cfg["workers"]
    require(args.workers > 0, "workers must be positive")
    return args


def stats_script(args):
    explicit = args.stats_script or os.environ.get("AGIBOT_STATS_SCRIPT")
    script = "scripts/causal_cosmos3/stats_scripts/compute_action_stats.py"
    if explicit:
        candidates = [Path(explicit)]
    elif os.environ.get("CAUSAL_WAM_ROOT"):
        candidates = [Path(os.environ["CAUSAL_WAM_ROOT"])/script]
    else:
        candidates = [ROOT.parents[1]/"Causal-WAM-Veomni"/script,
                      ROOT.parents[1]/"work/loader_test/compute_action_stats.py"]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("Set CAUSAL_WAM_ROOT or --stats-script to the requested Causal-WAM branch")


def main():
    args = options()
    jobs = list(plan(args))
    if args.dry_run:
        return
    require(args.out and args.source.is_dir(), "Provide --out and a valid --source")
    for path in (args.out, args.joints or args.cache_dir):
        require(path != args.source and args.source not in path.parents, "Keep outputs outside standard_v3")
    stats = stats_script(args)
    identity = dict(source=str(args.source), output=str(args.out), layout=INFO["layout"],
                    tcp=TCP["convention"], joint_source=args.joint_source,
                    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (args.profiles, args.strict, URDF, ROOT/"assets/g1/tcp_frame.json", stats)})
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    marker = out/".agibot_batch.json"
    if not marker.exists():
        require(not any(p.name != ".convert.lock" for p in out.iterdir()),
                "Use a new output directory, existing datasets are not overwritten")
    with (out/".convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not marker.exists():
            write(marker, identity)
        require(read(marker) == identity, "Conversion inputs changed. Use a separate output directory")
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        failed = read(out/"failures.json") if (out/"failures.json").exists() else {}
        ctx = multiprocessing.get_context("spawn")
        workers = min(args.workers, len(jobs))
        episodes = sum(len(job.expected) for job in jobs)
        frames = sum(row[1] for job in jobs for row in job.expected.values())
        with Progress("AgiBot", workers, len(jobs), episodes, frames, context=ctx) as progress:
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                     initializer=init_worker, initargs=(progress.counts,)) as pool:
                futures = {}
                for job in jobs:
                    job.stats_script = stats
                    futures[pool.submit(run_task, job)] = f"task_{job.task}"
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        print(task, future.result(), flush=True)
                        progress.counts.add(tasks=1)
                        failed.pop(task, None)
                    except Exception as exc:
                        progress.counts.add(failed=1)
                        failed[task] = f"{type(exc).__name__}: {exc}"
                        print(task, failed[task], file=sys.stderr, flush=True)
            progress.report("publishing")
            publish(out, args.source, failed)
            errors = failed.keys() & set(futures.values())
            if errors:
                raise SystemExit(f"{len(errors)} failed tasks. See {out}/failures.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
