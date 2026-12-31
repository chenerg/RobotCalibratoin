"""Sync RoboTwin LeRobot v3 metadata after manually renaming video directories."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

CAMERAS = {"cam_high": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
PREFIX = "observation.images."
CAMERA_KEYS = {PREFIX + old: PREFIX + new for old, new in CAMERAS.items()}


def renamed(keys, mapping):
    names = [mapping.get(k, k) for k in keys]
    if len(set(names)) != len(names):
        raise ValueError("Camera rename would create duplicate keys")
    return names


def migrate(root, apply=False):
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    stats = json.loads((meta / "stats.json").read_text())
    mapping = CAMERA_KEYS
    for target in mapping.values():
        folder = root / "videos" / target
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected video directory: {folder}")

    files = sorted((meta / "episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(meta / "episodes")
    changes = {}
    for path, obj, fields in [(meta / "stats.json", stats, stats),
                              (meta / "info.json", info, info["features"])]:
        keys = renamed(fields, mapping)
        if not set(mapping.values()).issubset(keys):
            raise ValueError(f"{path}: missing camera keys")
        if keys != list(fields):
            updated = dict(zip(keys, fields.values()))
            fields.clear()
            fields.update(updated)
            changes[path] = obj

    for path in files:
        columns = pq.read_schema(path).names
        new = []
        for col in columns:
            parts = col.split("/")
            if len(parts) >= 3 and parts[0] in ("videos", "stats"):
                parts[1] = mapping.get(parts[1], parts[1])
            new.append("/".join(parts))
        if len(set(new)) != len(new):
            raise ValueError(f"{path}: duplicate columns after rename")
        for key in set(mapping.values()):
            if f"videos/{key}/file_index" not in new:
                raise ValueError(f"{path}: missing video index for {key}")
        if new != columns:
            changes[path] = new

    print(root, "apply" if apply else "preview", len(changes), "files", sorted(set(mapping.values())))
    if not apply or not changes:
        return

    # Keep backups outside meta/episodes so readers never load duplicate rows.
    backup = root / ".camera-backup"
    with TemporaryDirectory(dir=root) as tmp:
        for path, value in changes.items():
            rel = path.relative_to(root)
            dest = Path(tmp) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".json":
                dest.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            else:
                table = pq.ParquetFile(path).read()
                result = table.rename_columns(value).replace_schema_metadata(table.schema.metadata)
                pq.write_table(result, dest, compression="zstd")
                if not pq.ParquetFile(dest).read().equals(result):
                    raise ValueError(f"{path}: Parquet verification failed")
        backup.mkdir()
        for path in changes:
            saved = backup / path.relative_to(root)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
        for path in changes:
            (Path(tmp) / path.relative_to(root)).replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One dataset or a directory of tasks")
    parser.add_argument("--apply", action="store_true", help="Back up and write changes")
    args = parser.parse_args()
    datasets = [args.root] if (args.root / "meta/info.json").is_file() else sorted(
        p.parent.parent for pattern in ("*/meta/info.json", "*/*/meta/info.json")
        for p in args.root.glob(pattern) if ".camera-backup" not in p.parts)
    if not datasets:
        parser.error("No datasets found")
    for dataset in datasets:
        migrate(dataset, args.apply)
