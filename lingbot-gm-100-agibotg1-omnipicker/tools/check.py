"""Check converted episodes against the mounted standard_v3 source."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from convert import CONFIG, FIELDS, IDS, VIEWS, WINDOW, index, matrix, require


def check(out):
    summary = json.loads((out/"summary.json").read_text())
    require(summary["robot"] == CONFIG["robot"], "Wrong conversion package")
    train = {Path(r["lerobot_path"]):set(r["episodes"]) for r in json.loads((out/"train.json").read_text())}
    count = frames = trained = 0
    for task in sorted(out.glob("task_*")):
        meta = task/"meta"
        info = json.loads((meta/"info.json").read_text())
        source = Path(info["custom"]["source_task"])
        qc = index(source/"meta/qc_index.jsonl")
        upstream = index(source/WINDOW)
        windows = index(task/WINDOW)
        reports = index(task/"episode-qc.jsonl")
        require((task/"videos").samefile(source/"videos"), "Video root mismatch")
        if task in train and summary["stats"] == "complete":
            require(json.loads((meta/"causal_action_stats.json").read_text()), "Missing stats")
        offset = 0
        for row in pq.read_table(meta/"episodes").to_pylist():
            i, n = row["episode_index"],row["length"]
            ref = qc[i]
            if i in upstream:
                require(windows[i]["window"] == upstream[i]["window"], "Wrong training interval")
            else:
                require(i not in windows, "Unexpected training interval")
            active = i in train.get(task,set())
            require(active == (not reports[i]["review_reasons"]) and (not active or i in upstream),
                    "Unexpected training membership")
            path = info["data_path"].format(chunk_index=row["data/chunk_index"],file_index=row["data/file_index"])
            with pq.ParquetFile(source/ref["data_path"]) as pf:
                original = pf.read_row_group(ref["row_group"],columns=IDS+FIELDS)
                original = original.filter(np.equal(original["episode_index"].to_numpy(),i))
            with pq.ParquetFile(task/path) as pf:
                require(pf.num_row_groups==1, "Unexpected row group count")
                b = pf.read()
            require(len(b)==n and b.select(IDS).equals(original.select(IDS)), "ID/time mismatch")
            np.testing.assert_array_equal(b["index"].to_numpy(),np.arange(offset,offset+n))
            keep = np.r_[0:14,28:30]
            for k in FIELDS:
                dst = matrix(b,k)
                src = matrix(original,k)
                if k.endswith("_unified"):
                    src = np.where(matrix(original,"mask_"+k.split("_")[0]),src,0)
                np.testing.assert_array_equal(dst[:,keep],src[:,keep])
                np.testing.assert_array_equal(dst[:,30:],0)
            for k,a in zip(FIELDS[::2],FIELDS[1::2]):
                x = matrix(b,k)
                expected = np.vstack([x[1:,14:28],x[-1:,14:28]])
                expected[reports[i]["breaks"]] = 0
                np.testing.assert_array_equal(matrix(b,a)[:,14:28],expected)
            for j in (17,24):
                good = matrix(b,"mask_state")[:,j].astype(bool)
                q = matrix(b,"state_unified")[good,j:j+4]
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
            for k,v in zip(VIEWS,ref["views"]):
                prefix = f"videos/{k}/"
                start = row[prefix+"frame_offset"]
                require(start == v["frame_offset"], "Wrong offset")
                with av.open(str(task/v["path"])) as video:
                    stream = video.streams.video[0]
                    video.seek(int(start / info["fps"] / stream.time_base),stream=stream)
                    frame = next(f for f in video.decode(stream)
                                 if round(f.time*info["fps"])>=start)
                    require(round(frame.time*info["fps"])==start and
                            [frame.height,frame.width,3]==info["features"][k]["shape"],"Video mismatch")
            count += 1
            trained += active
            offset += n
        frames += offset
    require((count,frames,trained)==tuple(summary[k] for k in ("episodes","frames","train")), "Totals")
    print(f"OK: {count} episodes, {frames} frames, {trained} train, {3*count} video starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    check(parser.parse_args().out.resolve())
