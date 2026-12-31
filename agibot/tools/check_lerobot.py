"""Read actual Causal-WAM frame windows. Run in a CPU environment with the requested branch."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from unified55 import INFO
from export_lerobot import CAMERAS, WINDOW
from veomni.data.causal_cosmos3.datasets.dataset import ActionDataset
from veomni.data.causal_cosmos3.datasets.frame_dataset import ActionFrameDataset, FrameCandidateConfig
from veomni.data.causal_cosmos3.readers.lerobot import ActionColumns
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor


def verify(path, video):
    torch.set_num_threads(1)
    records = json.loads(Path(path).read_text())
    assert records, "Empty training manifest"
    columns = ActionColumns()
    candidates = dict(mode="frame_anchor")
    samples = episodes = decoded = blocks = 0
    for r in records:
        # The reader resolves the dataset root, including mount aliases such as /mnt/sfs.
        root = Path(r["lerobot_path"]).resolve()
        info = json.loads((root/"meta/info.json").read_text())
        layout = info.get("custom", {}).get("layout")
        if layout == "yam-tcp-55d-v1":
            active = np.r_[0:6, 7:13, 14:30]
        else:
            active = np.arange(0 if layout == INFO["layout"] else 14, 30)
        processor = ActionProcessor(str(root/"meta/causal_action_stats.json"))
        ds = ActionFrameDataset(root,source=root.name,processor=processor,
                columns=columns,candidates=FrameCandidateConfig(**candidates),
                cameras=CAMERAS,viewpoint="concat_view",resolution="256",
                episode_window_index=WINDOW,episodes=r["episodes"],
                video=video,tokenize=lambda text:list(text.encode("utf-8")),decode_threads=1)
        index = {x["episode_index"]:x for x in map(json.loads,(root/WINDOW).open())}
        legacy = ActionDataset(root,source=root.name,processor=processor,
                columns=columns,cameras=CAMERAS,viewpoint="concat_view",
                episodes=r["episodes"],video=False,tokenize=lambda text:list(text.encode("utf-8")))
        assert torch.isfinite(legacy.make_sample(0, mode="policy")["action"]).all()
        expected = {ep for ep in r["episodes"] if
                    index[ep]["window"][1]-index[ep]["window"][0] > ds.geometry.actions_per_block}
        assert set(ds.episodes["episode_index"][ds.episode_rows]) == expected
        for slot, row in enumerate(ds.episode_rows):
            ep = int(ds.episodes["episode_index"][row])
            entry = index[ep]
            chunk = int(ds.episodes["data/chunk_index"][row])
            file = int(ds.episodes["data/file_index"][row])
            assert entry["data_path"] == f"data/chunk-{chunk:03d}/file-{file:06d}.parquet"
            assert ep == entry["source_episode_index"]
            lo,hi = entry["window"]
            a,b = map(int,ds.cumulative[slot:slot+2])
            assert b-a==hi-lo and ds.episodes["data/file_from_offset"][row]==0
            data = pq.read_table(root/entry["data_path"])
            assert np.all(data["episode_index"].to_numpy()==ep)
            for j in sorted({a,(a+b)//2,b-1}):
                raw = ds.read_sample(j,video=False)
                w=raw["window"]
                assert w.episode==ep and w.anchor==lo+j-a and w.window_stop==hi
                assert raw["caption"].strip() and all(raw["camera_presence"])
                assert raw["state"].shape[1]==raw["action"].shape[1]==55
                for key in ("state","action"):
                    values=data[key+"_unified"].combine_chunks().flatten().to_numpy().reshape(-1,55)
                    first=w.anchor-w.past
                    assert np.array_equal(values[first:first+len(raw[key])],raw[key].numpy())
                    assert np.array_equal(np.flatnonzero(raw[key+"_mask"].numpy()),active)
                for cam,vp,offset in zip(w.cameras,w.video_paths,w.video_offsets,strict=True):
                    view=next(v for v in entry["views"] if v["path"].split("/")[1]==cam.key)
                    assert Path(vp)==root/view["path"] and abs(offset*w.fps-view["frame_offset"])<1e-6
                result = processor(raw,ds.geometry)
                assert torch.isfinite(result["action"]).all() and torch.isfinite(result["states"]).all()
                blocks+=len(result["states"])
                samples+=1
            prepared=ds.make_sample((a+b)//2)
            assert prepared["prompt"] and len(prepared["text_token_ids"])>0
            if video:
                frames=prepared["video"]
                assert frames.shape[0]==3 and frames.shape[1]>1
                for cam in w.cameras:
                    pixels=frames[:,:,cam.top:cam.top+cam.height,cam.left:cam.left+cam.width]
                    assert pixels.max()>0
                decoded+=1
            episodes+=1
    print(json.dumps(dict(tasks=len(records),episodes=episodes,windows=samples,blocks=blocks,
                          decoded_three_view_samples=decoded,passed=True)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--no-video",action="store_true")
    args=parser.parse_args()
    verify(args.manifest,not args.no_video)
