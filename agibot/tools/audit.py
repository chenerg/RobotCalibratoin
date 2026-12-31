"""Validate the existing local replay samples independently of image registration."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from g1 import chain, invert, joints, mount_optical

def inspect(data):
    summary = []
    for e in json.loads((data/"sample.json").read_text())["entries"]:
        d = data/"data"/e["task"]
        b = pq.read_table(d/"state.parquet")
        st = np.asarray(b["state_unified"].to_pylist())
        raw = np.asarray(b["source.state_unified"].to_pylist())
        body = np.load(d/"supplement.npz")["q"]
        n = e["n"]
        values = joints(st[:, :14], body[:, :2], body[:, 2:])
        pose = json.loads((d/"local_pose_best.json").read_text())["head"]
        mount = mount_optical(pose)
        H = chain("body_link2","head_link2",values,n) @ mount
        B = chain("base_link","head_link2",values,n) @ mount
        res = dict(task=e["task"],ep=e["ep"],frames=n,arms_max_step_rad=float(np.max(np.abs(np.diff(st[:, :14],axis=0)))),
                   v3_source_max_abs_diff=float(abs(st[:,:28]-raw[:,:28]).max()))
        for side,i in (("l",14),("r",21)):
            E = chain("base_link", f"arm_{side}_end_link", values, n)
            Ebody = chain("body_link2", f"arm_{side}_end_link", values, n)
            res[side+"_waist_cancel_max_abs"] = float(np.max(abs(invert(H)@Ebody-invert(B)@E)))
            R = Rotation.from_matrix(E[:,:3,:3])
            for key,quat in (("xyzw",st[:,i+3:i+7]),("wxyz",st[:,[i+4,i+5,i+6,i+3]])):
                err = (R.inv()*Rotation.from_quat(quat)).magnitude()
                res[side+"_"+key+"_max_deg"] = float(np.rad2deg(err.max()))
            err = np.linalg.norm(E[:,:3,3]-st[:,i:i+3],axis=1)*1000
            res[side+"_max_mm"] = float(err.max())
            res[side+"_median_mm"] = float(np.median(err))
        summary.append(res)
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    print(json.dumps(inspect(parser.parse_args().replay),indent=2))
