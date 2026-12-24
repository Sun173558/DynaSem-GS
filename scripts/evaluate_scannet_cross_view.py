"""Recover saved ScanNet labels and evaluate held-out cross-view agreement."""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from mmseg.datasets import ADE20KDataset
from utils.scannet_dataset import ScanNetDataset
from utils.semantic_holdout import read_ground_truth


def packed(colors):
    rgb = np.asarray(colors, dtype=np.int32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def recover(run, dataset, settings):
    with (run / "class_mapping.csv").open() as f:
        shared = {r["class"]: int(r["nyu40id"]) for r in csv.DictReader(f)}
    meta = ADE20KDataset.METAINFO
    mapping = {}
    for color, name in zip(packed(meta["palette"]), meta["classes"]):
        label = shared.get(name, 0)
        if color in mapping and mapping[color] != label:
            mapping[color] = -1
        else:
            mapping[color] = label
    frames = {}
    depth = {}
    w, h = dataset.width, dataset.height
    for fid in dataset.heldout_ids:
        with Image.open(run / f"comparison_{fid:06d}.png") as source:
            if source.size != (4*w, h+28):
                raise ValueError(f"Unexpected comparison size for frame {fid}")
            pixels = np.array(source.convert("RGB"))
        maps = []
        for col in (2, 3):
            colors, inv = np.unique(packed(pixels[28:, col*w:(col+1)*w]), return_inverse=True)
            values = [0 if c == 0 and col == 3 else mapping.get(c, -1) for c in colors]
            if min(values) < 0 or (col == 3 and 0 in colors and mapping.get(0, 0) != 0):
                raise ValueError(f"Ambiguous or unknown palette color in {fid}, panel {col}")
            maps.append(np.asarray(values, dtype=np.uint8)[inv].reshape(h,w))
        gt = read_ground_truth(dataset, fid, settings)
        gt[~np.isin(gt, list(shared.values()))] = 0
        frames[fid] = [gt, *maps]
        with Image.open(dataset.records[fid][1]) as source:
            dep = np.asarray(source, dtype=np.float32)
        depth[fid] = cv2.resize(dep, (w,h), interpolation=cv2.INTER_NEAREST) / dataset.depth_scale

    with (run / "per_class_iou.csv").open() as f:
        saved = list(csv.DictReader(f))
    gt, direct, rendered = np.concatenate(list(frames.values()), axis=1)
    valid = gt > 0
    for name, pred in zip(("2D Mask2Former", "3D semantic render"), (direct, rendered)):
        for row in saved:
            if row["method"] != name or not row["iou_pct"]:
                continue
            label = shared[row["class"]]
            target = gt[valid] == label
            predicted = pred[valid] == label
            iou = 100 * np.sum(target & predicted) / np.sum(target | predicted)
            if not np.isclose(iou, float(row["iou_pct"]), atol=1e-8):
                raise ValueError(f"Recovered IoU differs for {name}: {row['class']}")
    return frames, depth


def correspond(a, b, transform, k, tolerance=0.05):
    y, x = np.nonzero(np.isfinite(a) & (a > 0))
    z = a[y,x]
    pts = np.linalg.solve(k, np.stack((x,y,np.ones_like(x)))) * z
    pts = transform[:3,:3] @ pts + transform[:3,3,None]
    keep = pts[2] > 0
    uv = np.rint((k @ pts[:,keep])[:2] / pts[2,keep]).astype(int)
    xb,yb = uv
    idx = np.flatnonzero(keep)
    inside = (xb>=0)&(xb<b.shape[1])&(yb>=0)&(yb<b.shape[0])
    xb,yb,idx = xb[inside],yb[inside],idx[inside]
    observed = b[yb,xb]
    visible = (observed>0) & (np.abs(observed-pts[2,idx])<=tolerance)
    return (y[idx[visible]],x[idx[visible]]),(yb[visible],xb[visible])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Existing semantic_eval directory")
    args = parser.parse_args()
    settings = yaml.safe_load((args.run.parent/"config.yml").read_text())["Dataset"]
    dataset = ScanNetDataset({"Dataset":settings})
    frames, depth = recover(args.run, dataset, settings)
    out = args.run / "cross_view"
    out.mkdir(exist_ok=True)
    k = np.array([[dataset.fx,0,dataset.cx],[0,dataset.fy,dataset.cy],[0,0,1]])
    rows = []
    with (out/"heldout_frame_ids.txt").open("w") as f:
        for fid in frames:
            f.write(f"{fid}\n")
            np.savez_compressed(out/f"frame_{fid:06d}.npz",gt=frames[fid][0],
                direct=frames[fid][1],rendered=frames[fid][2],depth=depth[fid],
                world_to_camera=dataset.records[fid][2],intrinsics=k)
    for a,b in permutations(frames,2):
        transform=dataset.records[b][2] @ np.linalg.inv(dataset.records[a][2])
        ia,ib=correspond(depth[a],depth[b],transform,k)
        if len(ia[0]) < 1000:
            continue
        counts=[]
        both=[]
        equal=[]
        for j in (1,2):
            pa,pb=frames[a][j][ia],frames[b][j][ib]
            both.append((pa>0)&(pb>0))
            equal.append(pa==pb)
            counts.extend((int(both[-1].sum()),int((both[-1]&equal[-1]).sum())))
        common=both[0]&both[1]
        rows.append([a,b,len(ia[0]),*counts,int(common.sum()),
                     int((common&equal[0]).sum()),int((common&equal[1]).sum())])
    if not rows:
        raise ValueError("No qualifying view pairs")
    with (out/"pair_counts.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(("source","target","matched","valid_2d","agree_2d","valid_3d","agree_3d","common","common_agree_2d","common_agree_3d"))
        writer.writerows(rows)
    n,d2,a2,d3,a3,c,c2,c3=np.sum(np.array(rows)[:,2:],axis=0)
    print("Held-out IDs:", list(frames))
    print(f"Directed pairs: {len(rows)}, matched: {n}, common: {c}")
    print(f"2D: agreement={100*a2/d2:.4f}% coverage={100*d2/n:.4f}% common agreement={100*c2/c:.4f}%")
    print(f"3D: agreement={100*a3/d3:.4f}% coverage={100*d3/n:.4f}% common agreement={100*c3/c:.4f}%")

if __name__=="__main__":
    main()
