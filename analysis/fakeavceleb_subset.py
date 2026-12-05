"""Builds the FakeAVCeleb subset for the Kaggle run (Exp. 11).

All 500 real clips (A) + a balanced sample of fakes:
  B  RealVideo-FakeAudio (rtvc)                    10 per ethnicity x gender  = 100
  C  wav2lip / faceswap / fsgan                    15 per ethnicity x gender  = 450
  D  wav2lip / faceswap-wav2lip / fsgan-wav2lip    15 per ethnicity x gender  = 450
Within each cell, different source speakers are preferred (one clip per speaker first).
Writes <out>/videos/<category>/<id>.mp4 and <out>/subset.csv.
FakeAVCeleb is used under its evaluation agreement; request access from its authors.
No FakeAVCeleb video is included in this repository.

Usage: python fakeavceleb_subset.py <path to FakeAVCeleb_v1.2/FakeAVCeleb_v1.2> <output folder>
"""
import shutil, sys
from pathlib import Path
import pandas as pd

SRC = Path(sys.argv[1])          # .../FakeAVCeleb_v1.2/FakeAVCeleb_v1.2
OUT = Path(sys.argv[2])
SEED = 1247
PER = {"B": 10, "C": 15, "D": 15}

meta = pd.read_csv(SRC / "meta_data.csv")
meta = meta.rename(columns={"path": "filename", "Unnamed: 9": "folder"})
meta["file"] = [SRC / Path(f).relative_to("FakeAVCeleb") / n for f, n in zip(meta.folder, meta.filename)]
meta = meta[[p.exists() for p in meta.file]]

def spread_sample(g, n):
    # one clip per source speaker first, then fill up
    g = g.sample(frac=1, random_state=SEED)
    g = g.assign(_rank=g.groupby("source").cumcount()).sort_values("_rank", kind="stable")
    return g.head(n).drop(columns="_rank")

parts = [meta[meta.category == "A"]]
for cat, n in PER.items():
    sub = meta[meta.category == cat]
    for _, g in sub.groupby(["method", "race", "gender"]):
        parts.append(spread_sample(g, n))
pick = pd.concat(parts).reset_index(drop=True)
pick["clip_id"] = [f"{c}_{i:04d}" for i, c in enumerate(pick.category)]
pick["video_path"] = "videos/" + pick.category + "/" + pick.clip_id + ".mp4"
pick["label"] = (pick.category != "A").astype(int)

(OUT / "videos").mkdir(parents=True, exist_ok=True)
for r in pick.itertuples():
    dst = OUT / r.video_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(r.file, dst)
cols = ["clip_id", "video_path", "label", "category", "method", "race", "gender", "source", "target1", "filename", "folder"]
pick[cols].to_csv(OUT / "subset.csv", index=False)
print(pick.groupby(["category", "method"]).size().to_string())
print("total", len(pick), "| per ethnicity:", pick.race.value_counts().to_dict())
