"""Exploratory analysis: data quality, 56 descriptors, AUC of each descriptor, classification by family.

    python 01_eda.py --data <path>/data
Outputs (results/): inventory.csv, eda_descriptors.csv, auc_single.csv, family_classification.csv
"""
import argparse, os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import index_dataset
from src.features import eda_from_file

FAMILIES = {"col": "Colour", "sp": "Texture", "fq": "Frequency", "cmp": "Compression"}


def header(path):
    with Image.open(path) as im:
        return im.format, im.mode, f"{im.size[0]}x{im.size[1]}"


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = index_dataset(a.data)

    # 1. quality: real format (file header, not extension), channels, size, and real/fake pairing
    df[["format", "mode", "size"]] = pd.DataFrame([header(p) for p in df.path], index=df.index)
    df["ext"] = df.file.str.rsplit(".", n=1).str[-1]
    inv = df.groupby(["group", "ext", "format", "mode", "size"]).size().rename("n").reset_index()
    inv.to_csv(os.path.join(a.out, "inventory.csv"), index=False); print(inv.to_string(index=False))
    tiles = {g: set(df.tile[df.group == g]) for g in ("real_tacoma", "fake_seattle", "fake_beijing")}
    print("every fake has its real Tacoma tile:", tiles["real_tacoma"] == tiles["fake_seattle"] == tiles["fake_beijing"])

    # 2. 56 descriptors
    F = pd.DataFrame(Parallel(n_jobs=a.jobs, batch_size=32)(delayed(eda_from_file)(p) for p in df.path))
    F = F.replace([np.inf, -np.inf], np.nan).fillna(F.median())
    pd.concat([df[["group", "is_fake", "city", "file"]], F], axis=1).to_csv(os.path.join(a.out, "eda_descriptors.csv"), index=False)
    y = df.is_fake.values

    # 2a. AUC of each descriptor on its raw values (all real vs all generated; direction-free)
    auc = [dict(descriptor=c, family=FAMILIES[c.split("_")[0]], auc=max(s, 1 - s))
           for c in F for s in [roc_auc_score(y, F[c])]]
    auc = pd.DataFrame(auc).sort_values("auc", ascending=False)
    auc.to_csv(os.path.join(a.out, "auc_single.csv"), index=False)
    print(auc.groupby("family").head(1).to_string(index=False))

    # 2b. LR and GB per family, cross-validation grouped by location (a real tile and its fakes stay together)
    groups = np.where(df.city == "Tacoma", df.tile, df.group + df.tile)
    rows = []
    for pre, fam in FAMILIES.items():
        X = F[[c for c in F if c.startswith(pre + "_")]].values
        for name, m in (("LR", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                        ("GB", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42))):
            p = cross_val_predict(m, X, y, cv=GroupKFold(5), groups=groups, method="predict_proba", n_jobs=a.jobs)[:, 1]
            rows.append(dict(family=fam, n_descriptors=X.shape[1], model=name, auc=roc_auc_score(y, p)))
    rows = pd.DataFrame(rows); rows.to_csv(os.path.join(a.out, "family_classification.csv"), index=False)
    print(rows.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=-1)
    main(ap.parse_args())
