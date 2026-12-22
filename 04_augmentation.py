"""Preliminary test: does training with perturbed images improve robustness? (RL+AE model, repeat 0)

Same partitions and autoencoder hyperparameters as 03_detector.py. Two training sets:
  clean      - original images only
  augmented  - original images + the 12 perturbations brought back to 256 x 256
tau = P95 of the validation reals (pooled over the same perturbations). Every perturbation of the test
images is scored at that tau.

    python 04_augmentation.py      (run 03_detector.py first)
Output: results/augmentation.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data import spatial_blocks
from src.features import PERTURBATIONS, RESIZED
from src.model import ae_log_error, fit_lr, quantile_normaliser, recon_error

SETS = {"clean": ["clean"], "augmented": ["clean"] + RESIZED}


def main(a):
    d = np.load(os.path.join(a.out, "spectral.npz"), allow_pickle=True)
    F, y, grp = d["F"], d["is_fake"].astype(int), d["group"]
    blk = spatial_blocks(pd.DataFrame(dict(city=d["city"], tile=d["tile"])))
    strat = pd.factorize(grp)[0]; P = {p: k for k, p in enumerate(PERTURBATIONS)}
    params = {(x["r"], x["f"]): x["params"] for x in json.load(open(os.path.join(a.out, "detector_folds.json")))}
    stack = lambda idx, ps: (np.concatenate([F[P[q]][idx] for q in ps]), np.tile(idx, len(ps)))

    res = {s: {pn: [] for pn in PERTURBATIONS} for s in SETS}
    for f, (T, S) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100).split(F[0], strat, blk)):
        Fi, Vi = next(StratifiedGroupKFold(5, shuffle=True, random_state=1000 + f).split(T, strat[T], blk[T]))
        Tf, V = T[Fi], T[Vi]; Vr = V[y[V] == 0]; p = params[(0, f)]
        for sn, ps in SETS.items():
            norm = quantile_normaliser(stack(T, ps)[0])
            Xf, iF = stack(Tf, ps); Zf = norm(Xf); yf = y[iF]; ri = np.where(yf == 0)[0]
            epochs = max(15, round(a.epochs / len(ps)))               # same number of optimiser steps
            Ef, ae = ae_log_error(p, Zf, ri, blk[iF[ri]], epochs)
            model = fit_lr(np.c_[Zf, Ef], yf)
            score = lambda Z: model(np.c_[Z, np.log(recon_error(ae, Z) + 1e-9)])
            tau = float(np.percentile(score(norm(stack(Vr, ps)[0])), 95))
            for pn in PERTURBATIONS:
                s, ys = score(norm(F[P[pn]][S])), y[S]
                res[sn][pn].append(dict(auc=roc_auc_score(ys, s), tpr=float((s[ys == 1] > tau).mean()),
                                        fpr=float((s[ys == 0] > tau).mean())))
            print(f"fold {f} {sn:9s} resize0.5 AUC={res[sn]['resize0.5'][-1]['auc']:.3f} "
                  f"FPR={res[sn]['resize0.5'][-1]['fpr']:.3f}", flush=True)

    summ = {s: {pn: {k: float(np.mean([x[k] for x in v])) for k in ("auc", "tpr", "fpr")} for pn, v in d1.items()}
            for s, d1 in res.items()}
    json.dump(summ, open(os.path.join(a.out, "augmentation.json"), "w"), indent=1)
    print("\nRL+AE  AUC / FPR   clean training -> augmented training")
    for pn in PERTURBATIONS:
        c, g = summ["clean"][pn], summ["augmented"][pn]
        print(f"  {pn:15s} {c['auc']:.3f} / {100 * c['fpr']:4.1f}  ->  {g['auc']:.3f} / {100 * g['fpr']:4.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results"); ap.add_argument("--epochs", type=int, default=150)
    main(ap.parse_args())
