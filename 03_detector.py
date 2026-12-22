"""Detector (autoencoder error + gradient boosting) and comparison with the other configurations.

Validation: StratifiedGroupKFold(5) on spatial blocks of 4 x 4 tiles, 2 repeats (10 partitions). Inside each
training partition, 20 % of the blocks are held out as validation: the quantile normaliser is fitted on the
training partition, Optuna + autoencoder + classifiers on the rest, and the threshold tau = P95 of the scores
of the validation reals (target FPR 5 %). Test metrics are computed at that fixed tau.

Configurations: LB (Nyquist peak alone), AE (reconstruction error alone), RL, RL+AE, GB, GB+AE.
Scenarios: 1 = both generated styles; S->B (train Seattle style, test Beijing style); B->S (the reverse).
Also: Nadeau-Bengio tests, selected hyperparameters, permutation importance and the 14 perturbations
(detector GB+AE of scenario 1, trained on clean images only).

    python 03_detector.py
Outputs (results/): detector_folds.json, detector_summary.json
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data import spatial_blocks
from src.features import PERTURBATIONS, SPEC17
from src.model import ae_log_error, fit_gb, fit_lr, nb_ttest, quantile_normaliser, recon_error, tune_ae

STYLES = ("fake_seattle", "fake_beijing")
SCENARIOS = {"1": (STYLES, STYLES), "S->B": (STYLES[:1], STYLES[1:]), "B->S": (STYLES[1:], STYLES[:1])}
CONFIGS = ["LB", "AE", "RL", "RL+AE", "GB", "GB+AE"]
TESTS = [("GB", "RL"), ("GB+AE", "GB"), ("RL+AE", "RL")]


def main(a):
    d = np.load(os.path.join(a.out, "spectral.npz"), allow_pickle=True)
    F, y, grp = d["F"], d["is_fake"].astype(int), d["group"]
    blk = spatial_blocks(pd.DataFrame(dict(city=d["city"], tile=d["tile"])))
    strat = pd.factorize(grp)[0]; X = F[0]; ny = SPEC17.index("fq_nyquist_peak")

    def metrics(s, idx, tau):
        yy, g = y[idx], grp[idx]
        return dict(auc=roc_auc_score(yy, s), tpr=float((s[yy == 1] > tau).mean()), fpr=float((s[yy == 0] > tau).mean()),
                    fpr_group={k: float((s[g == k] > tau).mean()) for k in np.unique(g[yy == 0])})

    folds, t0 = [], time.time()
    for r in range(a.repeats):
        for f, (T, S) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(X, strat, blk)):
            Fi, Vi = next(StratifiedGroupKFold(5, shuffle=True, random_state=1000 + 10 * r + f).split(T, strat[T], blk[T]))
            Tf, V = T[Fi], T[Vi]; Vr = V[y[V] == 0]
            norm = quantile_normaliser(X[T]); Z = norm(X)
            rf = Tf[y[Tf] == 0]                                       # autoencoder: real images only
            p = tune_ae(Z[rf], a.trials, a.epochs_opt, seed=42 + 10 * r + f)
            E, ae = ae_log_error(p, Z, rf, blk[rf], a.epochs)
            ZE = np.c_[Z, E]                                          # 17 descriptors + ln(error)
            tau = lambda s: float(np.percentile(s[Vr], 95))
            rec = dict(r=r, f=f, params=p, scenarios={}, perturbations={})

            for sc, (train_styles, test_styles) in SCENARIOS.items():
                fit = Tf[(y[Tf] == 0) | np.isin(grp[Tf], train_styles)]
                ev = S[(y[S] == 0) | np.isin(grp[S], test_styles)]
                gb_ae, model = fit_gb(ZE[fit], y[fit], return_model=True)
                s = {"LB": X[:, ny], "AE": E, "RL": fit_lr(Z[fit], y[fit])(Z), "RL+AE": fit_lr(ZE[fit], y[fit])(ZE),
                     "GB": fit_gb(Z[fit], y[fit])(Z), "GB+AE": gb_ae(ZE)}
                rec["scenarios"][sc] = {m: metrics(s[m][ev], ev, tau(s[m])) for m in CONFIGS}
                if sc == "1":
                    detector, det_model, det_tau = gb_ae, model, tau(s["GB+AE"])

            # final detector: permutation importance and perturbations of the test images (same tau)
            pi = permutation_importance(det_model, ZE[S], y[S], scoring="roc_auc", n_repeats=5, random_state=0)
            rec["importance"] = dict(zip(SPEC17 + ["ln_error_AE"], pi.importances_mean.tolist()))
            for k, pn in enumerate(PERTURBATIONS):
                Zp = norm(F[k][S]); Zp = np.c_[Zp, np.log(recon_error(ae, Zp) + 1e-9)]
                rec["perturbations"][pn] = metrics(detector(Zp), S, det_tau)
            folds.append(rec)
            m = rec["scenarios"]
            print(f"[{r}_{f}] {time.time() - t0:5.0f}s latent={p['latent_dim']} " +
                  " ".join(f"{sc}: GB+AE={m[sc]['GB+AE']['auc']:.4f}" for sc in SCENARIOS), flush=True)
            json.dump(folds, open(os.path.join(a.out, "detector_folds.json"), "w"), indent=1)

    # ---------------- summary
    mean_sd = lambda v: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
    summ = {"scenarios": {}, "tests": [], "perturbations": {}}
    for sc in SCENARIOS:
        summ["scenarios"][sc] = {m: {k: mean_sd([x["scenarios"][sc][m][k] for x in folds]) for k in ("auc", "tpr", "fpr")}
                                 for m in CONFIGS}
        for m1, m2 in TESTS:
            for k in ("auc", "tpr"):
                dd = np.array([x["scenarios"][sc][m1][k] - x["scenarios"][sc][m2][k] for x in folds])
                summ["tests"].append(dict(scenario=sc, a=m1, b=m2, metric=k, diff=float(dd.mean()), p=nb_ttest(dd)[1]))
    for pn in PERTURBATIONS:
        v = [x["perturbations"][pn] for x in folds]
        summ["perturbations"][pn] = {k: float(np.mean([x[k] for x in v])) for k in ("auc", "tpr", "fpr")}
        summ["perturbations"][pn]["fpr_group"] = {g: float(np.mean([x["fpr_group"][g] for x in v])) for g in v[0]["fpr_group"]}
    summ["importance"] = dict(sorted({k: float(np.mean([x["importance"][k] for x in folds])) for k in folds[0]["importance"]}.items(),
                                     key=lambda kv: -kv[1]))
    P = pd.DataFrame([x["params"] for x in folds])
    summ["hyperparameters"] = dict(n_layers={int(k): int(v) for k, v in P.n_layers.value_counts().items()}, latent_dim=P.latent_dim.describe().to_dict(),
                                   lr=P.lr.describe().to_dict(), dropout=P.dropout.describe().to_dict())
    json.dump(summ, open(os.path.join(a.out, "detector_summary.json"), "w"), indent=1)

    for sc, dsc in summ["scenarios"].items():
        print(f"\nScenario {sc}: " + "  ".join(f"{m}={v['auc']['mean']:.4f}/{100 * v['tpr']['mean']:.1f}/{100 * v['fpr']['mean']:.1f}"
                                            for m, v in dsc.items()))
    print("\n" + "\n".join(f"{t['scenario']:5s} {t['a']} vs {t['b']} {t['metric']}: diff={t['diff']:+.4f} p={t['p']:.4f}"
                           for t in summ["tests"]))
    print("\nGB+AE under perturbations (AUC / TPR / FPR):")
    for pn, v in summ["perturbations"].items():
        print(f"  {pn:15s} {v['auc']:.3f} / {100 * v['tpr']:.1f} / {100 * v['fpr']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results"); ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--trials", type=int, default=15); ap.add_argument("--epochs_opt", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=150)
    main(ap.parse_args())
