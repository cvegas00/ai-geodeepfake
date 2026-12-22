"""Preprocessing: 17 spectral descriptors of every image, clean and under the 14 test perturbations.

    python 02_features.py --data <path>/data
Output: results/spectral.npz  (F: perturbations x images x 17, plus the image index)
"""
import argparse, os
import numpy as np
from joblib import Parallel, delayed

from src.data import index_dataset
from src.features import PERTURBATIONS, SPEC17, spectral_all_perturbations


def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = index_dataset(a.data)
    F = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(
        delayed(spectral_all_perturbations)(p, i) for i, p in enumerate(df.path))
    F = np.transpose(np.array(F), (1, 0, 2))
    np.savez_compressed(os.path.join(a.out, "spectral.npz"), F=F, perturbations=PERTURBATIONS, names=SPEC17,
                        **{c: df[c].values for c in ("group", "is_fake", "city", "tile")})
    print("saved", F.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=-1)
    main(ap.parse_args())
