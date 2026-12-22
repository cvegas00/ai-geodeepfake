"""Autoencoder (one-class reconstruction error), Optuna search, supervised heads and statistics."""
import numpy as np
import optuna
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset, random_split

optuna.logging.set_verbosity(optuna.logging.WARNING)


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)


class Autoencoder(nn.Module):
    """Dense, symmetric autoencoder: Linear + ReLU + Dropout layers, decoder mirrors the encoder."""

    def __init__(self, d, latent_dim, hidden, dropout=0.0):
        super().__init__()

        def stack(sizes):
            layers = []
            for a, b in zip(sizes[:-2], sizes[1:-1]):
                layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
            return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))

        self.encoder = stack([d, *hidden, latent_dim])
        self.decoder = stack([latent_dim, *hidden[::-1], d])

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_ae(p, d):
    return Autoencoder(d, p["latent_dim"], [p[f"hidden_{i}"] for i in range(p["n_layers"])], p["dropout"])


def train_ae(model, X, lr, epochs, batch_size=64, val_split=0.1):
    """Adam + MSE. Returns the MSE on a random 10 % validation split."""
    t = torch.tensor(X, dtype=torch.float32); n_val = max(1, int(len(t) * val_split))
    tr, va = random_split(TensorDataset(t), [len(t) - n_val, n_val])
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=lr), nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for (x,) in DataLoader(tr, batch_size=batch_size, shuffle=True):
            opt.zero_grad(); loss_fn(model(x), x).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        xv = t[va.indices]
        return loss_fn(model(xv), xv).item()


def recon_error(model, X):
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32)
        return ((model(t) - t) ** 2).mean(1).numpy()


def tune_ae(X, n_trials=15, epochs=40, seed=0):
    """Optuna TPE on the validation MSE. The best trial with a real bottleneck (latent < d/2) is kept,
    because a wide latent turns the autoencoder into an identity map."""
    d = X.shape[1]

    def objective(trial):
        n = trial.suggest_int("n_layers", 1, 3)
        p = dict(n_layers=n, **{f"hidden_{i}": trial.suggest_int(f"hidden_{i}", 16, 256, step=16) for i in range(n)},
                 latent_dim=trial.suggest_int("latent_dim", 2, 32), lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                 dropout=trial.suggest_float("dropout", 0.0, 0.4))
        return train_ae(build_ae(p, d), X, p["lr"], epochs)

    seed_all(seed)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    ok = [t for t in study.trials if t.value is not None and t.params["latent_dim"] < max(2, d // 2)]
    return (min(ok, key=lambda t: t.value) if ok else study.best_trial).params


def ae_log_error(p, Z, fit_rows, fit_blocks, epochs=150):
    """Autoencoder trained on the real images `fit_rows`; returns ln(reconstruction error) for every row of Z.
    The training reals get an out-of-fold error (3 groups of spatial blocks), otherwise their error would be
    optimistically low and the classifier would learn it."""
    d = Z.shape[1]
    seed_all(42); ae = build_ae(p, d); train_ae(ae, Z[fit_rows], p["lr"], epochs)
    E = np.log(recon_error(ae, Z) + 1e-9)
    for k, (a, b) in enumerate(GroupKFold(3).split(fit_rows, groups=fit_blocks)):
        seed_all(7 + k); m = build_ae(p, d); train_ae(m, Z[fit_rows[a]], p["lr"], epochs)
        E[fit_rows[b]] = np.log(recon_error(m, Z[fit_rows[b]]) + 1e-9)
    return E, ae


def quantile_normaliser(X):
    """Quantile transform to a standard normal, fitted on X (training data only)."""
    q = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=100_000, random_state=0).fit(X)
    return lambda A: np.clip(q.transform(A), -6, 6).astype(np.float32)


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(max_iter=5000, class_weight="balanced").fit(sc.transform(X), y)
    return lambda A: m.decision_function(sc.transform(A))


def fit_gb(X, y, return_model=False):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                       early_stopping=False, random_state=0).fit(X, y)
    f = lambda A: m.predict_proba(A)[:, 1]
    return (f, m) if return_model else f


def nb_ttest(d, ratio=0.25):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-partition differences d (ratio = n_test/n_train)."""
    J = len(d); t = np.mean(d) / np.sqrt((1 / J + ratio) * np.var(d, ddof=1) + 1e-18)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))
