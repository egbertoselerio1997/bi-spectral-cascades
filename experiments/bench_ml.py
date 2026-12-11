"""Machine-learning benchmarks with Optuna hyperparameter optimisation on the validation block.

Every learner receives the same causal input histories as the cascade (influent BOD, flow and, at
Ismailia, the climatological temperature). Each stage has its own hyperparameter search, and the
feature groups for flow and temperature are searchable switches, so the learners can drop inputs
that do not help. The search maximises nothing on the test block, which development mode never loads.
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd

from common import RESULTS, load_case, ml_features, scores

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = {"ridge": 30, "svr": 40, "rf": 40, "lgbm": 60, "xgb": 60, "mlp": 40, "gp": 15, "gru": 20}


def select(f: pd.DataFrame, use_q: bool, use_t: bool) -> pd.DataFrame:
    cols = [c for c in f.columns if (use_q or not c.startswith("lq")) and (use_t or not c.startswith("t"))]
    return f[cols]


def make(name, p, seed=0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "svr":
        from sklearn.svm import SVR
        return make_pipeline(StandardScaler(), SVR(C=p["C"], gamma=p["gamma"], epsilon=p["eps"]))
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, max_depth=p["depth"], min_samples_leaf=p["leaf"],
                                     max_features=p["mf"], n_jobs=-1, random_state=seed)
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=p["n"], learning_rate=p["lr"], num_leaves=p["leaves"],
                                 min_child_samples=p["mcs"], subsample=p["sub"], subsample_freq=1,
                                 colsample_bytree=p["col"], reg_lambda=p["lam"], verbose=-1, random_state=seed)
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=p["n"], learning_rate=p["lr"], max_depth=p["depth"],
                                min_child_weight=p["mcw"], subsample=p["sub"], colsample_bytree=p["col"],
                                reg_lambda=p["lam"], random_state=seed, n_jobs=4)
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(p["h"],) * p["layers"],
                                                            alpha=p["alpha"], learning_rate_init=p["lr"],
                                                            max_iter=600, early_stopping=False, random_state=seed))
    if name == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel(0.1) * RBF(length_scale=p["ls"]) + WhiteKernel(0.1), normalize_y=True,
            n_restarts_optimizer=0, random_state=seed))
    raise KeyError(name)


def space(name, t: optuna.Trial):
    p = {"use_q": t.suggest_categorical("use_q", [True, False]), "use_t": t.suggest_categorical("use_t", [True, False])}
    if name == "ridge":
        p["alpha"] = t.suggest_float("alpha", 1e-3, 1e4, log=True)
    elif name == "svr":
        p |= {"C": t.suggest_float("C", 1e-2, 1e2, log=True), "gamma": t.suggest_float("gamma", 1e-4, 1.0, log=True),
              "eps": t.suggest_float("eps", 1e-3, 0.5, log=True)}
    elif name == "rf":
        p |= {"depth": t.suggest_int("depth", 2, 16), "leaf": t.suggest_int("leaf", 1, 100, log=True),
              "mf": t.suggest_float("mf", 0.1, 1.0)}
    elif name in ("lgbm", "xgb"):
        p |= {"n": t.suggest_int("n", 50, 1500, log=True), "lr": t.suggest_float("lr", 3e-3, 0.3, log=True),
              "sub": t.suggest_float("sub", 0.5, 1.0), "col": t.suggest_float("col", 0.3, 1.0),
              "lam": t.suggest_float("lam", 1e-3, 100, log=True)}
        if name == "lgbm":
            p |= {"leaves": t.suggest_int("leaves", 2, 63, log=True), "mcs": t.suggest_int("mcs", 5, 200, log=True)}
        else:
            p |= {"depth": t.suggest_int("depth", 1, 8), "mcw": t.suggest_float("mcw", 1, 100, log=True)}
    elif name == "mlp":
        p |= {"h": t.suggest_int("h", 4, 128, log=True), "layers": t.suggest_int("layers", 1, 3),
              "alpha": t.suggest_float("alpha", 1e-5, 10, log=True), "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True)}
    elif name == "gp":
        p["ls"] = t.suggest_float("ls", 0.3, 30, log=True)
    elif name == "gru":
        p |= {"h": t.suggest_int("h", 4, 64, log=True), "L": t.suggest_categorical("L", [16, 32, 64]),
              "lr": t.suggest_float("lr", 1e-3, 3e-2, log=True), "wd": t.suggest_float("wd", 1e-5, 1e-1, log=True),
              "epochs": t.suggest_int("epochs", 20, 200, log=True)}
    return p


def _gru_fit_predict(p, f, y, fit_rows, seed=0):
    """Sequence-to-one GRU on daily windows of the raw inputs (influent, filtered influent, flow, temperature)."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    cols = [c for c in ("lc0", "lc0_kf", "lq", "t") if c in f and (p["use_q"] or c != "lq") and (p["use_t"] or c != "t")]
    Z = f[cols].to_numpy(float)
    Z = (Z - Z[fit_rows].mean(0)) / (Z[fit_rows].std(0) + 1e-9)
    L = p["L"]
    W = np.lib.stride_tricks.sliding_window_view(np.vstack([np.repeat(Z[:1], L - 1, 0), Z]), (L, Z.shape[1]))[:, 0]
    m = fit_rows & ~np.isnan(y)
    ym, ys = y[m].mean(), y[m].std()
    X = torch.tensor(np.ascontiguousarray(W), dtype=torch.float32)
    yt = torch.tensor((y[m] - ym) / ys, dtype=torch.float32)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = torch.nn.GRU(Z.shape[1], p["h"], batch_first=True)
            self.out = torch.nn.Linear(p["h"], 1)

        def forward(self, x):
            return self.out(self.rnn(x)[0][:, -1]).squeeze(-1)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    Xm = X[torch.tensor(np.flatnonzero(m))]
    g = torch.Generator().manual_seed(seed)
    for _ in range(p["epochs"]):
        for idx in torch.randperm(len(yt), generator=g).split(64):
            opt.zero_grad()
            loss = torch.mean((net(Xm[idx]) - yt[idx]) ** 2)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(X).numpy() * ys + ym


def fit_predict(name, p, f, y, fit_rows, seed=0):
    if name == "gru":
        return _gru_fit_predict(p, f, y, fit_rows, seed)
    X = select(f, p["use_q"], p["use_t"])
    m = fit_rows & ~np.isnan(y)
    Xf, yf = X[m].to_numpy(), y[m]
    if name == "gp" and len(yf) > 1500:
        idx = np.random.default_rng(seed).choice(len(yf), 1500, replace=False)
        Xf, yf = Xf[idx], yf[idx]
    model = make(name, p, seed).fit(Xf, yf)
    return model.predict(X.to_numpy())


def tune(case, name):
    f = ml_features(case)
    best = {}
    P = np.full_like(case.Y, np.nan)
    for s in range(3):
        y = case.Y[:, s]
        vm = case.valid & ~np.isnan(y)

        def objective(t):
            p = space(name, t)
            pred = fit_predict(name, p, f, y, case.train)
            return float(np.sqrt(np.mean((y[vm] - pred[vm]) ** 2)))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=s))
        study.optimize(objective, n_trials=N_TRIALS[name])
        p = space(name, optuna.trial.FixedTrial(study.best_params))
        best[s] = study.best_params
        P[:, s] = fit_predict(name, p, f, y, case.train)
    return best, P


if __name__ == "__main__":
    cases = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ismailia", "uci"]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ridge", "svr", "rf", "lgbm", "xgb", "mlp", "gp"]
    for cname in cases:
        case = load_case(cname)
        out_path = RESULTS / f"dev_ml_{cname}.json"
        out = json.loads(out_path.read_text()) if out_path.exists() else {}
        for name in names:
            t0 = time.time()
            best, P = tune(case, name)
            sc = scores(case, P, case.valid)
            out[name] = {"params": {str(k): v for k, v in best.items()}, "valid": sc, "seconds": time.time() - t0}
            np.save(RESULTS / f"dev_pred_{cname}_{name}.npy", P)
            out_path.write_text(json.dumps(out, indent=1))
            print(cname, name, {k: round(v, 3) for k, v in sc.items()}, f"[{time.time() - t0:.0f}s]", flush=True)
