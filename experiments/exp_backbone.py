"""Compare photo backbones on identical grouped folds, repeated over 3 fold seeds (paired). python experiments/exp_backbone.py tagA tagB ..."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold, KFold
sys.path.insert(0, "experiments")
from exp_tabular_lib import base_frame, cuts_for

tags = sys.argv[1:] or ["efficientnet_b0", "dinov2s"]
df = pd.read_csv("data/raw/petfinder-adoption-prediction/train/train.csv"); y = df.AdoptionSpeed.values
paw = pd.read_csv("data/raw/petfinder-pawpularity-score/train.csv"); yp = paw.Pawpularity.values.astype(float)
ids = pd.read_csv("embeddings/adopt1_ids.csv", header=None)[0]
pos = pd.Series(np.arange(len(ids)), index=ids.values); h = df.PetID.isin(pos.index).values; rows = pos.reindex(df.PetID[h]).values

def load(tag):
    if "+" in tag:
        parts = [load(t) for t in tag.split("+")]; return np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts])
    A = np.load(f"embeddings/{tag}_adopt1.npy"); P = np.load(f"embeddings/{tag}_paw.npy")
    mu, sd = P.mean(0), P.std(0) + 1e-6
    return (A - mu) / sd, (P - mu) / sd

def best_alpha(Ztr, ytr, grid, n=5):
    errs = {}
    for a in grid:
        e = 0
        for tr, va in KFold(n, shuffle=True, random_state=0).split(Ztr):
            e += np.mean((Ridge(alpha=a).fit(Ztr[tr], ytr[tr]).predict(Ztr[va]) - ytr[va]) ** 2)
        errs[a] = e / n
    return min(errs, key=errs.get), errs

P = dict(learning_rate=0.03, num_leaves=24, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=42)
out = {}
for fs in (42, 1, 2):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=fs).split(df, y, df.RescuerID))
    X0 = base_frame(df, folds, y)
    for tag in tags:
        A, Pz = load(tag)
        Z = np.full((len(df), A.shape[1]), np.nan, np.float32); Z[h] = A[rows]
        pa, perr = best_alpha(Pz, yp, [30, 100, 300, 1000, 3000, 10000])
        app = np.full(len(df), np.nan); app[h] = Ridge(alpha=pa).fit(Pz, yp).predict(Z[h])
        ia, _ = best_alpha(Z[h], y[h].astype(float), [100, 300, 1000, 3000, 10000, 30000])
        img = np.full(len(df), np.nan)
        for tr, va in folds:
            t, v = tr[h[tr]], va[h[va]]; img[v] = Ridge(alpha=ia).fit(Z[t], y[t]).predict(Z[v])
        X = X0.assign(image_score=img, photo_appeal=app)
        mc = np.zeros((len(df), 5)); rg = np.zeros(len(df))
        for tr, va in folds:
            dv = lambda: [lgb.Dataset(X.iloc[va], y[va])]; cb = [lgb.early_stopping(150, verbose=False)]
            m = lgb.train({**P, "objective": "multiclass", "num_class": 5}, lgb.Dataset(X.iloc[tr], y[tr]), 4000, valid_sets=dv(), callbacks=cb)
            mc[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
            r = lgb.train({**P, "objective": "regression"}, lgb.Dataset(X.iloc[tr], y[tr]), 4000, valid_sets=dv(), callbacks=cb)
            rg[va] = r.predict(X.iloc[va], num_iteration=r.best_iteration)
        rec = dict(paw_rmse=float(np.sqrt(perr[pa])), paw_alpha=pa, img_alpha=ia,
                   corr_img=float(pd.Series(img).corr(pd.Series(y))), corr_app=float(pd.Series(app).corr(pd.Series(y))),
                   qwk_mc=cuts_for(mc @ np.arange(5), y), qwk_reg=cuts_for(rg, y), qwk_blend=cuts_for(0.5 * rg + 0.5 * (mc @ np.arange(5)), y))
        out.setdefault(tag, []).append(rec)
        print(fs, tag, {k: round(v, 4) for k, v in rec.items()}, flush=True)
print("== mean over 3 fold seeds")
for tag, rs in out.items():
    print(f"{tag:28s}", {k: round(float(np.mean([r[k] for r in rs])), 4) for k in rs[0]})
json.dump(out, open("reports/exp_backbone.json", "w"), indent=1)
