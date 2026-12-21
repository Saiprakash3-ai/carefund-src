"""Candidate improvements, all on the same grouped folds. python experiments/exp_improve.py
1. multi-photo: average embeddings of photos 1-2 (app can average the photos a rescuer uploads)
2. best-of appeal: max appeal across photos (the app already picks the best cover)
3. LightGBM tuning variants
4. seed bagging
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, "experiments")
from exp_tabular_lib import base_frame, cuts_for

E = "embeddings/efficientnet_b0"
df = pd.read_csv("data/raw/petfinder-adoption-prediction/train/train.csv"); y = df.AdoptionSpeed.values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.RescuerID))

def emb_for(k):
    ids = pd.read_csv(f"embeddings/adopt{k}_ids.csv", header=None)[0]; Zk = np.load(f"{E}_adopt{k}.npy")
    pos = pd.Series(np.arange(len(ids)), index=ids.values)
    Z = np.full((len(df), Zk.shape[1]), np.nan, np.float32); m = df.PetID.isin(pos.index).values
    Z[m] = Zk[pos.reindex(df.PetID[m]).values]; return Z, m

Z1, h1 = emb_for(1); Z2, h2 = emb_for(2)
Zmean = Z1.copy(); both = h1 & h2; Zmean[both] = (Z1[both] + Z2[both]) / 2
paw = pd.read_csv("data/raw/petfinder-pawpularity-score/train.csv")
pawm = Ridge(alpha=1000).fit(np.load(f"{E}_paw.npy"), paw.Pawpularity.values.astype(float))

def appeal(Z, m):
    a = np.full(len(df), np.nan); a[m] = pawm.predict(Z[m]); return a

def img_oof(Z, m):
    o = np.full(len(df), np.nan)
    for tr, va in folds:
        t, v = tr[m[tr]], va[m[va]]; o[v] = Ridge(alpha=3000).fit(Z[t], y[t]).predict(Z[v])
    return o

X0 = base_frame(df, folds, y)
a1, a2 = appeal(Z1, h1), appeal(Z2, h2)
variants = {
    "current (photo 1)": X0.assign(image_score=img_oof(Z1, h1), photo_appeal=a1),
    "mean emb photos 1-2": X0.assign(image_score=img_oof(Zmean, h1), photo_appeal=appeal(Zmean, h1)),
    "photo1 score + max appeal": X0.assign(image_score=img_oof(Z1, h1), photo_appeal=np.fmax(a1, a2)),
    "mean emb + max appeal": X0.assign(image_score=img_oof(Zmean, h1), photo_appeal=np.fmax(a1, a2)),
}

BASE = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=24, min_data_in_leaf=40, feature_fraction=0.7,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=42)

def cv(X, params=BASE, seeds=(42,)):
    oof = np.zeros((len(X), 5))
    for tr, va in folds:
        for s in seeds:
            p = {**params, "seed": s}
            m = lgb.train(p, lgb.Dataset(X.iloc[tr], y[tr]), 4000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            oof[va] += m.predict(X.iloc[va], num_iteration=m.best_iteration) / len(seeds)
    return cuts_for(oof @ np.arange(5), y)

print("== photo variants", flush=True)
res = {k: cv(v) for k, v in variants.items()}
for k, q in res.items(): print(f"{k:28s} {q:.4f}", flush=True)
best = max(res, key=res.get); Xb = variants[best]
print("== tuning on", best, flush=True)
for name, p in {"lr0.02 leaves16": {**BASE, "learning_rate": 0.02, "num_leaves": 16},
                "leaves32 min60": {**BASE, "num_leaves": 32, "min_data_in_leaf": 60},
                "l2=10 ff0.5": {**BASE, "lambda_l2": 10.0, "feature_fraction": 0.5},
                "extra_trees": {**BASE, "extra_trees": True}}.items():
    print(f"{name:28s} {cv(Xb, p):.4f}", flush=True)
print(f"{'3-seed bag (base params)':28s} {cv(Xb, BASE, (42, 7, 2027)):.4f}", flush=True)
