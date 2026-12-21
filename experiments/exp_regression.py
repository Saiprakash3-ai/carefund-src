"""Regression vs multiclass vs blend, same folds and features (mean photo embedding)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, "experiments")
from exp_tabular_lib import base_frame, cuts_for
E = "embeddings/efficientnet_b0"
df = pd.read_csv("data/raw/petfinder-adoption-prediction/train/train.csv"); y = df.AdoptionSpeed.values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.RescuerID))
def emb_for(k):
    ids = pd.read_csv(f"embeddings/adopt{k}_ids.csv", header=None)[0]; Zk = np.load(f"{E}_adopt{k}.npy")
    pos = pd.Series(np.arange(len(ids)), index=ids.values); m = df.PetID.isin(pos.index).values
    Z = np.full((len(df), Zk.shape[1]), np.nan, np.float32); Z[m] = Zk[pos.reindex(df.PetID[m]).values]; return Z, m
Z1, h1 = emb_for(1); Z2, h2 = emb_for(2); Z = Z1.copy(); b = h1 & h2; Z[b] = (Z1[b] + Z2[b]) / 2
paw = pd.read_csv("data/raw/petfinder-pawpularity-score/train.csv")
pawm = Ridge(alpha=1000).fit(np.load(f"{E}_paw.npy"), paw.Pawpularity.values.astype(float))
img = np.full(len(df), np.nan)
for tr, va in folds:
    t, v = tr[h1[tr]], va[h1[va]]; img[v] = Ridge(alpha=3000).fit(Z[t], y[t]).predict(Z[v])
app = np.full(len(df), np.nan); app[h1] = pawm.predict(Z[h1])
X = base_frame(df, folds, y).assign(image_score=img, photo_appeal=app)
P = dict(learning_rate=0.03, num_leaves=24, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=42)
mc = np.zeros((len(df), 5)); rg = np.zeros(len(df))
for tr, va in folds:
    d, dv = lgb.Dataset(X.iloc[tr], y[tr]), lgb.Dataset(X.iloc[va], y[va])
    m = lgb.train({**P, "objective": "multiclass", "num_class": 5}, d, 4000, valid_sets=[dv], callbacks=[lgb.early_stopping(150, verbose=False)])
    mc[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    r = lgb.train({**P, "objective": "regression"}, lgb.Dataset(X.iloc[tr], y[tr]), 4000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    rg[va] = r.predict(X.iloc[va], num_iteration=r.best_iteration)
ev = mc @ np.arange(5)
print(f"multiclass E[class]  {cuts_for(ev, y):.4f}")
print(f"regression           {cuts_for(rg, y):.4f}")
for w in (0.3, 0.5, 0.7):
    print(f"blend w_reg={w}        {cuts_for(w * rg + (1 - w) * ev, y):.4f}")
print("corr(ev, rg)", round(float(np.corrcoef(ev, rg)[0, 1]), 4))
