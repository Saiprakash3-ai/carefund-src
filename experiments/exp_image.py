"""What do photo embeddings add? python experiments/exp_image.py <backbone>"""
import sys, re, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, "experiments")
BB = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
E = "embeddings"

paw = pd.read_csv("data/raw/petfinder-pawpularity-score/train.csv")
Zp = np.load(f"{E}/{BB}_paw.npy"); yp = paw.Pawpularity.values.astype(float)
print("paw baseline RMSE (predict mean):", round(float(np.std(yp)), 3))
for a in [1, 10, 30, 100, 300]:
    oof = np.zeros(len(yp))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(Zp):
        oof[va] = Ridge(alpha=a).fit(Zp[tr], yp[tr]).predict(Zp[va])
    print(f"  paw ridge alpha={a}: RMSE {np.sqrt(np.mean((oof - yp) ** 2)):.3f}  corr {np.corrcoef(oof, yp)[0,1]:.3f}")

df = pd.read_csv("data/raw/petfinder-adoption-prediction/train/train.csv"); y = df.AdoptionSpeed.values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.RescuerID))
ids1 = pd.read_csv(f"{E}/adopt1_ids.csv", header=None)[0]; Z1 = np.load(f"{E}/{BB}_adopt1.npy")
pos = pd.Series(np.arange(len(ids1)), index=ids1.values)
has = df.PetID.isin(pos.index).values; rows = pos.reindex(df.PetID).values
Z = np.full((len(df), Z1.shape[1]), np.nan, np.float32); Z[has] = Z1[rows[has].astype(int)]
print("adoption pets with photo 1:", has.sum(), "/", len(df))

paw_alpha = 100
appeal = np.full(len(df), np.nan); appeal[has] = Ridge(alpha=paw_alpha).fit(Zp, yp).predict(Z[has])
for a in [10, 30, 100, 300]:
    img = np.full(len(df), np.nan)
    for tr, va in folds:
        trh, vah = tr[has[tr]], va[has[va]]
        img[vah] = Ridge(alpha=a).fit(Z[trh], y[trh]).predict(Z[vah])
    m = ~np.isnan(img)
    print(f"  adopt image ridge alpha={a}: corr with target {np.corrcoef(img[m], y[m])[0,1]:.3f}")
img_best_alpha = 100
img = np.full(len(df), np.nan)
for tr, va in folds:
    trh, vah = tr[has[tr]], va[has[va]]
    img[vah] = Ridge(alpha=img_best_alpha).fit(Z[trh], y[trh]).predict(Z[vah])
np.save(f"{E}/{BB}_oof_img.npy", img); np.save(f"{E}/{BB}_appeal.npy", appeal)

from exp_tabular_lib import base_frame, cv_qwk
X = base_frame(df, folds, y)
b = cv_qwk(X, y, folds); print(f"tabular baseline QWK {b:.4f}")
for name, extra in [("+image_score", {"image_score": img}), ("+photo_appeal", {"photo_appeal": appeal}),
                    ("+both", {"image_score": img, "photo_appeal": appeal})]:
    q = cv_qwk(X.assign(**extra), y, folds); print(f"{name:15s} QWK {q:.4f} ({q - b:+.4f})")
