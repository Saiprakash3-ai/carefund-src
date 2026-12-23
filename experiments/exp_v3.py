"""v3 candidates, all browser-computable, same grouped folds. python experiments/exp_v3.py
Each block is added on top of the previous best; kept only if it beats it by more than noise.
"""
import sys, re, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, "experiments")
from exp_tabular_lib import base_frame, cuts_for

E = "embeddings/efficientnet_b0"
df = pd.read_csv("data/raw/petfinder-adoption-prediction/train/train.csv"); y = df.AdoptionSpeed.values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.RescuerID))
df["desc"] = df.Description.fillna("").map(lambda s: re.sub(r"\s+", " ", s).lower())
raw = df.Description.fillna("")

def emb_for(k):
    ids = pd.read_csv(f"embeddings/adopt{k}_ids.csv", header=None)[0]; Zk = np.load(f"{E}_adopt{k}.npy")
    pos = pd.Series(np.arange(len(ids)), index=ids.values); m = df.PetID.isin(pos.index).values
    Z = np.full((len(df), Zk.shape[1]), np.nan, np.float32); Z[m] = Zk[pos.reindex(df.PetID[m]).values]; return Z, m
Z1, h1 = emb_for(1)
paw = pd.read_csv("data/raw/petfinder-pawpularity-score/train.csv")
pawm = Ridge(alpha=1000).fit(np.load(f"{E}_paw.npy"), paw.Pawpularity.values.astype(float))
img = np.full(len(df), np.nan); pcs = np.full((len(df), 8), np.nan)
for tr, va in folds:
    t, v = tr[h1[tr]], va[h1[va]]
    img[v] = Ridge(alpha=3000).fit(Z1[t], y[t]).predict(Z1[v])
    pca = PCA(8, random_state=0).fit(Z1[t]); pcs[v] = pca.transform(Z1[v])
app = np.full(len(df), np.nan); app[h1] = pawm.predict(Z1[h1])

X0 = base_frame(df, folds, y).assign(image_score=img, photo_appeal=app)

# --- block A: extra profile features (all from the listing form)
name = df.Name.fillna("").str.lower()
A = pd.DataFrame(index=df.index)
A["breed2_te"] = 0.0
for tr, va in folds:
    g = pd.DataFrame({"k": df.Breed2.iloc[tr], "t": y[tr]}).groupby("k").t.agg(["sum", "count"]); p = y[tr].mean()
    A.loc[A.index[va], "breed2_te"] = df.Breed2.iloc[va].map((g["sum"] + 20 * p) / (g["count"] + 20)).fillna(p).values
A["pure_breed"] = ((df.Breed1 != 307) & (df.Breed2 == 0)).astype(int)
A["color2"] = df.Color2; A["color3"] = df.Color3
A["free"] = (df.Fee == 0).astype(int)
A["fee_per_pet"] = df.Fee / df.Quantity
A["age_round_year"] = ((df.Age % 12 == 0) & (df.Age > 0)).astype(int)
A["care_sum"] = (df[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(1)
A["care_unsure"] = (df[["Vaccinated", "Dewormed", "Sterilized"]] == 3).sum(1)
A["name_len"] = name.str.len()
A["name_generic"] = name.str.contains(r"no name|unnamed|unknown|puppy|puppies|kitten|kitty|dog|cat|^$|\d").astype(int)
A["desc_chars"] = raw.str.len().clip(0, 6000)
A["desc_nonascii"] = raw.map(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
A["desc_upper"] = raw.map(lambda s: sum(c.isupper() for c in s) / max(sum(c.isalpha() for c in s), 1))
A["desc_excl"] = raw.str.count("!")

# --- block B: more text models (each ships one coefficient vector)
B = pd.DataFrame(index=df.index, columns=["text_p0", "text_p4", "text_char"], dtype=float)
for tr, va in folds:
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{2,}", ngram_range=(1, 2), min_df=5, max_features=8000, sublinear_tf=True)
    M = vec.fit_transform(df.desc.iloc[tr]); Mv = vec.transform(df.desc.iloc[va])
    B.iloc[va, 0] = LogisticRegression(C=1.0, max_iter=2000).fit(M, y[tr] <= 1).predict_proba(Mv)[:, 1]
    B.iloc[va, 1] = LogisticRegression(C=1.0, max_iter=2000).fit(M, y[tr] == 4).predict_proba(Mv)[:, 1]
    cv_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=10, max_features=20000, sublinear_tf=True)
    C = cv_.fit_transform(df.desc.iloc[tr]); B.iloc[va, 2] = Ridge(alpha=10).fit(C, y[tr]).predict(cv_.transform(df.desc.iloc[va]))

# --- block C: photo embedding principal components (8 x 1280 floats to ship)
Cb = pd.DataFrame(pcs, columns=[f"img_pc{i}" for i in range(8)], index=df.index)

P = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=24, min_data_in_leaf=40, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=42)

def oof(X, params=P, seeds=(42,), obj="multiclass"):
    out = np.zeros((len(X), 5)) if obj == "multiclass" else np.zeros(len(X))
    for tr, va in folds:
        for s in seeds:
            p = {**params, "seed": s}
            if obj != "multiclass": p = {k: v for k, v in p.items() if k != "num_class"} | {"objective": obj}
            m = lgb.train(p, lgb.Dataset(X.iloc[tr], y[tr]), 5000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
            out[va] += m.predict(X.iloc[va], num_iteration=m.best_iteration) / len(seeds)
    return out

def score(o): return cuts_for(o @ np.arange(5) if o.ndim == 2 else o, y)

res = {}
def run(name, X, **kw):
    o = oof(X, **kw); q = score(o); res[name] = q; print(f"{name:40s} {q:.4f}", flush=True); return o

run("baseline (current features)", X0)
run("+A profile extras", pd.concat([X0, A], axis=1))
run("+B text models", pd.concat([X0, B], axis=1))
run("+C photo PCs", pd.concat([X0, Cb], axis=1))
XA = pd.concat([X0, A, B, Cb], axis=1)
mc = run("+A+B+C", XA)
slow = {**P, "learning_rate": 0.015, "num_leaves": 16, "min_data_in_leaf": 60, "feature_fraction": 0.5, "lambda_l2": 5.0}
mc2 = run("+A+B+C slow/regularised", XA, params=slow)
rg = oof(XA, params=slow, obj="regression"); res["regression"] = score(rg); print(f"{'regression slow':40s} {res['regression']:.4f}")
ev = mc2 @ np.arange(5)
for w in (0.3, 0.5):
    q = cuts_for(w * rg + (1 - w) * ev, y); res[f"blend reg {w}"] = q; print(f"{'blend reg ' + str(w):40s} {q:.4f}")
bag = run("+A+B+C slow, 3-seed bag", XA, params=slow, seeds=(42, 7, 2027))
json.dump(res, open("reports/exp_v3.json", "w"), indent=1)
