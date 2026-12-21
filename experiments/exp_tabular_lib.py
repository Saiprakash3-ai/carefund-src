import re, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
def base(d):
    f = pd.DataFrame(index=d.index)
    f["type_cat"] = (d.Type == 2).astype(int); f["age_months"] = d.Age.clip(0, 240)
    for c, n in [("Gender", "gender"), ("MaturitySize", "maturity_size"), ("FurLength", "fur_length"), ("Vaccinated", "vaccinated"),
                 ("Dewormed", "dewormed"), ("Sterilized", "sterilized"), ("Health", "health"), ("Color1", "color1"), ("State", "state")]:
        f[n] = d[c]
    f["quantity"] = d.Quantity.clip(1, 20); f["fee"] = d.Fee.clip(0, 3000); f["photo_amt"] = d.PhotoAmt.clip(0, 30)
    f["video_amt"] = d.VideoAmt.clip(0, 8); f["mixed_breed"] = ((d.Breed1 == 307) | (d.Breed2 > 0)).astype(int)
    f["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(1); f["has_name"] = d.Name.notna().astype(int)
    f["desc_words"] = d.desc.str.split().str.len().fillna(0).clip(0, 1000)
    return f


def base_frame(df, folds, y):
    df = df.copy(); df["desc"] = df.Description.fillna("").map(lambda s: re.sub(r"\s+", " ", s).lower())
    X = base(df); text_oof = np.zeros(len(df)); breed_oof = np.zeros(len(df))
    for tr, va in folds:
        vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{2,}", ngram_range=(1, 2), min_df=5, max_features=8000, sublinear_tf=True)
        m = vec.fit_transform(df.desc.iloc[tr]); rm = Ridge(alpha=8.0).fit(m, y[tr])
        text_oof[va] = rm.predict(vec.transform(df.desc.iloc[va]))
        g = pd.DataFrame({"k": df.Breed1.iloc[tr], "t": y[tr]}).groupby("k").t.agg(["sum", "count"]); p = y[tr].mean()
        breed_oof[va] = df.Breed1.iloc[va].map((g["sum"] + 20 * p) / (g["count"] + 20)).fillna(p).values
    X["text_score"] = text_oof; X["breed_te"] = breed_oof
    return X
P = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=24, min_data_in_leaf=40, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=42)

def cuts_for(s, t):
    c = np.array([0.5, 1.5, 2.5, 3.5])
    q = lambda cc: cohen_kappa_score(t, np.digitize(s, cc), weights="quadratic")
    for _ in range(3):
        for i in range(4):
            lo = c[i - 1] + .01 if i else 0; hi = c[i + 1] - .01 if i < 3 else 4
            c[i] = max(np.linspace(lo, hi, 60), key=lambda v: q(np.r_[c[:i], v, c[i + 1:]]))
    return q(c)

def cv_qwk(Xc, y, folds):
    oof = np.zeros((len(Xc), 5))
    for tr, va in folds:
        m = lgb.train(P, lgb.Dataset(Xc.iloc[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(Xc.iloc[va], y[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(Xc.iloc[va], num_iteration=m.best_iteration)
    return cuts_for(oof @ np.arange(5), y)

