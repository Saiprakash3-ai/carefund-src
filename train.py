# %% [markdown]
# # CareFund — length-of-stay model for data-driven pet fundraising
#
# Predicts how long a rescue pet is likely to wait for adoption (PetFinder.my AdoptionSpeed, 0–4)
# from what a rescuer has at listing time: the form fields, the description and **the main photo**.
# The predicted class distribution becomes **expected days in care**, which drives a per-pet
# fundraising goal in the web app. A second model trained on the Pawpularity data scores
# **photo appeal**, so the app can pick the best cover photo.
#
# Validation is grouped by `RescuerID`: rescuers post many near-identical listings, so ungrouped CV
# is optimistic. Everything exported here (trees, TF-IDF, photo CNN as ONNX) runs in the browser.

# %%
import json, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, KFold
from sklearn.metrics import cohen_kappa_score, log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler

_kaggle_hits = sorted(Path("/kaggle/input").glob("**/petfinder-adoption-prediction/train/train.csv")) if Path("/kaggle/input").exists() else []
if _kaggle_hits:                          # running as the attached Kaggle Notebook (mount path varies)
    ROOT, RAW = Path("/kaggle/working"), _kaggle_hits[0].parents[2]
    print("Kaggle data root:", RAW)
else:                                     # local: python train.py <project dir>
    ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else Path(".")
    RAW = ROOT / "data/raw"
DATA = RAW / "petfinder-adoption-prediction"
PAW = RAW / "petfinder-pawpularity-score"
OUT, REPORT, EMB = ROOT / "app/model", ROOT / "reports", ROOT / "embeddings"
for d in (OUT, REPORT, EMB):
    d.mkdir(parents=True, exist_ok=True)
SEED, N_FOLDS = 42, 5
TOKEN = r"[a-z0-9]{2,}"            # identical regex in the browser (app/model.js)
PHOTO_COLS = ["image_score", "photo_appeal"]

df = pd.read_csv(DATA / "train/train.csv")
y = df["AdoptionSpeed"].values
groups = df["RescuerID"].values
print(df.shape, "rescuers:", df.RescuerID.nunique())
print("class distribution:", np.round(np.bincount(y) / len(y), 3))

# Days represented by each AdoptionSpeed class (midpoints; class 4 = "not adopted after 100 days",
# right-censored, so 150 is an assumption stated in the writeup and adjustable in the app).
CLASS_DAYS = [0.5, 4.0, 19.0, 60.0, 150.0]
folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(df, y, groups))

# %% [markdown]
# ## Photo embeddings (DINOv2 ViT-S/14, self-supervised weights)
#
# Preprocessing is deliberately simple so the browser can copy it: centre square crop → 224×224
# bilinear → RGB/255. ImageNet normalisation is inside the exported ONNX graph. Cached to `embeddings/`.
# DINOv2-small replaced EfficientNet-B0 in v3: +0.016 grouped-CV QWK, consistent over 3 repeated fold
# splits (experiments/exp_backbone.py), and lower Pawpularity error.

# %%
import torch
try:
    import timm
except ImportError:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
    import timm
from PIL import Image

SIZE = 224

BACKBONE, TAG = "vit_small_patch14_dinov2.lvd142m", "dinov2s"

class Embedder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=SIZE)
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m((x - self.mean) / self.std)       # CLS token + mean patch token pooled by timm (384-d)

def load_image(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)

class ImageDS(torch.utils.data.Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return load_image(self.paths[i])

@torch.inference_mode()
def embed_paths(paths, cache):
    if cache.exists():
        return np.load(cache)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Embedder().eval().to(dev)
    dl = torch.utils.data.DataLoader(ImageDS(paths), batch_size=64, num_workers=4 if __name__ == "__main__" or dev == "cuda" else 0)
    out, t = [], time.time()
    for b in dl:
        out.append(model(b.to(dev)).float().cpu().numpy())
    z = np.concatenate(out).astype(np.float32)
    np.save(cache, z)
    print(f"embedded {len(paths)} photos in {time.time() - t:.0f}s")
    return z

img_dir = DATA / "train_images"
has_photo = np.array([(img_dir / f"{p}-1.jpg").exists() for p in df.PetID])
Z1 = embed_paths([img_dir / f"{p}-1.jpg" for p in df.PetID[has_photo]], EMB / f"{TAG}_adopt1.npy")
Z = np.full((len(df), Z1.shape[1]), np.nan, np.float32)
Z[has_photo] = Z1
paw = pd.read_csv(PAW / "train.csv")
Zp = embed_paths([PAW / f"train/{i}.jpg" for i in paw.Id], EMB / f"{TAG}_paw.npy")
print("pets with a main photo:", has_photo.sum(), "/", len(df), "| pawpularity photos:", len(Zp))

# %% [markdown]
# ## Photo-appeal model (Pawpularity, 9,912 photos)
#
# Embeddings are standardised with the Pawpularity photos' mean/std (folded into the exported coefficients).
# Ridge on the embedding predicts Pawpularity (0–100, derived from page-view statistics).
# Pawpularity is notoriously hard; the honest comparison is against predicting the mean.

# %%
yp = paw.Pawpularity.values.astype(float)
PAW_ALPHA, IMG_ALPHA = 1000.0, 3000.0          # chosen by CV sweep (experiments/exp_backbone.py)
EMB_MU, EMB_SD = Zp.mean(0), Zp.std(0) + 1e-6
Zp_raw, Z_raw = Zp, Z
Zp, Z = (Zp - EMB_MU) / EMB_SD, (Z - EMB_MU) / EMB_SD
paw_oof = np.zeros(len(yp))
for tr, va in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(Zp):
    paw_oof[va] = Ridge(alpha=PAW_ALPHA).fit(Zp[tr], yp[tr]).predict(Zp[va])
paw_rmse, paw_base = float(np.sqrt(np.mean((paw_oof - yp) ** 2))), float(np.std(yp))
print(f"Pawpularity RMSE: ridge {paw_rmse:.3f} vs mean-only {paw_base:.3f}; corr {np.corrcoef(paw_oof, yp)[0, 1]:.3f}")
paw_model = Ridge(alpha=PAW_ALPHA).fit(Zp, yp)
appeal = np.full(len(df), np.nan)
appeal[has_photo] = paw_model.predict(Z[has_photo])      # different dataset -> no target leakage
appeal_pct = np.percentile(paw_model.predict(Zp), np.arange(0, 101, 5))   # for "top x%" in the app

# %% [markdown]
# ## Profile features — only things a rescuer knows when listing a pet

# %%
def clean_text(s):
    return re.sub(r"\s+", " ", str(s if isinstance(s, str) else "")).lower()

df["desc"] = df["Description"].map(clean_text)

def base_features(d):
    f = pd.DataFrame(index=d.index)
    f["type_cat"] = (d["Type"] == 2).astype(int)
    f["age_months"] = d["Age"].clip(0, 240)
    f["gender"] = d["Gender"]
    f["maturity_size"] = d["MaturitySize"]
    f["fur_length"] = d["FurLength"]
    f["vaccinated"] = d["Vaccinated"]
    f["dewormed"] = d["Dewormed"]
    f["sterilized"] = d["Sterilized"]
    f["health"] = d["Health"]
    f["quantity"] = d["Quantity"].clip(1, 20)
    f["fee"] = d["Fee"].clip(0, 3000)
    f["photo_amt"] = d["PhotoAmt"].clip(0, 30)
    f["video_amt"] = d["VideoAmt"].clip(0, 8)
    f["mixed_breed"] = ((d["Breed1"] == 307) | (d["Breed2"].fillna(0) > 0)).astype(int)
    f["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(1)
    f["color1"] = d["Color1"]
    f["has_name"] = d["Name"].notna().astype(int)
    f["desc_words"] = d["desc"].str.split().str.len().fillna(0).clip(0, 1000)
    f["state"] = d["State"]
    return f

X = base_features(df)

def smoothed_mean(keys, target, alpha=20):
    g = pd.DataFrame({"k": keys, "t": target}).groupby("k")["t"].agg(["sum", "count"])
    prior = target.mean()
    return ((g["sum"] + alpha * prior) / (g["count"] + alpha)).to_dict(), prior

def fit_text(texts, target):
    vec = TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), min_df=5, max_features=8000,
                          sublinear_tf=True, lowercase=True)
    model = Ridge(alpha=8.0).fit(vec.fit_transform(texts), target)
    return vec, model

# Out-of-fold stacked scores (text, breed, photo) so the GBM never sees a score fit on its own row
breed_key = df["Breed1"].astype(str)
text_oof, breed_oof, img_oof = np.zeros(len(df)), np.zeros(len(df)), np.full(len(df), np.nan)
for tr, va in folds:
    vec, rm = fit_text(df["desc"].iloc[tr], y[tr])
    text_oof[va] = rm.predict(vec.transform(df["desc"].iloc[va]))
    table, prior = smoothed_mean(breed_key.iloc[tr], y[tr])
    breed_oof[va] = breed_key.iloc[va].map(table).fillna(prior).values
    trh, vah = tr[has_photo[tr]], va[has_photo[va]]
    img_oof[vah] = Ridge(alpha=IMG_ALPHA).fit(Z[trh], y[trh]).predict(Z[vah])

X["text_score"] = text_oof
X["breed_te"] = breed_oof
X["image_score"] = img_oof
X["photo_appeal"] = appeal
FEATURES = list(X.columns)
NO_PHOTO = [c for c in FEATURES if c not in PHOTO_COLS]
print("features:", FEATURES)
print("corr(photo_appeal, AdoptionSpeed):", round(float(pd.Series(appeal).corr(pd.Series(y))), 3),
      "| corr(image_score, AdoptionSpeed):", round(float(pd.Series(img_oof).corr(pd.Series(y))), 3))

# %% [markdown]
# ## Metrics and baselines

# %%
def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")

def to_class(score, cuts):
    return np.digitize(score, cuts)

def fit_cuts(score, target):
    """Thresholds on expected class that maximise QWK (coordinate search, fit on OOF)."""
    cuts = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(3):
        for i in range(4):
            lo = cuts[i - 1] + 0.01 if i else 0
            hi = cuts[i + 1] - 0.01 if i < 3 else 4
            grid = np.linspace(lo, hi, 60)
            cuts[i] = max(grid, key=lambda c: qwk(target, to_class(score, np.r_[cuts[:i], c, cuts[i + 1:]])))
    return cuts

def summarize(oof, cuts=None):
    s = oof @ np.arange(5)
    cuts = fit_cuts(s, y) if cuts is None else cuts
    return dict(qwk=qwk(y, to_class(s, cuts)), acc=accuracy_score(y, oof.argmax(1)), logloss=log_loss(y, oof))

def expected_days(proba, days=CLASS_DAYS):
    return proba @ np.array(days)

results = {}
prior = np.bincount(y) / len(y)
results["majority class"] = dict(qwk=0.0, acc=accuracy_score(y, np.full_like(y, prior.argmax())),
                                 logloss=log_loss(y, np.tile(prior, (len(y), 1))))

lr_oof = np.zeros((len(df), 5))
Xlr = X.fillna(X.mean())
for tr, va in folds:
    sc = StandardScaler().fit(Xlr.iloc[tr])
    lr = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(Xlr.iloc[tr]), y[tr])
    lr_oof[va] = lr.predict_proba(sc.transform(Xlr.iloc[va]))
results["logistic regression (all features)"] = summarize(lr_oof)

# %% [markdown]
# ## Main model: LightGBM multiclass with photo dropout
#
# In the app a rescuer may not upload a photo. Each training fold is therefore duplicated with the photo
# features blanked (NaN), so one model serves both cases. We report QWK with and without the photo.

# %%
PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=24,
              min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=2.0, verbose=-1, seed=SEED)

def mask_photo(frame):
    return frame.assign(**{c: np.nan for c in PHOTO_COLS})

def with_dropout(frame, target):
    return pd.concat([frame, mask_photo(frame)], ignore_index=True), np.r_[target, target]

gbm_oof, gbm_oof_nophoto, best_iters = np.zeros((len(df), 5)), np.zeros((len(df), 5)), []
for tr, va in folds:
    Xa, ya = with_dropout(X.iloc[tr], y[tr])
    m = lgb.train(PARAMS, lgb.Dataset(Xa, ya), 4000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    gbm_oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    gbm_oof_nophoto[va] = m.predict(mask_photo(X.iloc[va]), num_iteration=m.best_iteration)
    best_iters.append(m.best_iteration)
gbm_score = gbm_oof @ np.arange(5)
cuts = fit_cuts(gbm_score, y)
fold_qwk = [qwk(y[va], to_class(gbm_score[va], cuts)) for _, va in folds]
results["LightGBM + photo (CareFund)"] = {**summarize(gbm_oof, cuts), "qwk_fold_std": float(np.std(fold_qwk))}
results["same model, no photo uploaded"] = summarize(gbm_oof_nophoto)

def cv_plain(frame):
    oof = np.zeros((len(df), 5))
    for (tr, va), it in zip(folds, best_iters):
        oof[va] = lgb.train(PARAMS, lgb.Dataset(frame.iloc[tr], y[tr]), it).predict(frame.iloc[va])
    return oof

v1_oof = cv_plain(X[NO_PHOTO])
results["ablation: no photo features at all (v1 model)"] = summarize(v1_oof)
results["ablation: no text score"] = summarize(cv_plain(X.drop(columns=["text_score"])))
results["ablation: photo, no photo-appeal"] = summarize(cv_plain(X.drop(columns=["photo_appeal"])))

ug_oof = np.zeros((len(df), 5))
for (tr, va), it in zip(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y), best_iters):
    ug_oof[va] = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), it).predict(X.iloc[va])
results["leakage check: ungrouped CV"] = summarize(ug_oof)

res = pd.DataFrame(results).T
print(res.round(4))

# %% [markdown]
# ## Is "expected days" trustworthy? Calibration + error analysis

# %%
p4 = gbm_oof[:, 4]
bins = pd.qcut(p4, 10, duplicates="drop")
calib = pd.DataFrame({"pred": p4, "obs": (y == 4).astype(float)}).groupby(bins, observed=True).mean()
print("calibration of P(not adopted in 100 days):\n", calib.round(3))

ed = expected_days(gbm_oof)
true_days = np.array(CLASS_DAYS)[y]
err = pd.DataFrame({"type": np.where(df.Type == 1, "dog", "cat"),
                    "age": pd.cut(df.Age, [-1, 3, 12, 60, 999], labels=["<=3m", "4-12m", "1-5y", ">5y"]),
                    "photos": pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 99], labels=["0", "1-2", "3-5", "6+"]),
                    "appeal": pd.qcut(appeal, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]),
                    "abs_err_days": np.abs(ed - true_days), "y": y, "pred": to_class(gbm_score, cuts)})
seg = []
for col in ["type", "age", "photos", "appeal"]:
    for k, g in err.groupby(col, observed=True):
        seg.append(dict(segment=f"{col}={k}", n=len(g), qwk=qwk(g.y, g.pred), mae_days=g.abs_err_days.mean(),
                        mean_true_class=g.y.mean()))
seg = pd.DataFrame(seg)
print(seg.round(3))
print(pd.crosstab(y, to_class(gbm_score, cuts), rownames=["true"], colnames=["pred"]))
mae_model = np.abs(ed - true_days).mean()
mae_nophoto = np.abs(expected_days(gbm_oof_nophoto) - true_days).mean()
mae_prior = np.abs(expected_days(np.tile(prior, (len(y), 1))) - true_days).mean()
print(f"expected-days MAE: model {mae_model:.1f} | no photo {mae_nophoto:.1f} | prior-only {mae_prior:.1f}")

# %% [markdown]
# ## How sure are we? Rescuer-level bootstrap, calibrated wait ranges, subgroup calibration
#
# 1. **Bootstrap over rescuers.** Listings from one rescuer are correlated, so we resample *rescuers* (not rows)
#    1,000 times and report 95% intervals for QWK and for each paired gain. Thresholds are held fixed per model.
# 2. **Calibrated wait range.** The app shows a likely range, not just a point. From each pet's predicted
#    distribution we take the bands between the a and 1-a quantiles, with a chosen so that 80% of held-out pets
#    fall inside. a is tuned on four folds and checked on the fifth, so reported coverage is honest.
# 3. **Calibration by subgroup.** P(still waiting at day 100), predicted vs observed, for species, age and photos.

# %%
def fast_qwk(a, b, k=5):
    O = np.bincount(a * k + b, minlength=k * k).reshape(k, k).astype(float)
    W = (np.arange(k)[:, None] - np.arange(k)[None]) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()

rng = np.random.default_rng(SEED)
_, ginv = np.unique(groups, return_inverse=True)
rows_of = pd.Series(np.arange(len(y))).groupby(ginv).apply(np.array).values
preds = {name: to_class(o @ np.arange(5), fit_cuts(o @ np.arange(5), y)) for name, o in
         [("carefund", gbm_oof), ("no_photo", gbm_oof_nophoto), ("v1", v1_oof), ("logreg", lr_oof)]}
boot = []
for _ in range(1000):
    idx = np.concatenate(rows_of[rng.integers(0, len(rows_of), len(rows_of))])
    boot.append({k: fast_qwk(y[idx], v[idx]) for k, v in preds.items()})
boot = pd.DataFrame(boot)
ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
pt = {k: fast_qwk(y, v) for k, v in preds.items()}
bootstrap = {
    "qwk_carefund": {"point": round(pt["carefund"], 4), "ci95": ci(boot.carefund)},
    "gain_photo_same_model": {"point": round(pt["carefund"] - pt["no_photo"], 4), "ci95": ci(boot.carefund - boot.no_photo),
                              "p_le_0": float((boot.carefund <= boot.no_photo).mean())},
    "gain_vs_v1": {"point": round(pt["carefund"] - pt["v1"], 4), "ci95": ci(boot.carefund - boot.v1),
                   "p_le_0": float((boot.carefund <= boot.v1).mean())},
    "gain_vs_logreg": {"point": round(pt["carefund"] - pt["logreg"], 4), "ci95": ci(boot.carefund - boot.logreg),
                       "p_le_0": float((boot.carefund <= boot.logreg).mean())},
}
print(json.dumps(bootstrap, indent=1))

BAND_LO, BAND_HI = np.array([0, 1, 8, 31, 100]), np.array([0, 7, 30, 90, CLASS_DAYS[4]])
def band_interval(proba, a):
    cdf = np.cumsum(proba, 1)
    return (cdf >= a - 1e-9).argmax(1), (cdf >= 1 - a - 1e-9).argmax(1)
def coverage(proba, target, a):
    lo, hi = band_interval(proba, a)
    return float(((target >= lo) & (target <= hi)).mean())
A_GRID = np.round(np.arange(0.01, 0.40, 0.005), 3)
def tune_a(proba, target, level):
    ok = [a for a in A_GRID if coverage(proba, target, a) >= level]
    return max(ok) if ok else A_GRID[0]
intervals = {}
for level in (0.5, 0.8):
    held = []
    for k, (_, va) in enumerate(folds):
        rest = np.concatenate([v for j, (_, v) in enumerate(folds) if j != k])
        a_k = tune_a(gbm_oof[rest], y[rest], level)
        held.append(coverage(gbm_oof[va], y[va], a_k))
    a_all = tune_a(gbm_oof, y, level)
    lo, hi = band_interval(gbm_oof, a_all)
    intervals[str(level)] = {"a": float(a_all), "held_out_coverage": round(float(np.mean(held)), 4),
                             "held_out_coverage_by_fold": [round(c, 4) for c in held],
                             "mean_width_days": round(float((BAND_HI[hi] - BAND_LO[lo]).mean()), 1),
                             "mean_bands": round(float((hi - lo + 1).mean()), 2)}
print(json.dumps(intervals, indent=1))

grp = pd.DataFrame({"pred": gbm_oof[:, 4], "obs": (y == 4).astype(float), "species": err["type"].astype(str),
                    "age": err["age"].astype(str), "photos": err["photos"].astype(str)})
sub_calib = pd.concat([grp.groupby(c, observed=True)[["pred", "obs"]].mean().assign(n=grp.groupby(c).size())
                       .rename(index=lambda v, c=c: f"{c}={v}") for c in ["species", "age", "photos"]])
print("P(still waiting at day 100), predicted vs observed:\n", sub_calib.round(3))

# %% [markdown]
# ## What drives a long stay? (SHAP on the 100+ day class)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
shap_m = lgb.train(PARAMS, lgb.Dataset(*with_dropout(X, y)), int(np.mean(best_iters)))
contrib = shap_m.predict(X, pred_contrib=True).reshape(len(X), 5, len(FEATURES) + 1)[:, 4, :-1]
shap_tab = pd.DataFrame({"mean_abs_shap": np.abs(contrib).mean(0),
                         "corr_value_vs_shap": [pd.Series(X[f].values).corr(pd.Series(contrib[:, i]), method="spearman")
                                                for i, f in enumerate(FEATURES)]}, index=FEATURES)
shap_tab = shap_tab.sort_values("mean_abs_shap", ascending=False)
print(shap_tab.head(12).round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
top = shap_tab.head(12)[::-1]
ax[0].barh(top.index, top.mean_abs_shap, color=["#c2410c" if c > 0 else "#0f766e" for c in top.corr_value_vs_shap])
ax[0].set_title("Drivers of a 100+ day stay (mean |SHAP|)\norange: higher value -> longer stay, teal: shorter")
ax[1].plot([0, 1], [0, 1], ls="--", c="grey")
ax[1].plot(calib.pred, calib.obs, "o-", c="#0f766e", label="all pets (deciles)")
for c, mk in [("species=cat", "s"), ("species=dog", "^")]:
    ax[1].plot(sub_calib.loc[c, "pred"], sub_calib.loc[c, "obs"], mk, ms=9, label=c)
ax[1].set_xlabel("predicted P(still waiting at day 100)"); ax[1].set_ylabel("observed"); ax[1].legend()
ax[1].set_title("Calibration (out-of-fold)")
fig.tight_layout(); fig.savefig(REPORT / "validation.png", dpi=130); plt.show()

# %% [markdown]
# ## Final fit on all data and export for the browser

# %%
vec, rm = fit_text(df["desc"], y)
breed_table, breed_prior = smoothed_mean(breed_key, y)
img_model = Ridge(alpha=IMG_ALPHA).fit(Z[has_photo], y[has_photo])
n_iter = int(np.mean(best_iters))
Xa, ya = with_dropout(X, y)                      # OOF stacked scores, same distribution as serving
final = lgb.train(PARAMS, lgb.Dataset(Xa, ya), n_iter)

imp = pd.Series(final.feature_importance("gain"), FEATURES).sort_values(ascending=False)
print("importance (gain share):\n", (imp / imp.sum()).round(3))

terms = [None] * len(vec.vocabulary_)
for t, i in vec.vocabulary_.items():
    terms[i] = t
MISSING = {"None": 0, "Zero": 1, "NaN": 2}

def slim(node):
    if "leaf_value" in node:
        return round(node["leaf_value"], 6)
    assert node["decision_type"] == "<="
    flags = int(node["default_left"]) | (MISSING[node["missing_type"]] << 1)
    out = [node["split_feature"], round(float(node["threshold"]), 6), slim(node["left_child"]), slim(node["right_child"])]
    return out + [flags] if flags else out

dump = final.dump_model()
trees = [slim(t["tree_structure"]) for t in dump["tree_info"]]
r6 = lambda a: [round(float(v), 8) for v in a]
raw_intercept = lambda m: float(m.intercept_ - np.sum(m.coef_ * EMB_MU / EMB_SD))   # standardisation folded in
model = {
    "version": 2,
    "features": FEATURES,
    "num_class": 5,
    "trees": trees,
    "cuts": [round(float(c), 4) for c in cuts],
    "class_days": CLASS_DAYS,
    "text": {"token": TOKEN, "ngram": [1, 2], "terms": terms, "idf": [round(float(v), 5) for v in vec.idf_],
             "coef": r6(rm.coef_), "intercept": float(rm.intercept_)},
    "photo": {"onnx": f"model/photo_{TAG}.onnx", "backbone": BACKBONE, "size": SIZE, "dim": int(Z1.shape[1]),
              "adopt_coef": r6(img_model.coef_ / EMB_SD), "adopt_intercept": raw_intercept(img_model),
              "paw_coef": r6(paw_model.coef_ / EMB_SD), "paw_intercept": raw_intercept(paw_model),
              "paw_percentiles": r6(appeal_pct)},
    "breed_te": {k: round(v, 4) for k, v in breed_table.items()}, "breed_prior": round(float(breed_prior), 4),
    "interval": {"a50": intervals["0.5"]["a"], "a80": intervals["0.8"]["a"],
                 "cov50": intervals["0.5"]["held_out_coverage"], "cov80": intervals["0.8"]["held_out_coverage"],
                 "band_lo": BAND_LO.tolist(), "band_hi": BAND_HI.tolist()},
    "bootstrap": bootstrap,
    "metrics": {k: {kk: round(float(vv), 4) for kk, vv in v.items() if pd.notna(vv)} for k, v in results.items()},
    "mae_days": {"model": round(float(mae_model), 2), "no_photo": round(float(mae_nophoto), 2), "prior": round(float(mae_prior), 2)},
    "pawpularity": {"rmse": round(paw_rmse, 3), "rmse_mean_only": round(paw_base, 3)},
}
(OUT / "model.json").write_text(json.dumps(model, separators=(",", ":")))

# Export the photo CNN to ONNX: fp16-stored weights, fp32 compute (int8 quantisation destroyed accuracy)
try:
    import onnx
except ImportError:                       # some Kaggle images lack it
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=True)
    import onnx
from onnx import numpy_helper, helper, TensorProto
fp32_path = EMB / f"{TAG}.onnx"
if not fp32_path.exists():
    export_kw = dict(input_names=["image"], output_names=["embedding"],
                     dynamic_axes={"image": {0: "n"}, "embedding": {0: "n"}}, opset_version=17)
    try:
        torch.onnx.export(Embedder().eval(), torch.rand(1, 3, SIZE, SIZE), fp32_path, dynamo=False, **export_kw)
    except TypeError:                     # older torch without the dynamo flag
        torch.onnx.export(Embedder().eval(), torch.rand(1, 3, SIZE, SIZE), fp32_path, **export_kw)
om = onnx.load(fp32_path)
casts = []
for init in list(om.graph.initializer):
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.size >= 256:
        om.graph.initializer.remove(init)
        om.graph.initializer.append(numpy_helper.from_array(arr.astype(np.float16), init.name + "_f16"))
        casts.append(helper.make_node("Cast", [init.name + "_f16"], [init.name], to=TensorProto.FLOAT))
for c in reversed(casts):
    om.graph.node.insert(0, c)
for old in OUT.glob("photo_*.onnx"):
    old.unlink()
onnx.save(om, OUT / f"photo_{TAG}.onnx")

# Golden cases: browser implementation must reproduce these (tests/parity.test.js)
rng = np.random.default_rng(0)
idx = rng.choice(np.where(has_photo)[0], 20, replace=False)
gold_text = rm.predict(vec.transform(df["desc"].iloc[idx]))
Xg = X.iloc[idx].copy()
Xg["text_score"] = gold_text
Xg["breed_te"] = breed_key.iloc[idx].map(breed_table).fillna(breed_prior).values
Xg["image_score"] = img_model.predict(Z[idx])
Xg["photo_appeal"] = paw_model.predict(Z[idx])
fields = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
          "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "PhotoAmt", "VideoAmt"]
gold = []
for j, (i, t, pf, pn) in enumerate(zip(idx, gold_text, final.predict(Xg), final.predict(mask_photo(Xg)))):
    row = {c: float(df.iloc[i][c]) for c in fields}
    row["Name"] = df.Name.iloc[i] if isinstance(df.Name.iloc[i], str) else ""
    row["Description"] = df.Description.iloc[i] if isinstance(df.Description.iloc[i], str) else ""
    gold.append({"row": row, "text_score": float(t), "embedding": r6(Z_raw[i]), "appeal": float(Xg.photo_appeal.iloc[j]),
                 "proba": pf.tolist(), "proba_no_photo": pn.tolist(), "pet_id": df.PetID.iloc[i]})
(ROOT / "tests").mkdir(exist_ok=True)
(ROOT / "tests/golden.json").write_text(json.dumps(gold))

res.round(4).to_csv(REPORT / "metrics.csv")
seg.round(4).to_csv(REPORT / "segments.csv", index=False)
calib.round(4).to_csv(REPORT / "calibration.csv")
sub_calib.round(4).to_csv(REPORT / "calibration_subgroups.csv")
shap_tab.round(4).to_csv(REPORT / "shap_long_stay.csv")
(REPORT / "uncertainty.json").write_text(json.dumps({"bootstrap": bootstrap, "intervals": intervals}, indent=1))
print("model.json KB:", round((OUT / "model.json").stat().st_size / 1024), "| trees:", len(trees),
      "| photo onnx KB:", round((OUT / f"photo_{TAG}.onnx").stat().st_size / 1024))
