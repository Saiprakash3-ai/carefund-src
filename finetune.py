# %% [markdown]
# # CareFund — multi-task fine-tuning of the photo network
#
# One EfficientNet-B0 backbone, two heads:
# * **adoption head**: AdoptionSpeed (0–4) from the main listing photo
# * **appeal head**: Pawpularity (0–100) from the Pawpularity photos
#
# Out-of-fold predictions use the *same* rescuer-grouped folds as the main model, so the stacked
# LightGBM never sees a score from a network trained on its own validation rescuers.
# The final network (trained on everything) is exported to ONNX for the browser: same input as before
# (224×224 RGB in [0,1], centre square crop), outputs `[adopt_score, appeal]`.

# %%
import os, sys, time, math, json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torchvision
from torchvision.transforms import v2 as T
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, KFold

hits = sorted(Path("/kaggle/input").glob("**/petfinder-adoption-prediction/train/train.csv")) if Path("/kaggle/input").exists() else []
if hits:
    RAW, OUT = hits[0].parents[2], Path("/kaggle/working")
else:
    RAW, OUT = Path("data/raw"), Path("finetune")
OUT.mkdir(exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED, N_FOLDS, EPOCHS, BS, SIZE = 42, 5, int(os.environ.get("EPOCHS", 6)), 64, 224
QUICK = os.environ.get("QUICK") == "1"          # local smoke test on a tiny subset
print("device", DEV, "| data", RAW)

ad = pd.read_csv(RAW / "petfinder-adoption-prediction/train/train.csv")
y_all = ad.AdoptionSpeed.values
folds_ad = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(ad, y_all, ad.RescuerID))
img_dir = RAW / "petfinder-adoption-prediction/train_images"
has = np.array([(img_dir / f"{p}-1.jpg").exists() for p in ad.PetID])
paw = pd.read_csv(RAW / "petfinder-pawpularity-score/train.csv")
folds_paw = list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(paw))
ad_paths = np.array([str(img_dir / f"{p}-1.jpg") for p in ad.PetID])
paw_paths = np.array([str(RAW / f"petfinder-pawpularity-score/train/{i}.jpg") for i in paw.Id])
if QUICK:
    EPOCHS = 1

# %%
def square(im):
    w, h = im.size; s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))

train_tf = T.Compose([T.Resize((256, 256), antialias=True), T.RandomResizedCrop(SIZE, scale=(0.6, 1.0), antialias=True),
                      T.RandomHorizontalFlip(), T.ColorJitter(0.15, 0.15, 0.1)])
eval_tf = T.Resize((SIZE, SIZE), antialias=True)       # matches the browser: centre square -> 224

class DS(torch.utils.data.Dataset):
    """task 0 = adoption (target y/4), task 1 = pawpularity (target /100)"""
    def __init__(self, paths, targets, tasks, train):
        self.p, self.t, self.k, self.train = paths, targets.astype(np.float32), tasks.astype(np.int64), train
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        im = square(Image.open(self.p[i]).convert("RGB"))
        x = torchvision.transforms.functional.pil_to_tensor(im)
        x = (train_tf if self.train else eval_tf)(x).float() / 255.0
        return x, self.t[i], self.k[i]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.features, self.pool = m.features, nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(1280, 2)                   # [adoption, appeal]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        f = self.pool(self.features((x - self.mean) / self.std)).flatten(1)
        return self.head(self.drop(f))

class Export(nn.Module):
    """Browser-facing outputs in natural units: adoption score on the 0-4 scale, appeal on 0-100."""
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x):
        o = self.net(x)
        return torch.stack([o[:, 0] * 4.0, o[:, 1] * 100.0], 1)

def loader(paths, targets, tasks, train):
    return torch.utils.data.DataLoader(DS(paths, targets, tasks, train), batch_size=BS, shuffle=train,
                                       num_workers=0 if os.name == "nt" else 4, pin_memory=DEV == "cuda",
                                       drop_last=train, persistent_workers=os.name != "nt")

def train_model(paths, targets, tasks):
    torch.manual_seed(SEED)
    net = Net().to(DEV)
    head_params = list(net.head.parameters())
    opt = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if not n.startswith("head")], "lr": 3e-4},
                             {"params": head_params, "lr": 1e-3}], weight_decay=1e-4)
    dl = loader(paths, targets, tasks, True)
    steps = EPOCHS * len(dl); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 1e-3], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    for ep in range(EPOCHS):
        net.train(); t0, tot = time.time(), 0.0
        for x, t, k in dl:
            x, t, k = x.to(DEV, non_blocking=True), t.to(DEV), k.to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                out = net(x)
            pred = out.float().gather(1, k[:, None]).squeeze(1)
            loss = nn.functional.mse_loss(pred, t)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{EPOCHS} loss {tot / len(dl):.4f} {time.time() - t0:.0f}s", flush=True)
    return net

@torch.inference_mode()
def predict(net, paths):
    net.eval(); outs = []
    dl = loader(paths, np.zeros(len(paths)), np.zeros(len(paths)), False)
    for x, _, _ in dl:
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            outs.append(net(x.to(DEV)).float().cpu().numpy())
    o = np.concatenate(outs)
    return o[:, 0] * 4.0, o[:, 1] * 100.0

# %% [markdown]
# ## Out-of-fold predictions (grouped folds, matching the main model)

# %%
img_oof = np.full(len(ad), np.nan); appeal_oof_ad = np.full(len(ad), np.nan); paw_oof = np.zeros(len(paw))
for f, ((atr, ava), (ptr, pva)) in enumerate(zip(folds_ad, folds_paw)):
    atr, ava = atr[has[atr]], ava[has[ava]]
    if QUICK: atr, ava, ptr, pva = atr[:256], ava[:64], ptr[:256], pva[:64]
    print(f"fold {f + 1}: {len(atr)} adoption + {len(ptr)} pawpularity photos", flush=True)
    net = train_model(np.r_[ad_paths[atr], paw_paths[ptr]],
                      np.r_[y_all[atr] / 4.0, paw.Pawpularity.values[ptr] / 100.0],
                      np.r_[np.zeros(len(atr)), np.ones(len(ptr))])
    img_oof[ava], appeal_oof_ad[ava] = predict(net, ad_paths[ava])
    paw_oof[pva] = predict(net, paw_paths[pva])[1]
    del net; torch.cuda.empty_cache() if DEV == "cuda" else None
    if QUICK: break

m = ~np.isnan(img_oof)
yp = paw.Pawpularity.values.astype(float)
pm = paw_oof != 0
report = {"corr_image_score_vs_adoption": float(np.corrcoef(img_oof[m], y_all[m])[0, 1]),
          "paw_rmse": float(np.sqrt(np.mean((paw_oof[pm] - yp[pm]) ** 2))), "paw_rmse_mean_only": float(np.std(yp)),
          "corr_appeal_vs_adoption": float(np.corrcoef(appeal_oof_ad[m], y_all[m])[0, 1]), "epochs": EPOCHS}
print(json.dumps(report, indent=1))
np.savez(OUT / "finetune_oof.npz", pet_id=ad.PetID.values, image_score=img_oof, appeal=appeal_oof_ad,
         paw_id=paw.Id.values, paw_oof=paw_oof)
(OUT / "finetune_report.json").write_text(json.dumps(report, indent=1))

# %% [markdown]
# ## Final network on all photos → ONNX for the browser

# %%
if not QUICK:
    a = np.where(has)[0]
    net = train_model(np.r_[ad_paths[a], paw_paths], np.r_[y_all[a] / 4.0, paw.Pawpularity.values / 100.0],
                      np.r_[np.zeros(len(a)), np.ones(len(paw))])
    net = net.float().cpu().eval()
    s_ad, s_paw = predict(net.to(DEV), ad_paths[a[:32]])
    net = net.cpu()
    exp = Export(net).eval()
    kw = dict(input_names=["image"], output_names=["scores"], dynamic_axes={"image": {0: "n"}, "scores": {0: "n"}}, opset_version=17)
    try:
        torch.onnx.export(exp, torch.rand(1, 3, SIZE, SIZE), OUT / "carefund_photo_mt.onnx", dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(exp, torch.rand(1, 3, SIZE, SIZE), OUT / "carefund_photo_mt.onnx", **kw)
    # in-sample scores on 32 photos for an ONNX/browser parity check
    np.savez(OUT / "finetune_check.npz", pet_id=ad.PetID.values[a[:32]], adopt=s_ad, appeal=s_paw)
    print("exported", (OUT / "carefund_photo_mt.onnx").stat().st_size // 1024, "KB")
