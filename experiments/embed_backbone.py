"""Embed adoption photo 1 + Pawpularity photos with a timm backbone (CPU). python experiments/embed_backbone.py <timm_name> <tag>
Same preprocessing as the app: centre square crop -> 224 bilinear -> RGB/255, normalisation inside the model.
"""
import sys, time, numpy as np, pandas as pd, torch, timm
from pathlib import Path
from PIL import Image

name, tag = sys.argv[1], sys.argv[2]
RAW = Path("data/raw"); SIZE = 224
torch.set_num_threads(12)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = timm.create_model(name, pretrained=True, num_classes=0, img_size=SIZE) if "vit" in name else \
                 timm.create_model(name, pretrained=True, num_classes=0)
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
    def forward(self, x): return self.m((x - self.mean) / self.std)

def load(p):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)

class DS(torch.utils.data.Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return load(self.p[i])

@torch.inference_mode()
def embed(paths, out):
    if Path(out).exists(): print("cached", out); return
    net = Net().eval(); res, t = [], time.time()
    for i, b in enumerate(torch.utils.data.DataLoader(DS(paths), batch_size=64, num_workers=4)):
        res.append(net(b).numpy())
        if i % 20 == 0: print(f"{out}: {i * 64}/{len(paths)} {time.time() - t:.0f}s", flush=True)
    np.save(out, np.concatenate(res).astype(np.float32)); print("done", out, f"{time.time() - t:.0f}s", flush=True)

if __name__ == "__main__":
    ids = pd.read_csv("embeddings/adopt1_ids.csv", header=None)[0]
    embed([RAW / f"petfinder-adoption-prediction/train_images/{p}-1.jpg" for p in ids], f"embeddings/{tag}_adopt1.npy")
    paw = pd.read_csv(RAW / "petfinder-pawpularity-score/train.csv")
    embed([RAW / f"petfinder-pawpularity-score/train/{i}.jpg" for i in paw.Id], f"embeddings/{tag}_paw.npy")
