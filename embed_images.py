"""Embed pet photos with a small ImageNet CNN that can also run in the browser (ONNX).

Preprocessing is deliberately simple so the browser can copy it exactly:
centre square crop -> resize 224x224 (bilinear) -> RGB/255 -> ImageNet mean/std (normalisation lives inside the ONNX graph).
Outputs embeddings/<backbone>_{adopt1,adopt2,paw}.npy plus id lists.
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
BACKBONE = sys.argv[2] if len(sys.argv) > 2 else "efficientnet_b0"
RAW = ROOT / "data/raw"
OUT = ROOT / "embeddings"
OUT.mkdir(exist_ok=True)
SIZE = 224


class Embedder(torch.nn.Module):
    """uint8-range RGB in [0,1], NCHW -> L2-free pooled features. Normalisation included so JS only scales by 1/255."""
    def __init__(self, name):
        super().__init__()
        if name == "efficientnet_b0":
            m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
        elif name == "mobilenet_v3_large":
            m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2")
        else:
            raise ValueError(name)
        self.features, self.pool = m.features, torch.nn.AdaptiveAvgPool2d(1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.pool(self.features((x - self.mean) / self.std)).flatten(1)


def load(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


class DS(torch.utils.data.Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return load(self.paths[i])


@torch.inference_mode()
def embed(model, paths, tag):
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=64, num_workers=8)
    out, t = [], time.time()
    for i, b in enumerate(dl):
        out.append(model(b).numpy().astype(np.float32))
        if i % 40 == 0: print(f"  {tag}: {i * 64}/{len(paths)} {time.time() - t:.0f}s", flush=True)
    return np.concatenate(out)


if __name__ == "__main__":
    torch.set_num_threads(12)
    model = Embedder(BACKBONE).eval()
    tr = pd.read_csv(RAW / "petfinder-adoption-prediction/train/train.csv")
    img_dir = RAW / "petfinder-adoption-prediction/train_images"
    for k in (1, 2):
        ids = [p for p in tr.PetID if (img_dir / f"{p}-{k}.jpg").exists()]
        np.save(OUT / f"{BACKBONE}_adopt{k}.npy", embed(model, [img_dir / f"{p}-{k}.jpg" for p in ids], f"adopt{k}"))
        pd.Series(ids).to_csv(OUT / f"adopt{k}_ids.csv", index=False, header=False)
    paw = pd.read_csv(RAW / "petfinder-pawpularity-score/train.csv")
    np.save(OUT / f"{BACKBONE}_paw.npy", embed(model, [RAW / f"petfinder-pawpularity-score/train/{i}.jpg" for i in paw.Id], "paw"))
    paw.Id.to_csv(OUT / "paw_ids.csv", index=False, header=False)

    # Export the embedder to ONNX for the browser
    onnx_path = ROOT / f"embeddings/{BACKBONE}.onnx"
    torch.onnx.export(model, torch.rand(1, 3, SIZE, SIZE), onnx_path, input_names=["image"], output_names=["embedding"],
                      dynamic_axes={"image": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    print("done", BACKBONE)
