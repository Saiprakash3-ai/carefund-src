"""Frozen-embedding ridge vs fine-tuned multi-task EfficientNet (Kaggle GPU run), same grouped folds.
python experiments/exp_finetune.py <dir with finetune_oof.npz>"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "experiments")
import types
E = types.SimpleNamespace()  # reuse the setup half of exp_improve (folds, embeddings, cv)
exec(open("experiments/exp_improve.py").read().split('print("== photo variants"')[0], E.__dict__)
ft = np.load(sys.argv[1] + "/finetune_oof.npz", allow_pickle=True)
s = pd.Series(np.arange(len(ft["pet_id"])), index=ft["pet_id"])
pos = s.reindex(E.df.PetID).values; m = ~np.isnan(pos); p = pos[m].astype(int)
ft_img = np.full(len(E.df), np.nan); ft_img[m] = ft["image_score"][p]
ft_app = np.full(len(E.df), np.nan); ft_app[m] = ft["appeal"][p]
fr_img = E.img_oof(E.Z1, E.h1)
both = m & E.h1
print("pets with ft score:", m.sum(), "| corr ft vs frozen image score:", round(np.corrcoef(ft_img[both], fr_img[both])[0, 1], 3))
V = {
 "frozen (current)": E.X0.assign(image_score=fr_img, photo_appeal=E.a1),
 "fine-tuned": E.X0.assign(image_score=ft_img, photo_appeal=ft_app),
 "frozen + fine-tuned": E.X0.assign(image_score=fr_img, photo_appeal=E.a1, ft_image=ft_img, ft_appeal=ft_app),
}
for k, v in V.items(): print(k, E.cv(v), flush=True)
