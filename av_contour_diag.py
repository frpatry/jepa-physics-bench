"""
COMBIEN DE CONTOURNEMENTS dans ses films ? (13 déc. 2026 ; instrument de mesure : positions de la main et des objets, jamais données au bébé)
Pour chaque film de 16 images et chaque objet :
  - l'objet a-t-il BOUGÉ (> 2 px entre la première et la dernière image) ? Si oui, où était la main AU DÉPART par rapport à ce déplacement :
    derrière (il suffit de pousser), de côté, ou DEVANT (il a fallu faire le tour) ;
  - la main a-t-elle fait le TOUR de l'objet (plus d'un quart de tour autour de lui, à moins de 11 px) ? et l'objet a-t-il bougé ensuite (> 1 px) ?
Compare les films actuels (contour = 0) et les films du jeu avec contournement (--contour). Planche : quelques films du nouveau jeu.
  python av_contour_diag.py --ckpt .../bebe5loc_0e_70k.pt --vary 0.5 --contour 0.5 --out /kaggle/working/contour.png
"""
import argparse, numpy as np, torch
from av_phase0 import H
from av_world0 import gen_world0

p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--contour", type=float, default=0.5); p.add_argument("--n", type=int, default=2000); p.add_argument("--out", default="")
a = p.parse_args(); cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]; T = int(cfg.get("T", 16))
wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; wkw["vary"] = a.vary
nrm = lambda q: np.linalg.norm(q, axis=-1)
print(f"monde du bébé {wkw} | films de {T} images, {a.n} films par cas", flush=True)
for c in (0.0, a.contour):
    w = gen_world0(a.n, "0e", T, H, seed=880_000, contour=c, **wkw); HD, PO, NO, TS = w["HAND"] * H, w["POS"] * H, w["NOBJ"], w["TSRC"]
    n_o = mv = der = cot = dev = tour = tourp = 0; ftour = set(); fdev = set()
    for i in range(a.n):
        for k in range(int(NO[i])):
            n_o += 1; P = PO[i, :, k]; r = HD[i] - P; d = P[-1] - P[0]
            if nrm(d) > 2 and (TS[i] > 0).any():
                mv += 1; u = -r[0] / (nrm(r[0]) + 1e-9); cs = float(u @ d / nrm(d)); der += cs > 0.5; cot += abs(cs) <= 0.5; dev += cs < -0.5
                if cs < -0.5: fdev.add(i)
            near = nrm(r) < 11; al = np.unwrap(np.arctan2(r[:, 1], r[:, 0])); al = np.where(near, al, np.nan)
            if near.sum() < 3: continue
            lo = np.fmin.accumulate(np.where(near, al, np.inf)); hi = np.fmax.accumulate(np.where(near, al, -np.inf)); sw = hi - lo
            t1 = np.where(sw > np.pi / 2)[0]
            if len(t1): tour += 1; ftour.add(i); tourp += nrm(P[-1] - P[t1[0]]) > 1
    print(f"\n=== contour = {c} : {a.n} films, {n_o} objets")
    print(f"   objets qui ont BOUGÉ (> 2 px, film avec contact) : {mv} ({mv / n_o:.1%} des objets) | main au départ : DERRIÈRE {der / max(mv, 1):.0%}, de CÔTÉ {cot / max(mv, 1):.0%}, DEVANT {dev / max(mv, 1):.0%} (films avec un départ devant : {len(fdev) / a.n:.1%})")
    print(f"   la main fait plus d'un QUART DE TOUR autour d'un objet : {tour} fois ({len(ftour) / a.n:.1%} des films) | et l'objet bouge ensuite (> 1 px) : {tourp} ({tourp / max(tour, 1):.0%} de ces tours, {tourp / a.n:.1%} par film)", flush=True)
    if c > 0 and a.out:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sel = sorted(ftour)[:8]; fig, ax = plt.subplots(len(sel), T, figsize=(T * 0.9, len(sel) * 0.95), squeeze=False)
        for r_, i in enumerate(sel):
            for t in range(T): ax[r_, t].imshow(np.clip(w["X"][i, t], 0, 1)); ax[r_, t].axis("off")
        fig.subplots_adjust(0, 0, 1, 1, 0.03, 0.03); fig.savefig(a.out, dpi=70); print(f"planche : {a.out}")
