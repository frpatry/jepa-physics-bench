"""
QUE FAIT LA MAIN DANS SES FILMS QUAND L'OBJET NE BOUGE PAS ? (14 déc. 2026 ; instrument de mesure : positions de la main et des objets, jamais données au bébé)
Au jeu, quand l'objet est déjà sur le but, l'image de début et l'image de fin se ressemblent. Que lui ont montré ses films d'entraînement dans ce cas
(aucun objet déplacé entre la première et la dernière image) ? La main reste-t-elle tranquille, ou va-t-elle vers l'objet ?
Pour chaque film de 16 images : l'objet LE PLUS PROCHE de la main au début ; écart main–contact au début, au plus près, à la fin ; chemin de la main.
python av_still_diag.py --ckpt .../bebe5loc_0e_70k.pt --vary 0.5 --contour 0.5 --chain 0.5
"""
import argparse, numpy as np, torch
from av_phase0 import H
from av_world0 import gen_world0

p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--contour", type=float, default=0.5); p.add_argument("--chain", type=float, default=0.5); p.add_argument("--n", type=int, default=3000); p.add_argument("--repos", type=float, default=0.0)
a = p.parse_args(); cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]; T = int(cfg.get("T", 16))
wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; wkw["vary"] = a.vary
print(f"monde du bébé {wkw} | films de {T} images, {a.n} films par cas", flush=True)
for c, ch, rp in ((a.contour, 0.0, 0.0), (a.contour, a.chain, 0.0)) + (((a.contour, 0.0, a.repos),) if a.repos > 0 else ()):
    w = gen_world0(a.n, "0e", T, H, seed=881_000, contour=c, chain=ch, repos=rp, **wkw); PO, HA, NO, RHh, SH = w["POS"] * H, w["HAND"] * H, w["NOBJ"], np.asarray(w["RH"]) * H, np.asarray(w["SHAPE"])
    R = []                                                             # déplacement max des objets | écart au contact : début, au plus près, fin | chemin de la main | déplacement net de la main | déplacement de l'objet le plus proche
    for i in range(a.n):
        N = int(NO[i])
        if N == 0 or not np.isfinite(PO[i, :, :N]).all() or not np.isfinite(HA[i]).all(): continue
        mv = np.linalg.norm(PO[i, -1, :N] - PO[i, 0, :N], axis=-1); k = int(np.argmin(np.linalg.norm(PO[i, 0, :N] - HA[i, 0], axis=-1)))
        rc = 4.0 + RHh[i]                                              # contact ≈ rayon moyen d'un objet (4 px) + rayon de la main : repère grossier, le même pour tous les films
        g = np.linalg.norm(PO[i, :, k] - HA[i], axis=-1) - rc
        R.append((mv.max(), g[0], g.min(), g[-1], np.linalg.norm(np.diff(HA[i], axis=0), axis=-1).sum(), np.linalg.norm(HA[i, -1] - HA[i, 0]), mv[k]))
    R = np.array(R); print(f"\n=== contour = {c}, chain = {ch}, repos = {rp} : {len(R)} films avec au moins un objet | films où AUCUN objet n'a bougé (< 0,3 px) : {np.mean(R[:, 0] < 0.3):.0%} | un objet a bougé de 0,3 à 2 px : {np.mean((R[:, 0] >= 0.3) & (R[:, 0] < 2)):.0%} | de plus de 2 px : {np.mean(R[:, 0] >= 2):.0%}")
    for nm, m in (("AUCUN objet n'a bougé (< 0,3 px)", R[:, 0] < 0.3), ("un objet a bougé de 0,3 à 2 px", (R[:, 0] >= 0.3) & (R[:, 0] < 2)), ("un objet a bougé de plus de 2 px", R[:, 0] >= 2)):
        print(f"   {nm}")
        for nh, mh in (("main COLLÉE au début (< 1,5 px du contact)", R[:, 1] < 1.5), ("main à 1,5–5 px du contact au début", (R[:, 1] >= 1.5) & (R[:, 1] < 5)), ("main plus loin au début", R[:, 1] >= 5)):
            q = R[m & mh]
            if len(q) < 10: print(f"      {nh:>42s} : {len(q)} films (trop peu)"); continue
            print(f"      {nh:>42s} : {len(q):4d} films | chemin de la main {q[:, 4].mean():4.1f} px (déplacement net {q[:, 5].mean():4.1f} px ; presque immobile, net < 1 px : {np.mean(q[:, 5] < 1):.0%}) | écart au contact : début {q[:, 1].mean():+.1f}, au plus près {q[:, 2].mean():+.1f}, fin {q[:, 3].mean():+.1f} px"
                  f" | la main finit PLUS PRÈS de l'objet (de plus de 1 px) : {np.mean(q[:, 3] < q[:, 1] - 1):.0%}, plus loin : {np.mean(q[:, 3] > q[:, 1] + 1):.0%} | elle arrive au contact (< 0,5 px) à un moment : {np.mean(q[:, 2] < 0.5):.0%}", flush=True)
