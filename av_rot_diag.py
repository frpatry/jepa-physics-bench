"""
COMBIEN DE ROTATIONS dans ses films ? (14 déc. 2026 ; instrument de mesure : angle et position des objets, jamais donnés au bébé)
Push-T demande de TOURNER le T. Pour chaque film de 16 images et chaque objet : de combien l'objet a-t-il tourné entre la première et la dernière image ?
  - objets d'un film AVEC contact / SANS contact (repère : ce qui tourne tout seul) ;
  - parmi ceux qui ont tourné : « sur place » (centre déplacé de moins de 2 px) ou en étant poussé ;
  - par forme (SHAPE ; 3 = T).
Compare contour = 0 et --contour.   python av_rot_diag.py --ckpt .../bebe5loc_0e_70k.pt --vary 0.5 --contour 0.5
"""
import argparse, numpy as np, torch
from av_phase0 import H
from av_world0 import gen_world0

p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--contour", type=float, default=0.5); p.add_argument("--n", type=int, default=2000); p.add_argument("--chain", type=float, default=0.0); p.add_argument("--out", default="")
a = p.parse_args(); cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]; T = int(cfg.get("T", 16))
wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; wkw["vary"] = a.vary
print(f"monde du bébé {wkw} | films de {T} images, {a.n} films par cas", flush=True)
for c, ch in ((0.0, 0.0), (a.contour, 0.0)) + (((a.contour, a.chain),) if a.chain > 0 else ()):
    w = gen_world0(a.n, "0e", T, H, seed=880_000, contour=c, chain=ch, **wkw); PO, AN, NO, TS, SH = w["POS"] * H, w["ANG"], w["NOBJ"], w["TSRC"], np.asarray(w["SHAPE"])
    R = []                                                             # (contact dans le film, rotation en degrés, déplacement en px, forme, rotation pendant les 8 premières images)
    for i in range(a.n):
        ct = bool((TS[i] > 0).any())
        for k in range(int(NO[i])):
            if not np.isfinite(AN[i, :, k]).all(): continue
            sh = int(SH[i, k]) if SH.ndim == 2 else -1
            R.append((ct, abs(float(AN[i, -1, k] - AN[i, 0, k])) * 180 / np.pi, float(np.linalg.norm(PO[i, -1, k] - PO[i, 0, k])), sh))
    R = np.array(R, np.float64); print(f"\n=== contour = {c}, chain = {ch} : {a.n} films, {len(R)} objets (films avec contact : {np.mean([(TS[i] > 0).any() for i in range(a.n)]):.0%})")
    for nm, m in (("films AVEC contact", R[:, 0] > 0), ("films SANS contact (repère)", R[:, 0] == 0)):
        q = R[m]
        if not len(q): continue
        print(f"   {nm:>28s} : {len(q)} objets | rotation médiane {np.median(q[:, 1]):.1f}°, moyenne {q[:, 1].mean():.1f}° | > 10° : {np.mean(q[:, 1] > 10):.1%} | > 30° : {np.mean(q[:, 1] > 30):.1%} | > 60° : {np.mean(q[:, 1] > 60):.1%} | > 90° : {np.mean(q[:, 1] > 90):.1%}")
        t = q[q[:, 1] > 30]
        if len(t): print(f"   {'':>28s}   parmi ceux qui tournent de plus de 30° : sur place (centre < 2 px) {np.mean(t[:, 2] < 2):.0%} | centre déplacé de {np.median(t[:, 2]):.1f} px (médiane)")
    q = R[R[:, 0] > 0]
    for s_ in sorted(set(q[:, 3].astype(int))): t = q[q[:, 3] == s_]; print(f"   forme {s_} (avec contact) : {len(t)} objets | > 30° : {np.mean(t[:, 1] > 30):.1%} | > 60° : {np.mean(t[:, 1] > 60):.1%}", flush=True)
    if ch > 0 and a.out:                                               # planche : des films du jeu enchaîné où un objet a tourné de plus de 45°, et des films pris au hasard
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        big = [i for i in range(a.n) if np.nanmax(np.abs(AN[i, -1] - AN[i, 0])) * 180 / np.pi > 45][:6]; sel = big + list(range(6)); fig, ax = plt.subplots(len(sel), T, figsize=(T * 0.9, len(sel) * 0.95), squeeze=False)
        for r_, i in enumerate(sel):
            for t in range(T): ax[r_, t].imshow(np.clip(w["X"][i, t], 0, 1)); ax[r_, t].axis("off")
        fig.subplots_adjust(0, 0, 1, 1, 0.03, 0.03); fig.savefig(a.out, dpi=70); print(f"planche ({len(big)} films avec rotation > 45°, puis 6 films au hasard) : {a.out}")
