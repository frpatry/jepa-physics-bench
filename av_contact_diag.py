"""
QUAND IL TOUCHE UN OBJET DANS SES FILMS, DE COMBIEN L'OBJET BOUGE-T-IL ? (24 déc. 2026 ; instrument de mesure : positions, jamais données au bébé)
Question (user + test de dosage du 24 déc. : plancher de poussée d'environ 3 px au jeu) : a-t-il vu des PETITES poussées, des contacts qui déplacent à peine l'objet ?
Pour chaque film de jeu libre (monde de l'entraînement) et chaque objet : début d'une poussée = première image où l'objet bouge (> 0,05 px d'une image à la suivante)
alors qu'il était immobile juste avant. On relève : le déplacement total de l'objet 8 images plus tard et à la fin du film, la durée de la poussée (images de suite où il bouge),
et si l'objet s'immobilise ensuite jusqu'à la fin (« poussé puis au repos »).
  python av_contact_diag.py --ckpt .../bebe5loc_0e_70k.pt --vary 0.5
"""
import argparse, numpy as np, torch
from av_phase0 import H
from av_world0 import gen_world0

p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--n", type=int, default=4000)
a = p.parse_args(); cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]; T = int(cfg.get("T", 16))
wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; wkw["vary"] = a.vary
nrm = lambda q: np.linalg.norm(q, axis=-1)
w = gen_world0(a.n, "0e", T, H, seed=881_000, **wkw); PO, NO = w["POS"] * H, w["NOBJ"]
print(f"monde {wkw} | {a.n} films de {T} images", flush=True)
D8, DF, DUR, REST, HS = [], [], [], [], []; n_o = n_mv = 0; HD = w["HAND"] * H
for i in range(a.n):
    for k in range(int(NO[i])):
        n_o += 1; P = PO[i, :, k]; v = nrm(P[1:] - P[:-1]) > 0.05                    # v[t] : l'objet bouge entre t et t+1
        on = [t for t in range(T - 1) if v[t] and (t == 0 or not v[t - 1])]
        if not on: continue
        n_mv += 1; t0 = on[0]; t1 = t0
        while t1 < T - 1 and v[t1]: t1 += 1                                          # t1 : première image où il ne bouge plus (ou fin du film)
        DF.append(nrm(P[-1] - P[t0])); DUR.append(t1 - t0); REST.append((T - 1 - t1) if not v[t1:].any() else -1)
        if t0 + 8 <= T - 1: D8.append(nrm(P[t0 + 8] - P[t0]))
        HS.append(nrm(HD[i, min(t0 + 1, T - 1)] - HD[i, t0]))
D8, DF, DUR, REST, HS = map(np.array, (D8, DF, DUR, REST, HS))
part = lambda x, lo, hi: f"{((x >= lo) & (x < hi)).mean():.0%}"
print(f"objets : {n_o} | touchés et déplacés au moins une fois : {n_mv} ({n_mv / n_o:.0%})")
for nom, x in (("8 images après le début de la poussée", D8), ("à la fin du film", DF)):
    print(f"   déplacement de l'objet {nom} ({len(x)} cas) : médiane {np.median(x):.1f} px | moins de 0,5 px {part(x, 0, 0.5)} | 0,5–1 px {part(x, 0.5, 1)} | 1–2 px {part(x, 1, 2)} | 2–3 px {part(x, 2, 3)} | 3–5 px {part(x, 3, 5)} | plus de 5 px {part(x, 5, 1e9)}")
print(f"   durée de la première poussée (images de suite où l'objet bouge) : médiane {np.median(DUR):.0f} | 1 image {part(DUR, 1, 2)} | 2–3 {part(DUR, 2, 4)} | 4–7 {part(DUR, 4, 8)} | 8 et plus {part(DUR, 8, 99)}")
print(f"   vitesse de la main au début de la poussée : médiane {np.median(HS):.1f} px par image | moins de 0,5 px {part(HS, 0, 0.5)} | 0,5–1 {part(HS, 0.5, 1)} | 1–2 {part(HS, 1, 2)} | plus de 2 {part(HS, 2, 99)}")
r = REST[REST >= 0]
print(f"   poussé PUIS AU REPOS jusqu'à la fin du film : {len(r) / len(REST):.0%} des objets poussés | repos d'au moins 4 images : {(REST >= 4).mean():.0%} | d'au moins 8 images : {(REST >= 8).mean():.0%} | repoussé ou encore en mouvement à la fin : {(REST < 0).mean():.0%}")
sm = DF < 1
print(f"   parmi les PETITS déplacements (< 1 px à la fin, {sm.mean():.0%} des cas) : suivis d'au moins 4 images de repos {(REST[sm] >= 4).mean() if sm.any() else 0:.0%}")
