"""
COMPTAGE DU JEU LIBRE AVEC LE BRAS (25 déc. 2026, conception_bras.md point 6) — AUCUN entraînement, pas de GPU : on fabrique des films du monde « mon bras »
(av_bras0.py) et on compte ce qu'ils contiennent, avant de décider du nombre d'objets.
Par film de 16 images (instruments : positions vraies, jamais montrées au bébé) :
   main dans le champ ; butées ; QUI touche (main / avant-bras / bras) ; durée des contacts ; objet le plus déplacé (plus de 2 px) et par quelle partie du corps ;
   « film de placement » = objet poussé de plus de 2 px PAR LA MAIN dans une direction à plus de 60° de la ligne main -> objet du début du film ;
   deux objets déplacés ; objets hors de portée ; vitesse de la main ; contrôle : enfoncement restant du bras dans les objets.
  python av_bras_compte.py --n 3000 --viz jeu_bras.png
"""
import argparse, time
import multiprocessing as mp
import numpy as np
from av_bras0 import gen_bras
from av_world0 import SHOULDER

H = 32; T = 16
KEYS = ("HAND", "POS", "TSRC", "PART", "INVIEW", "BUTEE", "LEN", "NOBJ", "TOUCH", "SHO", "PROP")


def _g(job):
    seed, kw = job; w = gen_bras(250, T, H, seed=seed, **kw); return {k: w[k] for k in KEYS} | ({"X": w["X"][:6]} if seed % 1000 == 0 else {})


def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=3000); p.add_argument("--workers", type=int, default=8); p.add_argument("--viz", default="")
    a = p.parse_args(); t_ = time.time(); log = lambda s_: print(s_, flush=True)
    JEUX = {"4–5 objets, bras par le BAS": dict(nobj=(4, 5), sides=(1, 0, 0)), "4–5 objets, bras par la GAUCHE": dict(nobj=(4, 5), sides=(0, 1, 0)), "4–5 objets, bras par la DROITE": dict(nobj=(4, 5), sides=(0, 0, 1)),
            "4–5 objets, MÉLANGE (1/2 bas, 1/4 gauche, 1/4 droite)": dict(nobj=(4, 5)), "1–2 objets à portée (étape 0d), mélange": dict(nobj=(1, 2), within=True, reach=(0.95, 1.0), hand=(0.08, 0.11))}
    pool = mp.get_context("fork").Pool(a.workers); VZ = {}
    for ji, (nm, ex) in enumerate(JEUX.items()):
        ws = pool.map(_g, [(950_000 + 1000 * ji + c, ex) for c in range(max(1, a.n // 250))]); VZ[nm] = ws[0].get("X")
        W = {k: np.concatenate([w[k] for w in ws]) for k in KEYS}; HD, POS, PART = W["HAND"], W["POS"], W["PART"]; n = len(HD); ix = np.arange(n)
        dP = (POS[:, -1] - POS[:, 0]) * H; dep = np.linalg.norm(dP, axis=-1); dep = np.where(np.isfinite(dep), dep, 0.0); k = dep.argmax(1); dk = dep[ix, k]; b2 = dk > 2
        pk = PART[ix, :, k]; cnt = np.stack([(pk == j).sum(1) for j in (1, 2, 3)], 1); qui = cnt.argmax(1); seul_main = (cnt[:, 2] > 0) & (cnt[:, 0] + cnt[:, 1] == 0)   # 0 bras, 1 avant-bras, 2 main
        mv = np.nan_to_num(dP[ix, k]); u0 = np.nan_to_num(POS[ix, 0, k] - HD[:, 0]); cos = (mv * u0).sum(-1) / (np.linalg.norm(mv, axis=-1) * np.linalg.norm(u0, axis=-1) + 1e-9)
        pl = b2 & seul_main & (cos < 0.5); anyp = [(PART == j).any((1, 2)) for j in (1, 2, 3)]; con = W["TSRC"] > 0; nc = con.sum(1)
        far = np.linalg.norm(np.nan_to_num(POS[:, 0], nan=9.0) - W['SHO'][:, None], axis=-1) > W["LEN"].sum(1)[:, None] + 0.04; valid = np.arange(POS.shape[2])[None] < W["NOBJ"][:, None]
        sp = np.linalg.norm(np.diff(HD, axis=1), axis=-1) * H
        log(f"\n=== {nm} ({n} films, {time.time() - t_:.0f}s)")
        log(f"   main dans le champ : {W['INVIEW'].mean():.0%} des images ; butée d'une articulation : {W['BUTEE'].mean():.0%} des images ; objets hors de portée au départ : {(far & valid).sum() / valid.sum():.0%}")
        log(f"   films où il touche un objet : {np.mean(nc > 0):.0%} ; avec la MAIN {anyp[2].mean():.0%}, l'AVANT-BRAS {anyp[1].mean():.0%}, le BRAS {anyp[0].mean():.0%} ; images de contact par film (quand il y en a) : {nc[nc > 0].mean():.1f}")
        log(f"   un objet déplacé de plus de 1 px : {np.mean(dk > 1):.0%} ; de plus de 2 px : {b2.mean():.0%} (de {dk[b2].mean():.1f} px en moyenne) ; au moins DEUX objets déplacés de plus de 1 px : {np.mean((dep > 1).sum(1) >= 2):.0%}")
        log(f"   objet le plus déplacé (plus de 2 px), poussé surtout par : la MAIN {np.mean(qui[b2] == 2):.0%} (la main SEULE {seul_main[b2].mean():.0%}), l'AVANT-BRAS {np.mean(qui[b2] == 1):.0%}, le BRAS {np.mean(qui[b2] == 0):.0%}")
        log(f"   FILM DE PLACEMENT (poussé par la main seule, de plus de 2 px, d'un autre côté que celui d'où elle partait) : {pl.mean():.1%} de tous les films = {pl.sum() / max((b2 & seul_main).sum(), 1):.0%} des poussées de la main seule")
        log(f"   main : vitesse moyenne {sp.mean():.2f} px par image (moins de 0,5 px : {np.mean(sp < 0.5):.0%}, plus de 2 px : {np.mean(sp > 2):.0%}, maximum {sp.max():.1f}) ; chemin par film {sp.sum(1).mean():.1f} px")
        log(f"   sens du bras : angle d'épaule (valeur donnée au réseau) de {(W['PROP'][..., 0].min() - 0.5) * 2:+.2f} à {(W['PROP'][..., 0].max() - 0.5) * 2:+.2f} ; main, position moyenne dans l'image x {HD[..., 0].mean():.2f} y {HD[..., 1].mean():.2f}")
        log(f"   toucher : choc moyen quand contact {W['TOUCH'][..., 0::2].sum(-1)[con].mean():.3f} ; part des contacts sentis par zone (main bout/arrière/gauche/droite, avant-bras g/d, bras g/d) : "
            + " ".join(f"{x:.0%}" for x in (W['TOUCH'][..., 1::2] > 0).sum((0, 1)) / max((W['TOUCH'][..., 1::2] > 0).sum(), 1)))
    if a.viz:
        from PIL import Image
        rows = [np.concatenate([np.concatenate([x[i, t] for t in (0, 5, 10, 15)], 1) for i in range(6)], 1) for x in VZ.values() if x is not None]
        im = (np.clip(np.concatenate(rows, 0), 0, 1) * 255).astype(np.uint8); Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(a.viz); log(f"\nplanche -> {a.viz} (une ligne par jeu, 6 films, images 0, 5, 10, 15)")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
