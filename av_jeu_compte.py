"""
COMPTAGE DES JEUX (25 déc. 2026, idée user : « les gestes devraient être complètement libres, variés en vitesse, en longueur, en angle ; 4–5 objets
devant lui provoqueraient plein de contacts différents »). AUCUN entraînement, pas de GPU : on fabrique des films et on compte ce qu'ils contiennent.
Quatre jeux, mêmes réglages du monde que ses films d'entraînement (lus dans la copie de l'œil, + vary 0.5 et pause comme les derniers runs) :
   actuel, 1–3 objets | actuel, 4–5 objets | LIBRE, 1–3 objets | LIBRE, 4–5 objets
Relevés par film de 16 images (instruments : positions vraies, jamais montrées au bébé) :
   contact senti (toucher actif) ; nombre d'images de contact ; objet le plus déplacé (plus de 1 / 2 px) ; « film de placement » = cet objet a bougé de
   plus de 2 px dans une direction à plus de 60° de la ligne main -> objet du DÉBUT du film (il l'a donc poussé d'un autre côté que celui d'où il partait) ;
   au moins deux objets déplacés ; variété des gestes.
  python av_jeu_compte.py --ckpt .../bebe5loc_0e_70k.pt --n 3000 --viz .../jeu_libre.png
"""
import argparse, time
import multiprocessing as mp
import numpy as np, torch
from av_world0 import gen_world0

H = 32; T = 16


def _g(job):
    seed, kw = job; w = gen_world0(250, "0e", T, H, seed=seed, **kw); return {k: w[k] for k in ("HAND", "POS", "TSRC", "CMD", "NOBJ")} | ({"X": w["X"][:6]} if seed % 1000 == 0 else {})


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", default=""); p.add_argument("--jeux", default="base"); p.add_argument("--n", type=int, default=3000); p.add_argument("--workers", type=int, default=8); p.add_argument("--viz", default="")
    a = p.parse_args(); t_ = time.time(); log = lambda s_: print(s_, flush=True)
    wkw = dict(p_obj=0.5, mob_size=0.16, p_parent=0.03, echo=0.5, damp=0.5, shape_phys=True, push=1.0, p_out=0.6, calm=0.3)   # monde de ses films (relevé dans la copie de l'œil le 25 déc.)
    if a.ckpt: cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]; wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}
    wkw.update(vary=0.5, pause=True); log(f"monde de ses films : {wkw}")
    JEUX = {"actuel, 1–3 objets": {}, "actuel, 4–5 objets": dict(nobj=(4, 5)), "LIBRE, 1–3 objets": dict(libre=1.0), "LIBRE, 4–5 objets": dict(libre=1.0, nobj=(4, 5))}
    if a.jeux == "libre":                                            # VARIANTES du jeu libre (remarque user : le résultat dépend de mes réglages ; plus de chemin, plus de changements)
        L = lambda nobj=(4, 5), **k: dict(libre=1.0, nobj=nobj, lib_kw=k); px = 1 / H
        JEUX = {"actuel, 1–3 objets (repère)": {}, "libre de base, 4–5 objets": L(),
                "plus de CHANGEMENTS (gestes de 2 à 6 images)": L(len=(2, 6)),
                "plus de CHEMIN (1 à 3,2 px par image, sans pause)": L(v=(1 * px, 0.1), p_pause=0.0),
                "COURBES (tous les gestes tournent, plus fort)": L(p_turn=1.0, turn=0.25),
                "chemin + changements (0,6–3,2 px, gestes de 2 à 8 images, sans pause)": L(v=(0.6 * px, 0.1), len=(2, 8), p_pause=0.0),
                "chemin + changements + courbes": L(v=(0.6 * px, 0.1), len=(2, 8), p_pause=0.0, p_turn=0.8, turn=0.2),
                "chemin + gestes LONGS (1–3,2 px, 6 à 16 images, courbes)": L(v=(1 * px, 0.1), len=(6, 16), p_pause=0.0, p_turn=0.8, turn=0.15),
                "chemin + changements + courbes, 5–6 objets": L(nobj=(5, 6), v=(0.6 * px, 0.1), len=(2, 8), p_pause=0.0, p_turn=0.8, turn=0.2),
                "chemin + changements + courbes, 3–4 objets": L(nobj=(3, 4), v=(0.6 * px, 0.1), len=(2, 8), p_pause=0.0, p_turn=0.8, turn=0.2)}
    pool = mp.get_context("fork").Pool(a.workers); VZ = {}
    for ji, (nm, ex) in enumerate(JEUX.items()):
        ws = pool.map(_g, [(900_000 + 1000 * ji + c, {**wkw, **ex}) for c in range(max(1, a.n // 250))]); VZ[nm] = ws[0].get("X")
        HD, POS, TS, CMD = (np.concatenate([w[k] for w in ws]) for k in ("HAND", "POS", "TSRC", "CMD")); n = len(HD)
        dP = (POS[:, -1] - POS[:, 0]) * H; dep = np.linalg.norm(dP, axis=-1); dep = np.where(np.isfinite(dep), dep, 0.0)                       # (n, K)
        k = dep.argmax(1); ix = np.arange(n); dk = dep[ix, k]; mv = np.nan_to_num(dP[ix, k]); u0 = np.nan_to_num(POS[ix, 0, k] - HD[:, 0]); d0 = np.linalg.norm(u0, axis=-1) * H
        cos = (mv * u0).sum(-1) / (np.linalg.norm(mv, axis=-1) * np.linalg.norm(u0, axis=-1) + 1e-9); act = TS == 1; nc = act.sum(1); b2 = dk > 2; pl = b2 & (cos < 0.5)
        sp = np.linalg.norm(CMD, axis=-1) * H; trav = np.linalg.norm(np.diff(HD, axis=1), axis=-1).sum(1) * H
        log(f"\n=== {nm} ({n} films, {time.time() - t_:.0f}s)")
        log(f"   contact senti : {np.mean(nc > 0):.0%} des films ; images de contact par film (quand il y en a) : {nc[nc > 0].mean():.1f} ; contact long (4 images ou plus) : {np.mean(nc >= 4):.0%}")
        log(f"   un objet déplacé de plus de 1 px : {np.mean(dk > 1):.0%} ; de plus de 2 px : {b2.mean():.0%} (de {dk[b2].mean():.1f} px en moyenne) ; au moins DEUX objets déplacés de plus de 1 px : {np.mean((dep > 1).sum(1) >= 2):.0%}")
        log(f"   FILM DE PLACEMENT (objet poussé de plus de 2 px d'un autre côté que celui d'où il partait) : {pl.mean():.1%} de tous les films = {pl.sum() / max(b2.sum(), 1):.0%} des films avec poussée")
        log(f"   direction de la poussée par rapport à la ligne main -> objet du début (films avec poussée) : même côté (moins de 60°) {np.mean(cos[b2] >= 0.5):.0%}, de travers (60–120°) {np.mean((cos[b2] < 0.5) & (cos[b2] > -0.5)):.0%}, à l'opposé {np.mean(cos[b2] <= -0.5):.0%} ; au début la main est à {d0[b2].mean():.1f} px du centre de l'objet poussé")
        log(f"   gestes : vitesse moyenne {sp.mean():.2f} px par image (moins de 0,5 px : {np.mean(sp < 0.5):.0%}, plus de 2 px : {np.mean(sp > 2):.0%}) ; chemin de la main par film {trav.mean():.1f} px")
    if a.viz:
        from PIL import Image
        rows = [np.concatenate([np.concatenate([x[i, t] for t in (0, 5, 10, 15)], 1) for i in range(6)], 1) for x in VZ.values() if x is not None]
        im = (np.clip(np.concatenate(rows, 0), 0, 1) * 255).astype(np.uint8); Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST).save(a.viz); log(f"\nplanche -> {a.viz} (une ligne par jeu, 6 films, images 0, 5, 10, 15)")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
