"""
LA MÊME SCÈNE JOUÉE DE 4 ANGLES — COMPTAGE (1er janv. 2027, idée user ; aucun entraînement, aucun réseau). Une scène du jeu libre au bras est tirée une fois, puis rejouée
avec la MAIN qui démarre à droite / à gauche / en bas / en haut de la scène (même corps, mêmes objets aux mêmes places, mêmes gestes voulus : seule la pose de départ change).
Question : ces films contiennent-ils plus de poussées où la main N'ÉTAIT PAS déjà derrière l'objet au début (8 % dans le jeu libre d'aujourd'hui, bulletin du côté) ?
Même définition que le bulletin : objet déplacé de plus de 2 px entre la première et la dernière image ; « pas derrière » = cosinus entre (objet − main au début) et le
déplacement de l'objet < 0,5. Compté par objet.
  python av_bras_angles.py --ckpt .../bras2b_0e_135k.pt
"""
import argparse, time
import numpy as np, torch
from av_bras0 import gen_bras_stage
from av_bras_jeu import ik

H = 32
def compte(W):
    """W : liste de films (dict de la fabrique, n = 1) -> (films, poussées, pas derrière, de côté ou devant < 0, cosinus)"""
    n = mv = nb = dv = 0; cs = []
    for w in W:
        n += 1; P = w["POS"][0] * H; h0 = w["HAND"][0, 0] * H
        for k in range(int(w["NOBJ"][0])):
            d = P[-1, k] - P[0, k]; L = float(np.linalg.norm(d))
            if L <= 2: continue
            r = P[0, k] - h0; c = float((r / (np.linalg.norm(r) + 1e-9)) @ (d / L)); mv += 1; nb += c < 0.5; dv += c < 0; cs.append(c)
    return n, mv, nb, dv, cs

def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=1500); a = p.parse_args(); t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]; T = int(cfg.get("T", 16))
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; gk0 = {"sens": 2, "nmain": 16, **wkw}
    Z = {"droite": (0.8, 0.5), "gauche": (0.2, 0.5), "bas": (0.5, 0.8), "haut": (0.5, 0.2)}
    for nom, nobj in (("UN objet (films de mesure)", (1, 1)), ("4–5 objets (films d'entraînement)", None)):
        gk = {**gk0, **({"nobj": nobj} if nobj else {})}; BASE = []; ANG = {z: [] for z in Z}; rate = {z: 0 for z in Z}; DIFF = []
        for s in range(a.n):
            seed = 880_000 + s; BASE.append(gen_bras_stage(1, "0e", T, H, seed=seed, **gk)); res = []
            for iz, (z, c) in enumerate(Z.items()):
                ok = [False]
                def init(C, c=c, iz=iz):
                    r2 = np.random.default_rng(seed * 4 + iz); N = len(C["s"])
                    for _ in range(60):
                        q = ik(C, np.array(c) + r2.uniform(-0.12, 0.12, 2))
                        if q is not None and all(np.all(np.linalg.norm(C["discs"](q) - C["P"][k], axis=1) > 1.15 * C["s"][k] + C["DRAD"] + 0.01) for k in range(N)): ok[0] = True; return q
                    return C["q"]
                w = gen_bras_stage(1, "0e", T, H, seed=seed, init=init, **gk)
                if ok[0]: ANG[z].append(w); rate[z] += 1; res.append(np.linalg.norm(w["POS"][0, -1, :int(w["NOBJ"][0])] - w["POS"][0, 0, :int(w["NOBJ"][0])], axis=-1) * H > 2)
            if len(res) >= 2: R = np.stack(res); DIFF.append((R.any(0) & ~R.all(0)).any())
        log(f"\n=== {nom} : {a.n} scènes | {time.time() - t_:.0f}s")
        def line(lb, W):
            n, mv, nb, dv, cs = compte(W)
            log(f"   {lb:>34s} : {n:5d} films | poussées (objet déplacé > 2 px) : {mv:5d} = {1000 * mv / max(n, 1):4.0f} pour 1000 films | main PAS derrière au début : {nb / max(mv, 1):4.0%} des poussées = {1000 * nb / max(n, 1):4.0f} pour 1000 films | de côté ou devant (cosinus < 0) : {dv / max(mv, 1):4.0%} = {1000 * dv / max(n, 1):4.0f} pour 1000 films")
        line("jeu libre d'aujourd'hui", BASE)
        for z in Z: line(f"main qui démarre en {z if z in ('bas', 'haut') else 'à ' + z}" if z in ("bas", "haut") else f"main qui démarre à {z}", ANG[z]); 
        line("les 4 angles ensemble", [w for z in Z for w in ANG[z]])
        log(f"   poses de départ possibles (portée, butées, pas sur un objet) : " + ", ".join(f"{z} {rate[z] / a.n:.0%}" for z in Z) + f" | scènes où le résultat DIFFÈRE selon l'angle (un objet poussé depuis un angle et pas depuis un autre) : {np.mean(DIFF):.0%}")
    log(f"fini | {time.time() - t_:.0f}s")

if __name__ == "__main__":
    main()
