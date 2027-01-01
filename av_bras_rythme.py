"""
FILMS ESPACÉS (1er janv. 2027, accord user) — deux vérifications, aucun entraînement de l'imagination. Un film de 16 images ne laisse pas à la main le temps de faire le tour
d'un objet. Si le film ne montre qu'une image sur 2 ou 3 (30 ou 45 gestes entre la première et la dernière image) :
 1. COMPTAGE (sans réseau, films à 4–5 objets) : combien de « la main n'était PAS derrière au début, puis elle pousse PAR DERRIÈRE » (vrai tour) ?
    pas derrière au début = cosinus entre (objet − main à la première image) et le déplacement de l'objet < 0,5 ; pousse par derrière = au moment où la main est le plus près
    de l'objet, elle est à l'opposé du déplacement (côté ≥ 0,7). Objets déplacés de plus de 2 px et touchés par son bras.
 2. SON ŒIL GELÉ LIT-IL ENCORE ? (films à un objet, une image sur s, sens pris aux mêmes images) : main lue dans son sens du bras, objet lu dans les cases de l'image,
    avec les lecteurs appris sur ses films ordinaires (l'œil supporte-t-il le rythme ?) puis avec des lecteurs refaits sur les films espacés (le mieux possible).
  python av_bras_rythme.py --ckpt .../bras2b_0e_135k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, H
from av_world0 import VIEW
from av_trou_sens import lecteur_nl, cell_fit as _cell_fit


def cell_fit(*x):
    with torch.enable_grad(): return _cell_fit(*x)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--lots", type=int, default=6); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0)); av_phase0.BRAS = True
    if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]; av_phase0.T = T
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    nrm = lambda q: np.linalg.norm(q, axis=-1)
    log("=== 1. COMPTAGE (films à 4–5 objets, son jeu libre) : objets déplacés de plus de 2 px entre la première et la dernière image, touchés par son bras")
    for s in (1, 2, 3):
        Tl = (T - 1) * s + 1; n = mv = nb = tour = tour0 = tourm = 0
        for c0 in range(a.n // 250):
            w = av_phase0.gen_world0(250, "0e", Tl, H, seed=990_000 + 10 * s + c0, **we); HD, OB, PT, NO = w["HAND"] * H, w["POS"] * H, w["PART"], w["NOBJ"]
            for f in range(250):
                n += 1
                for k in range(int(NO[f])):
                    dv = OB[f, -1, k] - OB[f, 0, k]; L = float(nrm(dv))
                    if L <= 2 or not (PT[f, 1:, k] > 0).any(): continue
                    du = dv / L; r0 = OB[f, 0, k] - HD[f, 0]; c = float((r0 / (nrm(r0) + 1e-9)) @ du); j = int(nrm(HD[f, 1:] - OB[f, 1:, k]).argmin()); rel = OB[f, 1 + j, k] - HD[f, 1 + j]; sd = float((rel / (nrm(rel) + 1e-9)) @ du)
                    mv += 1; nb += c < 0.5; tour += (c < 0.5) and sd >= 0.7; tour0 += (c < 0) and sd >= 0.7; tourm += (c < 0.5) and sd >= 0.7 and bool((PT[f, 1:, k] == 3).any())
        log(f"   une image sur {s} ({(T - 1) * s} gestes par film) : {n} films | poussées {1000 * mv / n:4.0f} pour 1000 films | main PAS derrière au début {nb / max(mv, 1):3.0%} des poussées | VRAI TOUR (pas derrière au début, puis pousse par derrière) : {tour} = {1000 * tour / n:4.1f} pour 1000 films = {tour / max(mv, 1):4.1%} des poussées"
            f" | dont avec la MAIN {1000 * tourm / n:4.1f} pour 1000 | départ de côté ou devant (cosinus < 0) puis par derrière : {1000 * tour0 / n:4.1f} pour 1000 | {time.time() - t_:.0f}s")
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    VI = [torch.from_numpy(np.where((md == 0) & (fr == t))[0]).to(dev) for t in range(T)]; arm = nv + 2 * T + np.arange(T); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    def lat(s):                                                       # films à un objet, une image sur s -> latents du bras + main ; cases de 3 images + objet
        Xa, Ya, Xo, Yo = [], [], [], []
        for c0 in range(a.lots):
            w = av_phase0.gen_world0(250, "0e", (T - 1) * s + 1, H, seed=991_000 + 10 * s + c0, nobj=(1, 1), **we); ws = {k_: w[k_][:, ::s] for k_ in ("X", "A", "TOUCH", "PROP", "CMD")}; b = to_torch(to_np([ws])); HD, OB = w["HAND"][:, ::s] * H, w["POS"][:, ::s, 0] * H
            for i in range(0, 250, 50):
                with ac(): tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))
                Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy(HD[i:i + 50].reshape(-1, 2)).float())
                for f_ in (3, 7, 11): Xo.append(z[:, VI[f_]].half().cpu()); Yo.append(torch.from_numpy(OB[i:i + 50, f_]).float())
        Xa, Ya, Xo, Yo = torch.cat(Xa), torch.cat(Ya), torch.cat(Xo), torch.cat(Yo); ko = torch.isfinite(Yo).all(-1); return Xa, Ya, Xo[ko], Yo[ko]
    D = {s: lat(s) for s in (1, 2, 3)}; er = lambda f, X, Y: float((f(X) - Y).norm(dim=-1).mean()); cut = lambda X: len(X) * 4 // 5
    Xa, Ya, Xo, Yo = D[1]; fh = lecteur_nl(Xa[:cut(Xa)], Ya[:cut(Xa)], dev); fo = cell_fit(Xo[:cut(Xo)], Yo[:cut(Xo)], d, npf, dev)
    log(f"\n=== 2. SON ŒIL GELÉ LIT-IL ENCORE ? (films à un objet ; erreurs en px sur des films jamais vus par les lecteurs) | {time.time() - t_:.0f}s")
    for s in (1, 2, 3):
        Xa, Ya, Xo, Yo = D[s]; ca, co = cut(Xa), cut(Xo); fh2 = fh if s == 1 else lecteur_nl(Xa[:ca], Ya[:ca], dev); fo2 = fo if s == 1 else cell_fit(Xo[:co], Yo[:co], d, npf, dev)
        log(f"   une image sur {s} : lecteurs de ses films ORDINAIRES — main {er(fh, Xa[ca:], Ya[ca:]):.2f} px, objet {er(fo, Xo[co:], Yo[co:]):.2f} px | lecteurs REFAITS sur ces films — main {er(fh2, Xa[ca:], Ya[ca:]):.2f} px, objet {er(fo2, Xo[co:], Yo[co:]):.2f} px | {time.time() - t_:.0f}s")
    log(f"fini | {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
