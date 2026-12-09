"""
QUELLE PART DU VRAI DÉPLACEMENT LA PERTE LATENTE PRÉFÈRE-T-ELLE ? (9 déc. 2026 ; bébé et module GELÉS, rien n'est appris)
7 changements du module sans gain : l'objet poussé n'est imaginé qu'à ~30 % de son déplacement. Hypothèse : c'est le CALCUL DE L'ERREUR (transport des latents
sur une grille de cases de 4 px) qui préfère un petit déplacement (13 nov. : décaler des latents d'une demi-case = pire que ne rien décaler).
Ici, sur les scènes de l'examen (1 objet ; positions et masques du monde = instruments), on IMPOSE aux grains de l'objet une part α de son VRAI déplacement,
pas à pas, avec le mécanisme de transport du module (tout le reste — main, fond, flou, horloge — vient du module), et on lit l'erreur latente sur les cases de
l'objet (celles qu'il occupe au départ ou à l'arrivée), la même que la perte d'entraînement :
  « tel quel »        le transport du module (l'objet et le fond ont presque la même priorité : ils se mélangent à l'arrivée) ;
  « objet devant »    les grains de l'objet passent devant le fond (priorité × 400) ;
  « cases entières »  objet devant + position arrondie à la case (pas de transport en fraction de case).
α = −0.5 : contrôle (doit être pire que 0). Réserve : translation seule (la rotation de l'objet n'est pas imposée) ; grains de l'objet = cases couvertes à ≥ 25 %.
  python av_alpha_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag

AL = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25); BINS = ((0.5, 2), (2, 4), (4, 8), (8, 99)); VAR = ("tel quel", "objet devant", "cases entières")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0)), self_hand=int(c_.get("self_hand", 0))).to(dev)
    oi.load_state_dict(sd_["m"]); oi.eval(); P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"QUELLE PART DU VRAI DÉPLACEMENT LA PERTE PRÉFÈRE-T-ELLE ? module {a.oi} (pas {sd_['it']}) | {a.n} scènes de l'examen (1 objet)")
    R = {}                                                                     # (t, k) -> listes : déplacement vrai, erreurs par variante
    for c0 in range(0, a.n, 250):
        w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
        FO = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf)[:, :, 0].astype(np.float32)).to(dev)   # (B, T, npf) part d'objet par case
        POS = torch.from_numpy(np.nan_to_num(w0["POS"][:, :, 0] * H)).float().to(dev); b = to_torch(to_np([w0])); del w0, MK                                           # (B, T, 2) px
        with torch.no_grad():
            tok, cmd = to_tok0(b, st, v, P_, dev); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(nc, -1)).float(), (d,)); cmd = cmd.float()
            Z = za[:, :nv].view(nc, T, npf, d); prop = tok[:, nv + 2 * T:, :4].float(); tch = tok[:, nv + T:nv + 2 * T, :8].float(); Zs = za[:, nv:nv + 3 * T].view(nc, 3, T, d)
            for t, k in ((7, 8), (3, 12)):
                G = FO[:, t] >= 0.25; M = (G | (FO[:, t + k] >= 0.25)).float(); r = R.setdefault((t, k), {"dx": [], "E": {}})
                def run(al=None, front=False, rnd=False, zero=False):
                    prev = {"c": torch.zeros(nc, 2, device=dev)}
                    def hook(j, dP, qf, grp):
                        c = al * (POS[:, t + j] - POS[:, t]) / P_; c = c.round() if rnd else c; dd = c - prev["c"]; prev["c"] = c
                        return torch.where(G.unsqueeze(-1), dd.unsqueeze(1).expand_as(dP), dP)
                    oi.dp_hook = hook if al is not None else None; oi.w_hook = (lambda w: torch.where(G, w * 400.0, w)) if front else None
                    q = oi.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=zero, sens=Zs[:, :, t] if oi.senses else None)[0][-1]; oi.dp_hook = oi.w_hook = None
                    e = F.smooth_l1_loss(q, Z[:, t + k], beta=0.1, reduction="none").mean(-1); return ((e * M).sum(1) / M.sum(1).clamp_min(1)).cpu()
                r["dx"].append((POS[:, t + k] - POS[:, t]).norm(dim=-1).cpu()); E = r["E"]
                E.setdefault("copie", []).append(run(zero=True)); E.setdefault("module", []).append(run())
                for vi, (fr, rn) in enumerate(((False, False), (True, False), (True, True))):
                    for al in AL: E.setdefault((vi, al), []).append(run(al, fr, rn))
    for (t, k), r in R.items():
        dx = torch.cat(r["dx"]); E = {key: torch.cat(x) for key, x in r["E"].items()}
        log(f"\n=== image {t} -> {t + k} ({k} pas) — erreur latente sur les cases de l'objet (plus petit = mieux ; * = le minimum de la ligne) | {time.time() - t_:.0f}s")
        q0 = dx < 0.1; log(f"   objet immobile (n={int(q0.sum())}) : recopier + horloge {float(E['copie'][q0].mean()):.3f} | module {float(E['module'][q0].mean()):.3f} | objet devant, α = 0 : {float(E[(1, 0.0)][q0].mean()):.3f}")
        for lo, hi in BINS:
            q = (dx >= lo) & (dx < hi)
            if int(q.sum()) < 10: log(f"   objet déplacé de {lo}–{hi} px : trop peu (n={int(q.sum())})"); continue
            log(f"   objet déplacé de {lo}–{hi} px (n={int(q.sum())}, vrai {float(dx[q].mean()):.2f} px) : recopier + horloge {float(E['copie'][q].mean()):.3f} | MODULE (ses ~30 %) {float(E['module'][q].mean()):.3f}")
            log(f"      {'part α du vrai déplacement':>28s} | " + " ".join(f"{al:>7.2f}" for al in AL))
            for vi in range(3):
                vals = [float(E[(vi, al)][q].mean()) for al in AL]; im = int(np.argmin(vals))
                log(f"      {VAR[vi]:>28s} | " + " ".join(f"{x:>6.3f}{'*' if i == im else ' '}" for i, x in enumerate(vals)))
    log(f"\n   lecture : minimum vers α = 1 ⇒ l'erreur récompense le vrai déplacement (le frein est dans la décision) ; minimum vers 0.25–0.5 ⇒ c'est le calcul de l'erreur / le transport qui veut un petit déplacement")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
