"""
SON COÛT AU BUT VOIT-IL LA POSITION, OU SEULEMENT L'ANGLE ? (10 déc. 2026 ; bébé et module GELÉS, rien n'est appris, aucune imagination)
Lecture du user sur les GIF de Push-T : « il veut mettre le T dans la bonne DIRECTION, pas en place ET au bon angle » (angle seul confirmé dans 3 épisodes sur 6).
Hypothèse : comparé au but dans ses latents, un T à plus d'une case du but ne « coûte » pas plus cher qu'un T encore plus loin (plateau), alors que l'angle se lit encore.
Ici, dans des épisodes Push-T (mêmes mondes que le jeu), on fabrique de VRAIES images : le T posé à 0 / 1 / 2 / 4 / 8 / 12 px du but (direction au hasard) et tourné de
0 / 15 / 30 / 60 / 90 / 180° par rapport au but ; son œil-cible les encode exactement comme l'image-but du planificateur (« le monde saute là et y reste », sans la main),
et on lit SON coût, le même que le jeu : écart au carré avec les latents du but
  « toutes les cases »    moyenne sur l'image ;
  « cases à changer »     les cases où la scène de départ diffère du but (coût sans --thing_cost) ;
  « choses (module) »     --thing_cost : pondéré par la « chose » que le module voit (dans le but ou dans la scène) — pour chaque module donné.
Positions et angles du monde = instruments. Aussi : la « chose » vue par chaque module sur les cases du T et sur le fond (le coût --thing_cost en dépend).
  python av_goalcost_diag.py --ckpt $D/bebe4_chg_0e_80k.pt --oi $D/oi80_chgfl_g0.pt,$D/oi80_rel_g0.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0, av_plan0
from av_phase0 import baby_from_cfg, to_tok0, VIEW, H
from av_plan0 import Push0, VMAX
from av_objimag import ObjImag

DIST = (0, 1, 2, 4, 8, 12); ANG = (0, 15, 30, 60, 90, 180)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", type=str, default="", help="modules d'imagination (virgules) pour le coût --thing_cost")
    p.add_argument("--n", type=int, default=200, help="épisodes Push-T"); p.add_argument("--hh", type=int, default=8, help="image lue : t + hh"); p.add_argument("--plan_c", type=int, default=3)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; av_phase0.T = T; av_plan0.T = T
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; wk_ = cfg.get("wkw", {})
    OM = {}
    for f in [x for x in a.oi.split(",") if x]:
        sd_ = torch.load(f, map_location=dev, weights_only=False); c_ = sd_["cfg"]
        om = ObjImag(d, nP, T, **{k_: int(c_.get(k_, 0)) for k_ in ("gate", "audio", "senses", "anchor", "blur", "move", "head", "self_hand")}).to(dev); om.load_state_dict(sd_["m"]); om.eval()
        OM[f.split("/")[-1].replace(".pt", "")] = om
    names = ["toutes les cases", "cases à changer"] + [f"choses ({k})" for k in OM]
    log(f"SON COÛT AU BUT : position ou angle ? bébé pas {ck['state']['it']} | {a.n} épisodes Push-T | image lue t+{a.hh} | modules : {list(OM)}")
    C = {k: [] for k in names}; C0 = {k: [] for k in names}; COV = []; TH = {k: [] for k in OM}; nd, na = len(DIST), len(ANG)
    for ep in range(a.n):
        env = Push0(ep, task="pusht", damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), L=T, obj_scale=1.0); rng = np.random.default_rng(30_000 + ep)
        for _ in range(a.plan_c): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        t = env.t; b1 = env.batch(0); r2 = np.random.default_rng(70_000 + ep); u = r2.normal(size=2); u /= np.linalg.norm(u) + 1e-9; sg = r2.choice([-1.0, 1.0])
        poses = [(env.g, env.g_ang), (env.P, env.ang)]                                                # 0 = le but, 1 = la scène de départ (ne rien faire)
        for dd in DIST:
            Pq = env.g + dd / H * u
            if np.any(Pq < env.rc) or np.any(Pq > 1 - env.rc): Pq = env.g - dd / H * u                 # rester dans l'image : l'autre sens
            for aa in ANG: poses.append((Pq.astype(np.float32), env.g_ang + sg * math.radians(aa)))
        fr = np.stack([env.frame(P, env.Hp, an, hand=False) for P, an in poses]); B = len(poses)        # (B, H, H, 3) sans la main, comme l'image-but du jeu
        X = np.repeat(env.X[:T][None], B, 0).copy(); X[:, t + 1:] = fr[:, None]
        bg = {k: x.expand(B, *x.shape[1:]).clone() for k, x in b1.items()}; bg["X"] = torch.from_numpy((X * 255).round().astype(np.uint8))
        with torch.no_grad():
            tok, _ = to_tok0(bg, st, v, P_, dev); z = F.layer_norm(tgt(tok[:, :nv], torch.arange(nv, device=dev)[None].expand(B, -1)).float(), (d,)).view(B, T, npf, d)[:, t + a.hh]
            e = ((z - z[:1]) ** 2).sum(-1)                                                            # (B, npf) écart au but, par case
            cell = lambda im: torch.from_numpy(im.max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15).to(dev)
            gm = torch.from_numpy(np.abs(fr[0] - env.XN[t]).max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15).to(dev)   # où la scène de départ diffère du but
            cs = {"toutes les cases": e.mean(-1), "cases à changer": e[:, gm].mean(-1) if gm.any() else e.mean(-1)}
            pr_ = tok[:, nv + 2 * T + t, :4].float()
            for k, om in OM.items():
                o = om.things(z, pr_); w = torch.maximum(o[:1].expand(B, -1), o); cs[f"choses ({k})"] = (w * e).sum(-1) / w.sum(-1).clamp_min(1e-3)
                tc = torch.stack([cell(f_) for f_ in fr]); TH[k].append((float(o[tc].mean()), float(o[~tc].mean()), float(o.sum(-1).mean())))
        for k in names: C[k].append(cs[k][2:].view(nd, na).cpu().numpy()); C0[k].append(float(cs[k][1]))
        COV.append(np.array([env.coverage(P, an) for P, an in poses[2:]]).reshape(nd, na))
    hdr = "distance au but \\ angle | " + " | ".join(f"{x:>4d}°" for x in ANG)
    cov = np.mean(COV, 0); log(f"\n=== REPÈRE : couverture du T-but (la vraie mesure du jeu, %) | {time.time() - t_:.0f}s\n   {hdr}")
    for i, dd in enumerate(DIST): log(f"   {dd:>19d} px | " + " | ".join(f"{100 * x:4.0f} " for x in cov[i]))
    for k in names:
        M = np.mean(C[k], 0); ref = M[-1, -1]; c0 = float(np.mean(C0[k]))
        log(f"\n=== COÛT « {k} » (moyenne, rapporté au pire coin 12 px / 180° = 1.00 ; plus petit = plus près du but selon lui) — scène de départ (ne rien faire) : {c0 / ref:.2f}\n   {hdr}")
        for i, dd in enumerate(DIST): log(f"   {dd:>19d} px | " + " | ".join(f"{x / ref:5.2f}" for x in M[i]))
        A_ = np.array(C[k]); i8, i4, i90, i30 = DIST.index(8), DIST.index(4), ANG.index(90), ANG.index(30)
        log(f"   ce qu'il préfère (part des épisodes) : bon angle à 8 px du but PLUTÔT QUE en place tourné de 90° : {np.mean(A_[:, i8, 0] < A_[:, 0, i90]):.0%} | bon angle à 4 px plutôt qu'en place tourné de 30° : {np.mean(A_[:, i4, 0] < A_[:, 0, i30]):.0%}")
        log(f"   pente de la POSITION (au bon angle) : 1 px {M[1, 0] / ref:.2f} · 2 px {M[2, 0] / ref:.2f} · 4 px {M[3, 0] / ref:.2f} · 8 px {M[4, 0] / ref:.2f} · 12 px {M[5, 0] / ref:.2f} || pente de l'ANGLE (en place) : 15° {M[0, 1] / ref:.2f} · 30° {M[0, 2] / ref:.2f} · 60° {M[0, 3] / ref:.2f} · 90° {M[0, 4] / ref:.2f} · 180° {M[0, 5] / ref:.2f}")
        log(f"   à 8 px du but, l'angle compte-t-il encore ? 0° {M[4, 0] / ref:.2f} · 30° {M[4, 2] / ref:.2f} · 90° {M[4, 4] / ref:.2f} · 180° {M[4, 5] / ref:.2f} || à 12 px : 0° {M[5, 0] / ref:.2f} · 90° {M[5, 4] / ref:.2f} · 180° {M[5, 5] / ref:.2f}")
    for k in OM:
        x = np.mean(TH[k], 0); log(f"\n« CHOSE » vue par {k} : sur les cases du T {x[0]:.4f} | sur le fond {x[1]:.4f} | somme sur l'image {x[2]:.4f} (le coût --thing_cost divise par cette somme, bornée à 0.001)")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
