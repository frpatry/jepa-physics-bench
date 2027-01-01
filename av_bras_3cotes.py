"""
LA MÊME SCÈNE POUSSÉE DE TROIS CÔTÉS — SON IMAGINATION DONNE-T-ELLE TROIS RÉSULTATS ? (1er janv. 2027, contrôle proposé à l'user ; aucun entraînement du bébé ni de l'imagination).
Une scène à UN objet est tirée une fois, puis jouée 4 fois dans la fabrique de ses films (av_bras0, pilotée) : la main démarre À GAUCHE / À DROITE / EN BAS de l'objet et
avance droit vers lui (elle le pousse donc dans trois directions différentes), + un contrôle où elle S'ÉLOIGNE (rien ne doit bouger). Le vrai monde donne trois résultats.
On donne à l'imagination les images 0..3 (tout ce qu'il a vécu) et ses VRAIS gestes, elle imagine les images 4..11 ; on lit l'objet dans les cases imaginées de l'image 11.
Deux imaginations : celle du BÉBÉ (gelé) et la copie « film à trou » qui joue (--pred). Deux lecteurs (instruments, jamais une cible) : le lecteur appris sur de VRAIES cases,
et un lecteur NEUF appris sur les cases IMAGINÉES (moitié des scènes ; jugé sur l'autre moitié) — si le déplacement est dans l'imaginé sous un autre format, lui le trouve.
Repères : plafond = le lecteur sur les vraies cases de l'image 11 ; plancher = le contrôle « s'éloigne » et « recopier l'image 3 ».
  python av_bras_3cotes.py --ckpt .../bras2b_0e_135k.pt --pred .../trou_bras_c.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import VIEW
from av_bras0 import gen_bras_stage
from av_resume_fin import cell_fit as _cell_fit
from av_trou_train import wrap
from av_bras_jeu import ik


def cell_fit(*x):
    with torch.enable_grad(): return _cell_fit(*x)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", default=""); p.add_argument("--n", type=int, default=3000, help="scènes"); p.add_argument("--lots", type=int, default=9, help="lots de 250 films de jeu libre pour les lecteurs")
    p.add_argument("--speed", type=float, default=0.03, help="vitesse de la main (unités du monde par image ; 0.03 ≈ 1 px)"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False); PI = math.pi
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0)); assert bras, "écrit pour le bébé au bras"; av_phase0.BRAS = True
    if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]; av_phase0.T = T
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval()
    IM = {"imagination du BÉBÉ": lambda ctx, ti, cmd, ci: baby.pred(ctx, ti, cmd, ci)}
    if a.pred:
        pk = torch.load(a.pred, map_location=dev, weights_only=False); pc = wrap(baby.pred, d).to(dev); pc.load_state_dict(pk["pred"]); pc.eval()
        IM[f"copie FILM À TROU (pas {pk.get('it', '?')})"] = lambda ctx, ti, cmd, ci: pc(ctx, ti, torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1), ci)
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    VI = [torch.from_numpy(np.where((md == 0) & (fr == t))[0]).to(dev) for t in range(T)]; ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    gk = {**av_phase0.BRAS_KW, **we, "nobj": (1, 1), "nohand": True}; nrm = lambda q: np.linalg.norm(q, axis=-1); t0, e = 3, 11
    ti0 = np.where((fr > t0) & (fr <= e))[0]; ve = torch.from_numpy((md[ti0] == 0) & (fr[ti0] == e)).to(dev); ci0 = torch.from_numpy(np.where(fr <= t0)[0]).to(dev); tiT = torch.from_numpy(ti0).to(dev)

    def passe(b):                                                       # -> vraies cases de l'image 3, de l'image 11, et cases imaginées de l'image 11 par imagination
        R3, R11, Q = [], [], {k: [] for k in IM}; n = len(b["X"])
        for i in range(0, n, 50):
            with ac():
                tok, cmd = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); z = F.layer_norm(tgt(tok, allN.expand(B, -1)).float(), (d,)); ci = ci0.expand(B, -1); ti = tiT.expand(B, -1)
                ctx = baby.context(_gather(tok, ci), ci)
                for k, f in IM.items(): Q[k].append(f(ctx, ti, cmd, ci).float()[:, ve].half().cpu())
            R3.append(z[:, VI[t0]].half().cpu()); R11.append(z[:, VI[e]].half().cpu())
        return torch.cat(R3), torch.cat(R11), {k: torch.cat(x) for k, x in Q.items()}

    # ---- 1. films de JEU LIBRE à un objet : lecteur d'objet sur de VRAIES cases + matière pour le lecteur neuf ----
    Xr, Yr, Xi, Yi = [], [], {k: [] for k in IM}, []
    for c0 in range(a.lots):
        w0 = av_phase0.gen_world0(250, "0e", T, H, seed=666_000 + c0, nobj=(1, 1), nohand=True, **we); b = to_torch(to_np([w0])); R3, R11, Q = passe(b); ob = w0["POS"][:, :, 0] * H
        Xr += [R3, R11]; Yr += [torch.from_numpy(ob[:, t0]).float(), torch.from_numpy(ob[:, e]).float()]; Yi.append(torch.from_numpy(ob[:, e]).float()); OBL = ob; P3L = R3
        for k in IM: Xi[k].append(Q[k])
    Xr, Yr = torch.cat(Xr), torch.cat(Yr); ko = torch.isfinite(Yr).all(-1); Xr, Yr = Xr[ko], Yr[ko]; cu = len(Xr) * 4 // 5; fo = cell_fit(Xr[:cu], Yr[:cu], d, npf, dev)
    log(f"lecteur d'objet (instrument) sur de vraies cases jamais vues : {float((fo(Xr[cu:]) - Yr[cu:]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")

    # ---- 2. la MÊME scène poussée de trois côtés (+ contrôle : la main s'éloigne) ----
    DIRS = {"GAUCHE": (-1.0, 0.0), "DROITE": (1.0, 0.0), "BAS": (0.0, 1.0)}; VAR = [(nm, dv, 1.0) for nm, dv in DIRS.items()] + [("s'éloigne", None, -1.0)]
    FILMS = {nm: [] for nm, _, _ in VAR}; SC = {nm: [] for nm, _, _ in VAR}; n_sc = 0
    for s in range(a.n):
        seed = 990_000 + s; ws = {}
        for iv, (nm, dv, sg) in enumerate(VAR):
            E = dict(ok=False, u=None)
            def init(C, dv=dv, iv=iv):
                r2 = np.random.default_rng(seed); Lr = C["L1"] + C["L2"]; rc, Rh, S = float(C["rc"][0]), C["Rh"], C["S"]; P = r2.uniform(0.3, 0.7, 2); gap = r2.uniform(0.08, 0.14); kc = int(r2.integers(0, 3))
                if np.linalg.norm(P - S) > Lr - rc - 0.12: return C["q"]
                dv_ = np.array(dv if dv is not None else list(DIRS.values())[kc]); hh = P + (rc + Rh + gap) * dv_
                if not np.all((hh > 0.05) & (hh < 0.95)): return C["q"]
                q = ik(C, hh)
                if q is None or not np.all(np.linalg.norm(C["discs"](q) - P, axis=1) > 1.15 * C["s"][0] + C["DRAD"] + 0.01): return C["q"]
                C["P"][0] = P; E["ok"] = True; E["u"] = -dv_; return q
            def pilot(t, C, sg=sg):
                if not E["ok"]: return np.zeros(2)
                q = C["Q"][C["i"], t - 1].astype(np.float64); h = C["geom"](q)[3]; J = np.stack([(C["geom"](q + dq)[3] - h) / 1e-4 for dq in (np.array([1e-4, 0.0]), np.array([0.0, 1e-4]))], 1)
                return np.linalg.lstsq(J, sg * a.speed * E["u"], rcond=None)[0]
            w = gen_bras_stage(1, "0e", T, H, seed=seed, pilot=pilot, init=init, **gk)
            if E["ok"]: ws[nm] = w
        if sum(k in ws for k in DIRS) >= 2:
            for nm, w in ws.items(): FILMS[nm].append(w); SC[nm].append(n_sc)
            n_sc += 1
    log(f"scènes gardées (au moins deux côtés possibles) : {n_sc} sur {a.n} | films : " + ", ".join(f"{nm} {len(x)}" for nm, x in FILMS.items()) + f" | {time.time() - t_:.0f}s")
    half = n_sc // 2; RES = {}
    for nm, L in FILMS.items():
        W = {k_: np.concatenate([w[k_] for w in L]) for k_ in ("X", "XNH", "A", "TOUCH", "PROP", "CMD")}; b = to_torch(to_np([W])); R3, R11, Q = passe(b)
        ob = np.concatenate([w["POS"][:, :, 0] for w in L]) * H; hd = np.concatenate([w["HAND"] for w in L]) * H; ct = np.concatenate([np.abs(w["TOUCH"]).sum(-1) > 0 for w in L])
        RES[nm] = dict(sc=np.array(SC[nm]), ob=ob, hd=hd, ct=ct, R3=R3, R11=R11, Q=Q, p3=fo(R3).numpy(), p11=fo(R11).numpy())
    # lecteur NEUF par imagination : cases IMAGINÉES de l'image 11 -> où est vraiment l'objet à l'image 11 (jeu libre + première moitié des scènes ; jugé sur la seconde moitié)
    FN, FL = {}, {}
    for k in IM:                                                        # lecteur NEUF « jeu libre seulement » : n'a jamais vu ces scènes (il ne peut pas deviner le résultat d'après leur construction) ; dernier lot de jeu libre gardé pour le juger
        X, Y = torch.cat(Xi[k][:-1]), torch.cat(Yi[:-1]); kk = torch.isfinite(Y).all(-1); FL[k] = cell_fit(X[kk], Y[kk], d, npf, dev)
    dr = OBL[:, e] - OBL[:, t0]; fin = np.isfinite(dr).all(-1); mv = fin & (nrm(dr) > 2); im = fin & (nrm(dr) < 0.3); p3l = fo(P3L).numpy()
    log(f"\n=== 0. JEU LIBRE (250 films jamais vus des lecteurs, un objet) : objet bougé de plus de 2 px entre l'image {t0} et l'image {e} dans {int(mv.sum())} films ({nrm(dr)[mv].mean() if mv.any() else 0:.1f} px), pas bougé dans {int(im.sum())}")
    for k in IM:
        for ln, di in ((f"{k}, lecteur des vraies cases", fo(Xi[k][-1]).numpy() - p3l), (f"{k}, lecteur NEUF (jeu libre seulement)", FL[k](Xi[k][-1]).numpy() - OBL[:, t0])):
            log(f"      {ln:>62s} : objet BOUGÉ -> part du vrai déplacement {float((di[mv] * dr[mv]).sum() / max((dr[mv] ** 2).sum(), 1e-6)):+.0%}, direction {float(np.mean((di[mv] * dr[mv]).sum(-1) / (nrm(di[mv]) * nrm(dr[mv]) + 1e-9))):+.2f} | PAS bougé -> lu déplacé de {nrm(di[im]).mean():.1f} px")
    for k in IM:
        X = [torch.cat(Xi[k])] + [RES[nm]["Q"][k][torch.from_numpy(RES[nm]["sc"] < half)] for nm in RES]; Y = [torch.cat(Yi)] + [torch.from_numpy(RES[nm]["ob"][RES[nm]["sc"] < half, e]).float() for nm in RES]
        X, Y = torch.cat(X), torch.cat(Y); kk = torch.isfinite(Y).all(-1); FN[k] = cell_fit(X[kk], Y[kk], d, npf, dev)
    log(f"\nlecteurs neufs appris sur les cases imaginées ; les parties 1 et 2 sont mesurées sur les {n_sc - half} scènes que le lecteur « moitié » n'a pas vues | {time.time() - t_:.0f}s")

    def stats(di, dr, m):                                               # part du vrai déplacement, direction, longueur lue
        if m.sum() < 3: return "trop peu de films"
        return f"part du vrai déplacement {float((di[m] * dr[m]).sum() / max((dr[m] ** 2).sum(), 1e-6)):+.0%}, direction {float(np.mean((di[m] * dr[m]).sum(-1) / (nrm(di[m]) * nrm(dr[m]) + 1e-9))):+.2f}, lu déplacé de {nrm(di[m]).mean():.1f} px"
    LECT = {"vraies cases de l'image 11 (PLAFOND : ce que l'œil voit)": lambda r: r["p11"] - r["p3"], "recopier l'image 3 (PLANCHER)": lambda r: np.zeros_like(r["p3"])}
    for k in IM:
        LECT[f"{k}, lecteur des vraies cases"] = lambda r, k=k: fo(r["Q"][k]).numpy() - r["p3"]
        LECT[f"{k}, lecteur NEUF (jeu libre seulement)"] = lambda r, k=k: FL[k](r["Q"][k]).numpy() - r["ob"][:, t0]
        LECT[f"{k}, lecteur NEUF (a vu la moitié des scènes)"] = lambda r, k=k: FN[k](r["Q"][k]).numpy() - r["ob"][:, t0]
    log(f"\n=== 1. PAR CÔTÉ : l'objet entre l'image {t0} et l'image {e} (films où il a vraiment bougé de plus de 2 px ; contrôle : films où il n'a pas bougé)")
    for nm, r in RES.items():
        te = r["sc"] >= half; dr = r["ob"][:, e] - r["ob"][:, t0]; mv = te & (nrm(dr) > 2); im = te & (nrm(dr) < 0.3); ctc = r["ct"][:, t0 + 1:e + 1].any(1)
        log(f"   main {nm} : {int(te.sum())} films, contact senti dans {ctc[te].mean():.0%}, objet bougé (> 2 px) dans {int(mv.sum())} ({nrm(dr)[mv].mean() if mv.any() else 0:.1f} px en moyenne), pas bougé dans {int(im.sum())} ; main déplacée de {nrm(r['hd'][:, e] - r['hd'][:, t0])[te].mean():.1f} px")
        for ln, f in LECT.items():
            di = f(r); log(f"      {ln:>62s} : objet BOUGÉ -> {stats(di, dr, mv)} | PAS bougé -> lu déplacé de {nrm(di[im]).mean() if im.any() else float('nan'):.1f} px")
    log(f"\n=== 2. LA MÊME SCÈNE, DEUX CÔTÉS : les deux résultats sont-ils différents ? (paires de côtés d'une même scène où l'objet a bougé de plus de 2 px des deux côtés)")
    names = list(DIRS); PA = []
    for i1 in range(3):
        for i2 in range(i1 + 1, 3):
            r1, r2 = RES[names[i1]], RES[names[i2]]; m1 = {s_: j for j, s_ in enumerate(r1["sc"])}; m2 = {s_: j for j, s_ in enumerate(r2["sc"])}
            for s_ in sorted(set(m1) & set(m2)):
                if s_ < half: continue
                j1, j2 = m1[s_], m2[s_]; d1 = r1["ob"][j1, e] - r1["ob"][j1, t0]; d2 = r2["ob"][j2, e] - r2["ob"][j2, t0]
                if min(np.linalg.norm(d1), np.linalg.norm(d2)) > 2: PA.append((names[i1], j1, names[i2], j2, d1, d2))
    cs = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    log(f"   {len(PA)} paires | VRAI monde : écart entre les deux résultats {np.mean([np.linalg.norm(d1 - d2) for *_, d1, d2 in PA]) if PA else float('nan'):.1f} px, cosinus entre les deux déplacements {np.mean([cs(d1, d2) for *_, d1, d2 in PA]) if PA else float('nan'):+.2f}")
    for ln, f in LECT.items():
        DI = {nm: f(RES[nm]) for nm in names}; ec, ok, co = [], [], []
        for n1, j1, n2, j2, d1, d2 in PA:
            i1, i2 = DI[n1][j1], DI[n2][j2]; ec.append(np.linalg.norm(i1 - i2)); co.append(cs(i1 - i2, d1 - d2))
            ok += [np.linalg.norm(i1 - d1) < np.linalg.norm(i1 - d2), np.linalg.norm(i2 - d2) < np.linalg.norm(i2 - d1)]
        if PA: log(f"   {ln:>62s} : écart entre ses deux résultats {np.mean(ec):.1f} px, dans le sens du vrai écart {np.mean(co):+.2f} | son résultat est plus près du VRAI résultat de SON côté que de celui de l'autre côté : {np.mean(ok):.0%} (hasard 50 %)")
    log(f"fini | {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
