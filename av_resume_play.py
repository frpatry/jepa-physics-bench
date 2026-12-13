"""
JOUER EN PLANIFIANT DANS LE RÉSUMÉ (13 déc. 2026) — plusieurs FAÇONS DE PLANIFIER comparées sur les MÊMES épisodes (tâche « objet » : amener l'objet au but).
Rien n'est entraîné dans le bébé ni dans la tête. Aucune position du monde ne sert à décider (positions = mesure seulement).
À chaque geste : il tire des plans, les imagine dans son résumé, joue le PREMIER geste du meilleur, puis recommence.
  hasard   un geste tiré comme le premier geste d'un plan (plancher)
  A base   yeux à chaque geste : résumé relu par l'œil (présent, rien du futur), coût = écart résumé imaginé ↔ résumé de l'image-but (sa main dessinée où elle est)
  B        (idée 1) EN SENTANT, yeux au début seulement : après chaque geste JOUÉ, le résumé avance d'un pas puis est corrigé par ses sens bruts (toucher, ouïe, bras)
  C        (idée 1) en sentant + yeux tous les 4 gestes
  D        (idée 2) base + BOUSSOLE DU CONTACT : coût − contact annoncé par son toucher imaginé (petit lecteur appris sur le jeu libre, sur SON toucher)
  E        (idée 4) base + PLANS AFFINÉS : 3 tours, on retire des plans autour des 8 meilleurs
  F        (idée 5) base + DÉPARTS FLOUS : chaque plan imaginé depuis 8 lectures floues du départ, coût moyen
  G        tout : C + D + E
  oracle   mêmes plans (24) joués POUR DE VRAI sur des copies, on prend le vrai meilleur (plafond de cette recherche)
  python av_resume_play.py --ckpt .../bebe5loc_0e_70k.pt --res .../resume5_nofut_sent.pt --gifs /kaggle/working/gifs
"""
import argparse, copy, os, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_resume import Resume, ridge
import av_plan0
from av_plan0 import Push0, VMAX, save_gif


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--res", required=True); p.add_argument("--task", default="objet"); p.add_argument("--n_ep", type=int, default=30)
    p.add_argument("--steps", type=int, default=36); p.add_argument("--K", type=int, default=48); p.add_argument("--hz", type=int, default=12); p.add_argument("--lam", type=float, default=1.0); p.add_argument("--cost", default="fin")
    p.add_argument("--oracle", type=int, default=1); p.add_argument("--only", default=""); p.add_argument("--gifs", default=""); p.add_argument("--n_gif", type=int, default=4); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1; CZ, CS = rk["ckZ"].to(dev), rk["ckS"].to(dev)
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4), raw=rc.get("raw", 0)).to(dev); m.load_state_dict(rk["m"]); m.eval()
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
    log(f"JOUER EN PLANIFIANT DANS LE RÉSUMÉ : tâche {a.task}, {a.n_ep} épisodes de {a.steps} gestes, tête au pas {rk['it']} (rétroaction en sens bruts : {'oui' if m.raw else 'non'}), {a.K} plans de {a.hz} gestes, coût « {a.cost} »")

    def enc(b, win):                             # lot (B, T, ...) -> cases et sens de la fenêtre `win`, dé-datés
        tok, _ = to_tok0(b, st, v, P_, dev); B = len(tok); sl = slice(win, win + n)
        za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
        return za[:, :nv].view(B, T, npf, d)[:, sl].mean(1) - CZ[win], za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)[:, sl].mean(1) - CS[win]
    def rawsens(b): tok, _ = to_tok0(b, st, v, P_, dev); return torch.cat([tok[:, nv:nv + T], tok[:, nv + T:nv + 2 * T, :8], tok[:, nv + 2 * T:nv + 3 * T, :4]], -1)

    # ---------- petit lecteur « contact » : son toucher (latent de l'œil, vrais films du jeu libre) -> y a-t-il un contact ; lu ensuite sur le toucher ANNONCÉ
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}; Xc, Yc = [], []
    for c0 in range(4):
        w0 = gen_world0(250, "0e", T, H, seed=777_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        for i in (0, 125):
            for wi in (0, 6, nI - 1): Xc.append(enc({k_: x[i:i + 125] for k_, x in b.items()}, wi)[1][:, 1].cpu()); Yc.append(torch.from_numpy(np.abs(w0["TOUCH"][i:i + 125, wi:wi + n]).sum((1, 2)) > 0).float())
    Xc, Yc = torch.cat(Xc), torch.cat(Yc); tr = torch.arange(len(Xc)) % 2 == 1; ft = ridge(Xc[tr], Yc[tr][:, None]); s_ = ft(Xc[~tr])[:, 0]; y_ = Yc[~tr] > 0
    log(f"   lecteur « contact » sur son vrai toucher (moitié jamais vue) : note moyenne avec contact {float(s_[y_].mean()):.2f}, sans contact {float(s_[~y_].mean()):.2f} | {time.time() - t_:.0f}s")
    contact = lambda r: ft(m.sh(r).view(-1, 3, d)[:, 1].cpu())[:, 0].to(dev)

    def eye(env, blur=0):                        # résumé du PRÉSENT relu par l'œil : ses n dernières images en début de film, la suite figée (rien du futur)
        b1 = env.batch(env.t - n + 1)
        for k_ in ("X", "PROP"): b1[k_][:, n:] = b1[k_][:, n - 1:n]
        b1["PROP"][:, n:, 2:] = 0; b1["TOUCH"][:, n:] = 0; b1["CMD"][:, n:] = 0; b1["A"] = b1["A"].clone(); b1["A"].view(1, T, -1)[:, n:] = 0
        Z, S = enc(b1, 0); r = m.read(Z, S)
        if not blur: return r, None
        m.train(); R = torch.cat([m.read(Z, S) for _ in range(blur)]); m.eval(); return r, R
    def goal(env):                               # image-but figée (objet au but, sa main où elle est), yeux seuls
        b = env.batch(env.t - T + 1); g = (env.frame(env.g, env.Hp, env.g_ang) * 255).round().astype(np.uint8)
        b["X"] = torch.from_numpy(np.repeat(g[None, None], T, 1)); b["A"] = torch.zeros_like(b["A"]); b["TOUCH"] = torch.zeros_like(b["TOUCH"]); b["CMD"] = torch.zeros_like(b["CMD"])
        b["PROP"] = torch.from_numpy(np.repeat(np.concatenate([env.Hp, np.zeros(2, np.float32)])[None, None], T, 1).astype(np.float32)); return m.read(enc(b, nI - 1)[0], None)
    def felt(env): return rawsens(env.batch(env.t - T + 1))[:, T - 1]      # ses sens bruts de l'image qui vient d'arriver
    def roll(r, cand):                           # r (K, D), cand (K, Hh, 2) -> (K, Hh, D)
        c = torch.from_numpy(cand).float().to(dev) / 0.05; out = []
        for j in range(c.size(1)): r = m.step(r, c[:, j]); out.append(r)
        return torch.stack(out, 1)
    seg = 4; ns = -(-a.hz // seg)
    def expand(s_): return np.repeat(np.clip(s_, -VMAX, VMAX), seg, 1)[:, :a.hz].astype(np.float32)
    def draw(rng, K): s_ = rng.normal(0, 0.06, (K, ns, 2)); s_[0] = 0; return s_
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    def cost(r, R, rg, cand, lam):
        im = roll(r.expand(len(cand), -1), cand); dg = lambda im_: (im_[:, -1] - rg).abs().mean(-1) if a.cost == "fin" else (im_ - rg[:, None]).abs().mean((1, 2)); c = dg(im)
        if R is not None: c = torch.stack([dg(roll(r_.expand(len(cand), -1), cand)) for r_ in R[:, None]]).mean(0)
        if lam > 0: c = z(c) - lam * z(contact(im.flatten(0, 1)).view(len(cand), -1).mean(1))
        return c.cpu().numpy()
    def choose(env, rng, r, R, lam, cem):
        rg = goal(env); s_ = draw(rng, a.K); c = cost(r, R, rg, expand(s_), lam)
        for _ in range(3 if cem else 0):
            el = s_[np.argsort(c)[:8]]; s_ = np.concatenate([el, np.clip(el.mean(0) + np.maximum(el.std(0), 0.01) * rng.normal(0, 1, (a.K - 8, ns, 2)), -VMAX, VMAX)]); c = cost(r, R, rg, expand(s_), lam)
        return expand(s_)[int(np.argmin(c)), 0]
    def oracle(env, rng):
        cand = expand(draw(rng, 24)); ds = []
        for c in cand:
            e = copy.deepcopy(env)
            for g in c: e.step(g, render=False)
            ds.append(e.dist())
        return cand[int(np.argmin(ds)), 0]

    #        nom : (yeux tous les k gestes [0 = au début seulement], sentir, poids du contact, plans affinés, départs flous)
    POL = {"hasard": None, "A base (yeux à chaque geste)": (1, 0, 0.0, 0, 0), "B en sentant, yeux au début seulement": (0, 1, 0.0, 0, 0), "C en sentant + yeux tous les 4 gestes": (4, 1, 0.0, 0, 0),
           "D base + boussole du contact": (1, 0, a.lam, 0, 0), "E base + plans affinés": (1, 0, 0.0, 1, 0), "F base + départs flous": (1, 0, 0.0, 0, 8), "G tout (C + D + E)": (4, 1, a.lam, 1, 0), "oracle de la recherche (vrai monde)": "oracle"}
    if not m.raw: POL = {k: x for k, x in POL.items() if not (isinstance(x, tuple) and x[1])}
    if not a.oracle: POL.pop("oracle de la recherche (vrai monde)")
    if a.only: POL = {k: x for k, x in POL.items() if k == "hasard" or k[0] in a.only.split(",") or k.split()[0] in a.only.split(",")}
    if a.gifs: os.makedirs(a.gifs, exist_ok=True)
    RES = {k: [] for k in POL}
    for ep in range(a.n_ep):
        for nm, cf in POL.items():
            env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + a.steps); rng = np.random.default_rng(40_000 + ep)
            for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
            t0 = env.t; D = [env.dist() * H]; r = R = None
            for j in range(a.steps):
                if cf is None: g = np.clip(rng.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32)
                elif cf == "oracle": g = oracle(env, rng)
                else:
                    k_eye, feel, lam, cem, blur = cf
                    if r is None or (k_eye and j % k_eye == 0): r, R = eye(env, blur)
                    g = choose(env, rng, r, R, lam, cem)
                env.step(g); D.append(env.dist() * H)
                if isinstance(cf, tuple) and cf[1]: r = m.feel(m.step(r, torch.from_numpy(env.CMD[env.t]).float().to(dev)[None] / 0.05), felt(env))
            D = np.array(D); Pp = env.POS[t0:env.t + 1] * H; mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(env.TOUCH[t0 + 1:env.t + 1]).sum(-1) > 0; push = mvs > 0.2
            RES[nm].append(dict(d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), touch=tc.mean(), any=tc.any(), first=int(np.argmax(tc)) if tc.any() else a.steps, path=mvs.sum(), pushes=int(push.sum()),
                                good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan, second=bool(tc[a.steps // 2:].any())))
            if a.gifs and ep < a.n_gif: save_gif(env, t0, os.path.join(a.gifs, f"{nm.split()[0]}_ep{ep}.gif"), f"{nm[:34]} | {D[0]:.1f} -> {D[-1]:.1f} px")
        if (ep + 1) % 5 == 0: log(f"   épisode {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    se = lambda x: float(np.std(x) / np.sqrt(len(x))); col = lambda nm, k: np.array([r[k] for r in RES[nm]], float)
    log(f"\n=== RÉSULTAT ({a.n_ep} épisodes identiques pour toutes les façons, {a.steps} gestes ; distance objet–but au départ {col('hasard', 'd0').mean():.1f} px ; ± = erreur standard)")
    log("    JOUE-T-IL AVEC L'OBJET ? puis le score. « mieux que le hasard » = différence épisode par épisode (appariée)")
    for nm in POL:
        f = col(nm, "fin"); dif = f - col("hasard", "fin")
        log(f"--- {nm}\n      touche l'objet dans {col(nm, 'any').mean():.0%} des épisodes (1er contact au geste {col(nm, 'first').mean():.0f}), y revient en 2e moitié {col(nm, 'second').mean():.0%}, gestes au contact {col(nm, 'touch').mean():.0%} | objet déplacé de {col(nm, 'path').mean():.1f} px en tout, "
            f"poussées qui le rapprochent du but {np.nanmean(col(nm, 'good')):.0%}\n      objet rapproché à la fin de {f.mean():+.2f} ± {se(f):.2f} px (meilleur moment {col(nm, 'best').mean():+.2f}) | rapproché de plus de 2 px : {(f > 2).mean():.0%} | éloigné de plus de 2 px : {(f < -2).mean():.0%} | mieux que le hasard : {dif.mean():+.2f} ± {se(dif):.2f} px")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
