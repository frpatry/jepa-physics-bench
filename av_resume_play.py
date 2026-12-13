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
    p.add_argument("--steps", type=int, default=36); p.add_argument("--K", type=int, default=48); p.add_argument("--hz", type=int, default=12); p.add_argument("--lam", type=float, default=1.0); p.add_argument("--cost", default="fin"); p.add_argument("--keep", type=int, default=0)
    p.add_argument("--dmin", type=float, default=0.12); p.add_argument("--dmax", type=float, default=0.22); p.add_argument("--hmin", type=float, default=0.0); p.add_argument("--hmax", type=float, default=0.0)   # LOIN : --dmin 0.35 --dmax 0.5 (objet–but), --hmin 0.3 --hmax 0.5 (main–objet)
    p.add_argument("--easy", default=""); p.add_argument("--viz", default=""); p.add_argument("--viz_ep", default="0,1,2"); p.add_argument("--viz_every", type=int, default=8)   # VOIR LES PLANS : une planche par épisode et par façon
    p.add_argument("--oracle", type=int, default=1); p.add_argument("--only", default=""); p.add_argument("--gifs", default=""); p.add_argument("--n_gif", type=int, default=3); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1; CZ, CS = rk["ckZ"].to(dev), rk["ckS"].to(dev)
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4), raw=rc.get("raw", 0)).to(dev); m.load_state_dict(rk["m"]); m.eval()
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
    log(f"JOUER EN PLANIFIANT DANS LE RÉSUMÉ : tâche {a.task}, {a.n_ep} épisodes de {a.steps} gestes, tête au pas {rk['it']} (rétroaction en sens bruts : {'oui' if m.raw else 'non'}), {a.K} plans de {a.hz} gestes, note « {a.cost} », suite du plan précédent gardée : {'oui' if a.keep else 'non'}")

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

    fpos = None
    if True:                                     # INSTRUMENT pour les planches et pour la note de diagnostic P/Q : lecteur fin résumé -> position de l'objet et de la main (appris avec les positions du monde : mesure seulement)
        from av_resume_diag import mlp_fit; Xp, Yp = [], []
        for c0 in range(8):
            w0 = gen_world0(250, "0e", T, H, seed=888_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
            for i in (0, 125):
                for wi in (0, 6, nI - 1):
                    Z, S = enc({k_: x[i:i + 125] for k_, x in b.items()}, wi); Xp.append(m.read(Z, S).cpu()); Yp.append(torch.from_numpy(np.concatenate([w0["POS"][i:i + 125, wi:wi + n, 0].mean(1), w0["HAND"][i:i + 125, wi:wi + n].mean(1)], -1) * H).float())
        Xp, Yp = torch.cat(Xp), torch.cat(Yp); ok = torch.isfinite(Yp).all(-1); trp = ok & (torch.arange(len(Xp)) % 8 != 0); tep = ok & ~trp; torch.set_grad_enabled(True); fpos = mlp_fit(Xp[trp], Yp[trp], dev, steps=3000); torch.set_grad_enabled(False)
        e_ = fpos(Xp[tep]) - Yp[tep]; log(f"   lecteur de position (instrument, films jamais vus) : objet {float(e_[:, :2].norm(dim=-1).mean()):.2f} px, main {float(e_[:, 2:].norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")

    def eye(env, blur=0):                        # résumé du PRÉSENT relu par l'œil : ses n dernières images en début de film, la suite figée (rien du futur)
        b1 = env.batch(env.t - n + 1)
        for k_ in ("X", "PROP"): b1[k_][:, n:] = b1[k_][:, n - 1:n]
        b1["PROP"][:, n:, 2:] = 0; b1["TOUCH"][:, n:] = 0; b1["CMD"][:, n:] = 0; b1["A"] = b1["A"].clone(); b1["A"].view(1, T, -1)[:, n:] = 0
        Z, S = enc(b1, 0); r = m.read(Z, S)
        if not blur: return r, None
        m.train(); R = torch.cat([m.read(Z, S) for _ in range(blur)]); m.eval(); return r, R
    def goal(env, hands, sens=False):            # image-but figée (objet au but), une par plan : sa main dessinée en hands[k] ; yeux seuls (sens=True : avec les sens muets de ce film figé)
        b = env.batch(env.t - T + 1); K = len(hands); g = np.stack([(env.frame(env.g, h, env.g_ang) * 255).round().astype(np.uint8) for h in hands])
        b = {k_: torch.zeros_like(x).repeat(K, *([1] * (x.dim() - 1))) for k_, x in b.items()}; b["X"] = torch.from_numpy(np.repeat(g[:, None], T, 1))
        b["PROP"] = torch.from_numpy(np.repeat(np.concatenate([hands, np.zeros_like(hands)], -1)[:, None], T, 1).astype(np.float32)); Z, S = enc(b, nI - 1); return m.read(Z, S if sens else None)
    def ends(env, cand, gh):                     # où chaque plan amène sa main (son bras : position + somme des gestes, sans rien savoir des objets) ; gh = 0 : main laissée où elle est
        out = []
        for c in cand:
            h = env.Hp.copy()
            for g in (c if gh else ()): h = env.place(h + np.clip(g, -VMAX, VMAX))
            out.append(h)
        return np.stack(out)
    def felt(env): return rawsens(env.batch(env.t - T + 1))[:, T - 1]      # ses sens bruts de l'image qui vient d'arriver
    def roll(r, cand):                           # r (K, D), cand (K, Hh, 2) -> (K, Hh, D)
        c = torch.from_numpy(cand).float().to(dev) / 0.05; out = []
        for j in range(c.size(1)): r = m.step(r, c[:, j]); out.append(r)
        return torch.stack(out, 1)
    seg = 4; ns = -(-a.hz // seg)
    def expand(s_): return np.repeat(np.clip(s_, -VMAX, VMAX), seg, 1)[:, :a.hz].astype(np.float32)
    def draw(rng, K): s_ = rng.normal(0, 0.06, (K, ns, 2)); s_[0] = 0; return s_
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    PN = dict(on=False, g=None)                  # DIAGNOSTIC (pas une méthode) : note = distance au but de la position de l'objet LUE dans l'imaginé par l'instrument
    def cost(r, R, rg, cand, lam):
        if PN["on"]:
            im = roll(r.expand(len(cand), -1), cand); dd = (fpos(im.flatten(0, 1).cpu())[:, :2].view(len(cand), -1, 2) - torch.from_numpy(PN["g"]).float()).norm(dim=-1); c = (dd[:, -1] if a.cost == "fin" else dd.mean(1)).to(dev)
            if lam > 0: c = z(c) - lam * z(contact(im.flatten(0, 1)).view(len(cand), -1).mean(1))
            return c.cpu().numpy()
        im = roll(r.expand(len(cand), -1), cand); dg = lambda im_: (im_[:, -1] - rg).abs().mean(-1) if a.cost == "fin" else (im_ - rg[:, None]).abs().mean((1, 2)); c = dg(im)
        if R is not None: c = torch.stack([dg(roll(r_.expand(len(cand), -1), cand)) for r_ in R[:, None]]).mean(0)
        if lam > 0: c = z(c) - lam * z(contact(im.flatten(0, 1)).view(len(cand), -1).mean(1))
        return c.cpu().numpy()
    def withprev(cand, prev):                    # GARDER LA SUITE du plan choisi au geste précédent parmi les candidats (sinon un plan « pousser puis ramener » est oublié après son 1er geste)
        return cand if prev is None or not a.keep else np.concatenate([cand, np.concatenate([prev[1:], prev[-1:]])[None]])
    VZ = dict(on=False, j=0, rec=[])
    def snap(env, cand, c, i, r):                   # INSTRUMENT (pour l'œil du user) : le trajet de la main de chaque plan (son bras : position + somme des gestes) ; chaque plan joué pour de vrai pour savoir lequel était le meilleur
        paths, tru, obj = [], [], None
        for q, cd in enumerate(cand):
            h = env.Hp.copy(); pa = [h.copy()]; e = copy.deepcopy(env); po = [e.P.copy()]
            for g in cd: h = env.place(h + np.clip(g, -VMAX, VMAX)); pa.append(h.copy()); e.step(g, render=False); po.append(e.P.copy())
            paths.append(np.stack(pa)); tru.append(e.dist())
            if q == i: obj = np.stack(po)
        im = fpos(torch.cat([r, roll(r, cand[i:i + 1])[0]]).cpu()).numpy() / H; e2 = copy.deepcopy(env)      # ce qu'il IMAGINE pour le plan choisi, pas à pas (lu par l'instrument) ; puis le plan joué pour de vrai et relu par l'œil : lecture du VRAI résumé d'arrivée
        for g in cand[i]: e2.step(g)
        rd = fpos(eye(e2)[0].cpu()).numpy()[0] / H
        VZ["rec"].append(dict(im=im, rd=rd, hreal=np.stack([env.Hp] + [e2.HAND[t] for t in range(env.t + 1, e2.t + 1)]), j=VZ["j"], img=env.X[env.t].copy(), paths=np.stack(paths), c=np.asarray(c), i=i, best=int(np.argmin(tru)), obj=obj, g=env.g.copy(), d=env.dist() * H, gain=(env.dist() - np.array(tru)) * H))
    def planche(path, titre):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        R_ = VZ["rec"]; n_ = len(R_); nc = -(-n_ // 2); fig, ax = plt.subplots(2, nc, figsize=(3.6 * nc, 8.6), squeeze=False)
        for a_ in ax.flat: a_.axis("off")
        for a_, s_ in zip(ax.flat, R_):
            a_.imshow(np.clip(s_["img"], 0, 1), extent=(0, 1, 1, 0), interpolation="nearest"); rk = np.argsort(np.argsort(s_["c"])) / max(len(s_["c"]) - 1, 1)
            for pa, r_ in zip(s_["paths"], rk): a_.plot(pa[:, 0], pa[:, 1], color=plt.cm.coolwarm(r_), lw=0.4, alpha=0.35)
            pb = s_["paths"][s_["best"]]; a_.plot(pb[:, 0], pb[:, 1], color="lime", lw=1.4, ls=":")
            a_.plot(s_["hreal"][:, 0], s_["hreal"][:, 1], color="yellow", lw=2.2); a_.plot(s_["obj"][:, 0], s_["obj"][:, 1], color="cyan", lw=2.2)
            a_.plot(s_["im"][:, 2], s_["im"][:, 3], color="orange", lw=1.8, ls="--", marker=".", ms=4); a_.plot(s_["im"][:, 0], s_["im"][:, 1], color="magenta", lw=1.8, ls="--", marker=".", ms=4)
            a_.plot(s_["rd"][0], s_["rd"][1], marker="+", color="magenta", ms=11, mew=2); a_.plot(s_["rd"][2], s_["rd"][3], marker="+", color="orange", ms=11, mew=2)
            a_.plot(*s_["g"], marker="x", color="white", ms=9, mew=2); a_.set_xlim(0, 1); a_.set_ylim(1, 0)
            a_.set_title(f"geste {s_['j']} | objet à {s_['d']:.1f} px du but\nson choix {s_['gain'][s_['i']]:+.1f} px, le vrai meilleur {s_['gain'][s_['best']]:+.1f}", fontsize=8)
        fig.suptitle(titre + "\nPLAN CHOISI — en vrai : JAUNE = sa main, CYAN = l'objet | ce qu'il IMAGINE (pointillés, lus par l'instrument) : ORANGE = sa main, MAGENTA = l'objet"
                     "\n+ = lecture de l'instrument sur le VRAI résumé d'arrivée (son erreur propre) | vert pointillé fin = main du plan vraiment le meilleur | traits fins = les autres plans | croix = le but", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.subplots_adjust(hspace=0.22); fig.savefig(path, dpi=70); plt.close(fig); VZ["rec"] = []
    def choose(env, rng, r, R, lam, cem, gh, prev):
        s_ = draw(rng, a.K); cand = withprev(expand(s_), prev); c = cost(r, R, goal(env, ends(env, cand, gh)), cand, lam)
        for _ in range(3 if cem else 0):
            el = s_[np.argsort(c[:a.K])[:8]]; s_ = np.concatenate([el, np.clip(el.mean(0) + np.maximum(el.std(0), 0.01) * rng.normal(0, 1, (a.K - 8, ns, 2)), -VMAX, VMAX)])
            cand = withprev(expand(s_), prev); c = cost(r, R, goal(env, ends(env, cand, gh)), cand, lam)
        i = int(np.argmin(c))
        if VZ["on"] and VZ["j"] % a.viz_every == 0: snap(env, cand, c, i, r)
        return cand[i]
    def oracle(env, rng, prev):                  # mêmes règles : suite du plan précédent gardée, note = distance vraie (moyenne sur les pas du plan, ou à la fin)
        cand = withprev(expand(draw(rng, 24)), prev); ds = []
        for c in cand:
            e = copy.deepcopy(env); dd = []
            for g in c: e.step(g, render=False); dd.append(e.dist())
            ds.append(dd[-1] if a.cost == "fin" else float(np.mean(dd)))
        return cand[int(np.argmin(ds))]

    from scipy.stats import spearmanr; from av_judge import auc; DG = {}
    def diag(env, rng):                          # CONTRE-VÉRIFICATION (instrument) au 1er geste : les 48 plans joués POUR DE VRAI ; sa note les classe-t-elle comme la réalité ?
        cand = expand(draw(rng, a.K)); tru, tch, mv = [], [], []
        for c in cand:
            e = copy.deepcopy(env)
            for g in c: e.step(g, render=False)
            tru.append(e.dist() * H); tch.append(bool(np.abs(e.TOUCH[env.t + 1:e.t + 1]).sum() > 0)); mv.append(float(np.linalg.norm(e.P - env.P)) * H)
        tru, tch, mv = np.array(tru), np.array(tch), np.array(mv); r, R = eye(env, 8); im = roll(r.expand(len(cand), -1), cand); V = {}
        for nm_, gh, sens in (("main du but laissée où elle est", 0, False), ("main du but où le plan l'amène", 1, False), ("main où le plan l'amène + but lu AVEC ses sens muets", 1, True)):
            rg = goal(env, ends(env, cand, gh), sens); V[nm_] = (im[:, -1] - rg).abs().mean(-1).cpu().numpy(); V[nm_ + ", moyenne sur les pas"] = (im - rg[:, None]).abs().mean((1, 2)).cpu().numpy()
        rg = goal(env, ends(env, cand, 1)); V["main où le plan l'amène, 8 départs flous"] = torch.stack([(roll(r_.expand(len(cand), -1), cand)[:, -1] - rg).abs().mean(-1) for r_ in R[:, None]]).mean(0).cpu().numpy()
        ct = contact(im.flatten(0, 1)).view(len(cand), -1).mean(1).cpu().numpy(); D_ = DG.setdefault("_", dict(touch=[], auc=[], same=[], var=[])); D_["touch"].append(tch.mean()); D_["var"].append(tru.std())
        if 0 < tch.sum() < len(tch): D_["auc"].append(auc(ct, tch))
        D_["same"].append(float(np.argmin(V["main du but où le plan l'amène"]) == np.argmin(V["main où le plan l'amène, 8 départs flous"])))
        for k_, c in V.items():
            A = DG.setdefault(k_, dict(rho=[], rho_mv=[], gain=[], zero=[], pen=[])); A["gain"].append(env.dist() * H - tru[int(np.argmin(c))]); A["zero"].append(float(np.argmin(c) == 0))
            if 3 <= tch.sum() <= len(tch) - 3: zc = (c - c.mean()) / (c.std() + 1e-9); A["pen"].append(float(zc[tch].mean() - zc[~tch].mean()))
            if tru.std() > 0.05: A["rho"].append(spearmanr(c, tru)[0])
            ix = np.where(mv >= 0.5)[0]
            if len(ix) >= 5 and tru[ix].std() > 0.3: A["rho_mv"].append(spearmanr(c[ix], tru[ix])[0])

    #        nom : (yeux tous les k gestes [0 = au début seulement], sentir, poids du contact, plans affinés, départs flous)
    POL = {"hasard": None, "Z ancienne base (main du but laissée où elle est = 1er essai)": (1, 0, 0.0, 0, 0, 0), "A base (yeux à chaque geste, main du but où le plan l'amène)": (1, 0, 0.0, 0, 0, 1), "B en sentant, yeux au début seulement": (0, 1, 0.0, 0, 0, 1),
           "C en sentant + yeux tous les 4 gestes": (4, 1, 0.0, 0, 0, 1), "D base + boussole du contact": (1, 0, a.lam, 0, 0, 1), "E base + plans affinés": (1, 0, 0.0, 1, 0, 1), "F base + départs flous": (1, 0, 0.0, 0, 8, 1), "G tout (C + D + E)": (4, 1, a.lam, 1, 0, 1), "P diagnostic : note = position de l'objet lue dans l'imaginé": (1, 0, 0.0, 0, 0, 1), "Q diagnostic : P + boussole du contact": (1, 0, a.lam, 0, 0, 1),
           "oracle de la recherche (vrai monde)": "oracle"}
    if not m.raw: POL = {k: x for k, x in POL.items() if not (isinstance(x, tuple) and x[1])}
    if not a.oracle: POL.pop("oracle de la recherche (vrai monde)")
    if a.only: POL = {k: x for k, x in POL.items() if k == "hasard" or k[0] in a.only.split(",") or k.split()[0] in a.only.split(",")}
    if a.gifs: os.makedirs(a.gifs, exist_ok=True)
    RES = {k: [] for k in POL}
    for ep in range(a.n_ep):
        for nm, cf in POL.items():
            env = Push0(ep, task=a.task, dmin=a.dmin, dmax=a.dmax, hd=(a.hmin, a.hmax) if a.hmax > 0 else None, easy=a.easy or None, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + a.steps); rng = np.random.default_rng(40_000 + ep)
            for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.0 if a.easy else 0.03, 2), -VMAX, VMAX))   # test facile : main immobile avant de jouer (sinon elle quitte sa place derrière l'objet)
            t0 = env.t; D = [env.dist() * H]; r = R = None; G = []; prev = None
            if nm == next(iter(POL)): diag(env, np.random.default_rng(70_000 + ep))
            for j in range(a.steps):
                if cf is None: g = np.clip(rng.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32)
                elif cf == "oracle": prev = oracle(env, rng, prev); g = prev[0]
                else:
                    k_eye, feel, lam, cem, blur, gh = cf
                    if r is None or (k_eye and j % k_eye == 0): r, R = eye(env, blur)
                    PN["on"] = nm[0] in "PQ"; PN["g"] = env.g * H
                    VZ["on"] = bool(a.viz) and str(ep) in a.viz_ep.split(","); VZ["j"] = j
                    prev = choose(env, rng, r, R, lam, cem, gh, prev); g = prev[0]
                env.step(g); D.append(env.dist() * H); G.append(float(np.linalg.norm(g)) * H)
                if isinstance(cf, tuple) and cf[1]: r = m.feel(m.step(r, torch.from_numpy(env.CMD[env.t]).float().to(dev)[None] / 0.05), felt(env))
            D = np.array(D); Pp = env.POS[t0:env.t + 1] * H; mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(env.TOUCH[t0 + 1:env.t + 1]).sum(-1) > 0; push = mvs > 0.2
            RES[nm].append(dict(d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), touch=tc.mean(), any=tc.any(), first=int(np.argmax(tc)) if tc.any() else a.steps, path=mvs.sum(), pushes=int(push.sum()),
                                good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan, still=float((np.array(G) < 0.05).mean()), gmean=float(np.mean(G)), hand=float(np.linalg.norm(env.HAND[env.t] - env.HAND[t0])) * H, hg=float(np.linalg.norm(env.HAND[env.t] - env.g)) * H, second=bool(tc[a.steps // 2:].any())))
            if VZ["rec"]: os.makedirs(a.viz, exist_ok=True); planche(os.path.join(a.viz, f"plans_{nm.split()[0]}_ep{ep}.jpg"), f"{nm[:60]} — épisode {ep} : objet de {D[0]:.1f} à {D[-1]:.1f} px du but")
            if a.gifs and ep < a.n_gif: save_gif(env, t0, os.path.join(a.gifs, f"{nm.split()[0]}_ep{ep}.gif"), f"{nm[:34]} | {D[0]:.1f} -> {D[-1]:.1f} px")
        if (ep + 1) % 5 == 0: log(f"   épisode {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    D_ = DG.pop("_"); log(f"\n=== CONTRE-VÉRIFICATION AU 1er GESTE ({a.n_ep} scènes, 48 plans de {a.hz} gestes joués pour de vrai) : plans qui touchent l'objet {np.mean(D_['touch']):.0%} | les plans diffèrent en vrai de {np.mean(D_['var']):.2f} px | "
        f"contact annoncé (moyenne sur le plan) contre vrai contact : {np.mean(D_['auc']):.2f} (0.50 = hasard) | les départs flous choisissent le même plan que le départ net dans {np.mean(D_['same']):.0%} des scènes")
    for k_, A in DG.items(): log(f"   {k_:>62s} | accord avec la vraie distance au but {np.mean(A['rho']):+.2f} ({len(A['rho'])} scènes), parmi les plans qui déplacent l'objet {np.mean(A['rho_mv']) if A['rho_mv'] else float('nan'):+.2f} ({len(A['rho_mv'])}) | plan choisi : gain {np.mean(A['gain']):+.2f} px, « ne rien faire » {np.mean(A['zero']):.0%} | LA NOTE PUNIT-ELLE LE CONTACT ? plans qui touchent − plans qui ne touchent pas : {np.mean(A['pen']) if A['pen'] else float('nan'):+.2f} écart-type de note (positif = touchés jugés pires ; {len(A['pen'])} scènes)")
    se = lambda x: float(np.std(x) / np.sqrt(len(x))); col = lambda nm, k: np.array([r[k] for r in RES[nm]], float)
    log(f"\n=== RÉSULTAT ({a.n_ep} épisodes identiques pour toutes les façons, {a.steps} gestes ; distance objet–but au départ {col('hasard', 'd0').mean():.1f} px ; ± = erreur standard)")
    log("    JOUE-T-IL AVEC L'OBJET ? puis le score. « mieux que le hasard » = différence épisode par épisode (appariée)")
    for nm in POL:
        f = col(nm, "fin"); dif = f - col("hasard", "fin")
        log(f"--- {nm}\n      touche l'objet dans {col(nm, 'any').mean():.0%} des épisodes (1er contact au geste {col(nm, 'first').mean():.0f}), y revient en 2e moitié {col(nm, 'second').mean():.0%}, gestes au contact {col(nm, 'touch').mean():.0%} | objet déplacé de {col(nm, 'path').mean():.1f} px en tout, "
            f"poussées qui le rapprochent du but {np.nanmean(col(nm, 'good')):.0%}\n      gestes « ne rien faire » {col(nm, 'still').mean():.0%}, geste moyen {col(nm, 'gmean').mean():.1f} px, main à la fin : à {col(nm, 'hand').mean():.1f} px de son départ, à {col(nm, 'hg').mean():.1f} px du centre du but\n      objet rapproché à la fin de {f.mean():+.2f} ± {se(f):.2f} px (meilleur moment {col(nm, 'best').mean():+.2f}) | rapproché de plus de 2 px : {(f > 2).mean():.0%} | éloigné de plus de 2 px : {(f < -2).mean():.0%} | mieux que le hasard : {dif.mean():+.2f} ± {se(dif):.2f} px")
    log("\n=== EN GROS (bon, pas parfait) : part du chemin objet → but parcourue à la fin (1 = au but, 0 = rien, négatif = éloigné)")
    for nm in POL:
        fr = col(nm, "fin") / col(nm, "d0"); frb = col(nm, "best") / col(nm, "d0")
        log(f"   {nm[:44]:>44s} | part du chemin {fr.mean():+.2f} ± {se(fr):.2f} (médiane {np.median(fr):+.2f}, meilleur moment {frb.mean():+.2f}) | épisodes rapprochés d'au moins un quart du chemin {(fr >= 0.25).mean():.0%}, de la moitié {(fr >= 0.5).mean():.0%} | éloignés d'un quart {(fr <= -0.25).mean():.0%} | arrive à moins de 3 px du but {((col(nm, 'd0') - col(nm, 'fin')) < 3).mean():.0%}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
