"""
PLANIFIER DANS LE RÉSUMÉ — TEST AVANT DE JOUER (12 déc. 2026, plan du user) : rien n'est joué, rien n'est entraîné dans le bébé ni dans la tête.
Pour chaque scène (physique de Push0, 15 gestes de mise en route), on tire des plans, on les JOUE POUR DE VRAI sur des copies du monde (instrument)
et on regarde si le résumé IMAGINÉ les classe comme la réalité. Quatre façons de planifier (demandées par le user) :
  1  pas à pas                       : 1 geste (16 directions × 2 amplitudes + ne rien faire)
  2  pas à pas, POUSSÉE MINIMALE     : un « pas » = une poussée courte (16 directions × 2, 4 ou 6 gestes × 2 forces) ; on ne garde que celles qui déplacent
     l'objet EN IMAGINATION d'au moins 2 px (au-dessus du flou), minimum qui baisse près du but : min(2 px, moitié de la distance au but), plancher 0.5 px
     (déplacement et distance lus par l'INSTRUMENT ; pour jouer il faudra une lecture latente)
  3  long terme + moyenne            : plans de 8 et 12 gestes ; coût à la fin / moyenné sur les pas du plan / départ moyenné sur 8 lectures floues
  4  très long terme                 : 24 gestes d'un coup, 10 plans, puis la MOYENNE des plans pondérée par leur note imaginée
Coûts : (a) écart direct résumé imaginé ↔ résumé du but (image-but lue yeux seuls, la main dessinée là où le plan l'amène : --goal_hand 2) ;
        (b) INSTRUMENT : position de l'objet lue par un lecteur fin dans le résumé imaginé (étiquettes de position : mesure seulement, pas pour jouer) ;
        (c) PLAFOND DU COÛT : les mêmes coûts sur le VRAI résumé d'arrivée (le plan joué pour de vrai) -> sépare « imagination » et « coût ».
  python av_resume_plan.py --ckpt .../bebe5loc_0e_70k.pt --res .../resume3_loc70_20k.pt --task objet
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_resume import Resume
from av_resume_diag import mlp_fit
import av_plan0
from av_plan0 import Push0, VMAX


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--res", required=True); p.add_argument("--task", default="objet"); p.add_argument("--n_ep", type=int, default=40)
    p.add_argument("--task_scale", type=float, default=1.0); p.add_argument("--K", type=int, default=48); p.add_argument("--check", type=int, default=0); p.add_argument("--n_chunk", type=int, default=8); p.add_argument("--nofut", type=int, default=1); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4), raw=rc.get("raw", 0)).to(dev); m.load_state_dict(rk["m"]); m.eval(); ckZ, ckS = rk["ckZ"].to(dev)[nI - 1], rk["ckS"].to(dev)[nI - 1]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
    log(f"PLANIFIER DANS LE RÉSUMÉ, test avant de jouer : tâche {a.task}, {a.n_ep} scènes, tête au pas {rk['it']}, {a.K} plans par scène")

    @torch.no_grad()
    def enc(bs, first=False, win=None):                    # lots (1, T, ...) -> cases et sens de la DERNIÈRE fenêtre (les n dernières images), dé-datés ; first : la PREMIÈRE fenêtre
        Zs_, Ss_ = [], []; win = 0 if first else nI - 1 if win is None else win; sl = slice(win, win + n); cz, cs = rk["ckZ"].to(dev)[win], rk["ckS"].to(dev)[win]
        for i in range(0, len(bs), 64):
            b = {k: torch.cat([x[k] for x in bs[i:i + 64]]) for k in bs[0]}; tok, _ = to_tok0(b, st, v, P_, dev); B = len(tok)
            za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
            Zs_.append(za[:, :nv].view(B, T, npf, d)[:, sl].mean(1) - cz); Ss_.append(za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)[:, sl].mean(1) - cs)
        return torch.cat(Zs_), torch.cat(Ss_)

    @torch.no_grad()
    def roll(r, cand):                           # r (K, D), cand (K, Hh, 2) gestes bruts -> résumés imaginés à chaque pas (K, Hh, D)
        c = torch.from_numpy(cand).float().to(dev) / 0.05; out = []
        for j in range(c.size(1)): r = m.step(r, c[:, j]); out.append(r)
        return torch.stack(out, 1)

    # ---------- INSTRUMENT : lecteur fin de la position de l'objet, appris sur le jeu libre (vrais résumés)
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}; Xs, Ys = [], []
    with torch.no_grad():
        for c0 in range(8):
            w0 = gen_world0(250, "0e", T, H, seed=888_000 + c0, nobj=(1, 1), **{**we, "obj_scale": a.task_scale if c0 % 2 else float(wkw.get("obj_scale", 1.0))}); b = to_torch(to_np([w0]))
            for i in range(0, 250, 125):
                for wi in ((0, 3, 6, 9, nI - 1) if a.check or a.nofut else (nI - 1,)):   # contrôle : lecteur appris à TOUS les moments du film (le résumé garde le moment)
                    Z, S = enc([{k_: x[i:i + 125] for k_, x in b.items()}], win=wi); Xs.append(m.read(Z, S).cpu()); Ys.append(torch.from_numpy(w0["POS"][i:i + 125, wi:wi + n, 0].mean(1) * H).float())
    f_obj = mlp_fit(torch.cat(Xs), torch.cat(Ys), dev); torch.set_grad_enabled(False); log(f"   lecteur fin (instrument) prêt | {time.time() - t_:.0f}s")

    def goal_batch(env, hand, P=None):           # image-but figée : l'objet au but (ou en P), la main en `hand` ; sens muets
        b = env.batch(env.t - T + 1); g = (env.frame(env.g if P is None else P, hand, env.g_ang) * 255).round().astype(np.uint8)
        b["X"] = torch.from_numpy(np.repeat(g[None, None], T, 1)); b["A"] = torch.zeros_like(b["A"]); b["TOUCH"] = torch.zeros_like(b["TOUCH"]); b["CMD"] = torch.zeros_like(b["CMD"])
        b["PROP"] = torch.from_numpy(np.repeat(np.concatenate([hand, np.zeros(2, np.float32)])[None, None], T, 1).astype(np.float32)); return b

    def play(env, plan):                         # le plan joué POUR DE VRAI sur une copie
        e = copy.deepcopy(env); t0 = e.t; h = env.Hp.copy()
        for g in plan: e.step(g); h = env.place(h + np.clip(g, -VMAX, VMAX))
        return e, dict(d=e.dist() * H, touch=bool(np.abs(e.TOUCH[t0 + 1:e.t + 1]).sum() > 0), mv=float(np.linalg.norm(e.P - env.P)) * H, hand=h)

    def score(env, cand, r0, R0=None):           # -> coûts par plan (plus bas = mieux) et vérité
        K, Hh = cand.shape[:2]; res = [play(env, c) for c in cand]; tru = np.array([r[1]["d"] for r in res])
        Zg, _ = enc([goal_batch(env, r[1]["hand"]) for r in res], win=min(Hh, nI - 1) if a.nofut else None); rg = m.read(Zg, None)   # but vu (au moment où le plan finit) yeux seuls, main là où le plan l'amène
        Zt, St = enc([r[0].batch(r[0].t - T + 1) for r in res]); rt = m.read(Zt, St)                                       # VRAI résumé d'arrivée
        im = roll(r0.expand(K, -1), cand); gpx = torch.from_numpy(env.g * H).float(); dist = lambda r: (r - rg).abs().mean(-1).cpu().numpy(); pos = lambda r: (f_obj(r.cpu()) - gpx).norm(dim=-1).numpy()
        out = {"imaginé → but (résumé)": dist(im[:, -1]), "imaginé → but, moyenne sur les pas": (im - rg[:, None]).abs().mean((1, 2)).cpu().numpy(), "INSTRUMENT position sur l'imaginé": pos(im[:, -1]),
               "PLAFOND vrai résumé → but": dist(rt), "PLAFOND instrument sur le vrai": pos(rt)}
        p0 = f_obj(r0.cpu()); out["_disp"] = (f_obj(im[:, -1].cpu()) - p0).norm(dim=-1).numpy(); out["_dg"] = float((p0 - gpx).norm()); out["_mv"] = np.array([r[1]["mv"] for r in res])
        if R0 is not None:                       # départ moyenné sur plusieurs lectures floues (idée user : plusieurs flous -> précis)
            imR = torch.stack([roll(r_.expand(K, -1), cand)[:, -1] for r_ in R0]).mean(0); out["imaginé (moyenne de 8 départs flous) → but"] = dist(imR); out["INSTRUMENT sur l'imaginé moyenné"] = pos(imR)
        return out, tru, res

    def plans(rng, K, Hh, seg=4, sd=0.06):       # plans par morceaux de `seg` gestes (+ ne rien faire)
        s_ = np.clip(rng.normal(0, sd, (K, -(-Hh // seg), 2)), -VMAX, VMAX); c = np.repeat(s_, seg, 1)[:, :Hh].astype(np.float32); c[0] = 0; return c

    def macro():                                 # poussées courtes : direction × durée (2, 4, 6 gestes puis la main s'arrête) × force
        c = [np.zeros((6, 2), np.float32)]
        for amp in (VMAX, 0.5 * VMAX):
            for L_ in (2, 4, 6):
                for u in ring: x = np.zeros((6, 2), np.float32); x[:L_] = amp * u; c.append(x)
        return np.stack(c)
    ang = np.arange(16) * 2 * np.pi / 16; ring = np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)
    MODES = [("1 pas à pas (1 geste)", lambda rng: np.concatenate([np.zeros((1, 1, 2), np.float32), (VMAX * ring)[:, None], (0.5 * VMAX * ring)[:, None]]), False),
             ("2 pas à pas, poussée minimale (poussées de 2 à 6 gestes, gardées si l'objet bouge assez en imagination)", lambda rng: macro(), "filtre"),
             ("3 long terme, 8 gestes", lambda rng: plans(rng, a.K, 8), True), ("3 long terme, 12 gestes", lambda rng: plans(rng, a.K, 12), True),
             ("4 très long terme, 24 gestes (pour repère : 48 plans)", lambda rng: plans(rng, a.K, 24), True)]
    def rawsens(b): tok, _ = to_tok0(b, st, v, P_, dev); return torch.cat([tok[:, nv:nv + T], tok[:, nv + T:nv + 2 * T, :8], tok[:, nv + 2 * T:nv + 3 * T, :4]], -1)
    if a.check == 3: return check3(a, log, enc, m, f_obj, we, wkw, T, n, nI, dev, t_)
    if a.check == 2: return check2(a, log, enc, m, f_obj, we, wkw, T, n, nI, dev, t_, rawsens)
    if a.check: return check(a, log, enc, roll, m, f_obj, goal_batch, play, plans, wkw, T, t_, n)
    ACC = {nm: {} for nm, _, _ in MODES}; AVG = []
    for ep in range(a.n_ep):
        env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=T + 26, obj_scale=a.task_scale); rng = np.random.default_rng(40_000 + ep)
        for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        if a.nofut:                              # DÉPART SANS FUTUR (comme la tête --nofut) : ses n dernières images vécues en début de film, la suite figée, sens à venir muets
            b1 = env.batch(env.t - n + 1)
            for k_ in ("X", "PROP"): b1[k_][:, n:] = b1[k_][:, n - 1:n]
            b1["PROP"][:, n:, 2:] = 0; b1["TOUCH"][:, n:] = 0; b1["CMD"][:, n:] = 0; b1["A"] = b1["A"].clone(); b1["A"].view(1, T, -1)[:, n:] = 0
            Z0, S0 = enc([b1], first=True)
        else: Z0, S0 = enc([env.batch(0)])
        r0 = m.read(Z0, S0); m.train(); R0 = [m.read(Z0, S0) for _ in range(8)]; m.eval(); d0 = env.dist() * H
        for nm, gen, long_ in MODES:
            cand = gen(rng); out, tru, res = score(env, cand, r0, R0 if long_ is True else None); A = ACC[nm]; disp, dg, mv = out.pop("_disp"), out.pop("_dg"), out.pop("_mv"); keep = np.ones(len(cand), bool)
            if long_ == "filtre":
                thr = float(np.clip(0.5 * dg, 0.5, 2.0)); keep = disp >= thr; real = mv >= thr
                A.setdefault("gardés", []).append(keep.mean()); A.setdefault("vrais", []).append(real.mean())
                if keep.any(): A.setdefault("précision", []).append(real[keep].mean())
                if real.any(): A.setdefault("rappel", []).append(keep[real].mean())
                if keep.sum() < 2: A.setdefault("aucun", []).append(1); continue
            ix = np.where(keep)[0]
            A.setdefault("touch", []).append(np.mean([r[1]["touch"] for r in res])); A.setdefault("gain_moy", []).append(d0 - tru.mean()); A.setdefault("gain_max", []).append(d0 - tru.min()); A.setdefault("var", []).append(tru.std())
            for cn, c in out.items():
                k_ = int(ix[np.argmin(c[ix])]); A.setdefault(cn, {"rho": [], "gain": [], "touch": []}); A[cn]["gain"].append(d0 - tru[k_]); A[cn]["touch"].append(res[k_][1]["touch"])
                if len(ix) >= 4 and tru[ix].std() > 0.05: A[cn]["rho"].append(spearmanr(c[ix], tru[ix])[0])
        for _ in range(4):                       # MODE 4 du user : 10 plans de 24 gestes, puis la MOYENNE pondérée par la note imaginée
            cand = plans(rng, 10, 24); cand[0] = np.clip(rng.normal(0, 0.06, (6, 2)), -VMAX, VMAX).repeat(4, 0); out, tru, res = score(env, cand, r0, R0); [out.pop(k_) for k_ in ("_disp", "_dg", "_mv")]
            for cn in ("imaginé → but (résumé)", "imaginé (moyenne de 8 départs flous) → but", "INSTRUMENT position sur l'imaginé", "PLAFOND vrai résumé → but"):
                c = out[cn]; w = np.exp(-(c - c.min()) / (c.std() + 1e-9) * 2); w /= w.sum(); pw = (w[:, None, None] * cand).sum(0); top = cand[np.argsort(c)[:3]].mean(0)
                AVG.append((cn, d0 - tru.mean(), d0 - tru[int(np.argmin(c))], d0 - play(env, pw)[1]["d"], d0 - play(env, top)[1]["d"], d0 - play(env, cand.mean(0))[1]["d"], d0 - tru.min()))
        if (ep + 1) % 10 == 0: log(f"   scène {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    log("\n=== CLASSE-T-IL LES PLANS COMME LA RÉALITÉ ? (accord = corrélation de rang entre sa note et la vraie distance objet–but à la fin du plan, +1 = parfait, 0 = hasard ; gain = px gagnés vers le but par le plan qu'il CHOISIT)")
    for nm, _, _ in MODES:
        A = ACC[nm]; log(f"--- {nm} | plans qui touchent l'objet {np.mean(A['touch']):.0%} | les plans diffèrent en vrai de {np.mean(A['var']):.2f} px (écart-type) | gain d'un plan au hasard {np.mean(A['gain_moy']):+.2f} px | meilleur plan possible {np.mean(A['gain_max']):+.2f} px")
        if "gardés" in A: log(f"   FILTRE « l'objet bouge assez en imagination » : poussées gardées {np.mean(A['gardés']):.0%} (en vrai {np.mean(A['vrais']):.0%} bougent assez) | parmi les gardées, bougent vraiment assez {np.mean(A.get('précision', [0])):.0%} | parmi celles qui bougent vraiment, gardées {np.mean(A.get('rappel', [0])):.0%} | scènes sans poussée gardée {len(A.get('aucun', []))}/{a.n_ep}")
        for cn, r in A.items():
            if isinstance(r, dict): log(f"   {cn:>46s} | accord {np.mean(r['rho']) if r['rho'] else float('nan'):+.2f} (sur {len(r['rho'])} scènes) | plan choisi : gain {np.mean(r['gain']):+.2f} px, touche l'objet {np.mean(r['touch']):.0%}, rapproche l'objet (> 0.5 px) {np.mean(np.array(r['gain']) > 0.5):.0%}")
    log("\n=== MODE 4 DU USER : 10 plans de 24 gestes, puis une MOYENNE (gain en px vers le but, moyenne sur les scènes × 4 tirages)")
    for cn in dict.fromkeys(x[0] for x in AVG):
        X = np.array([x[1:] for x in AVG if x[0] == cn]); log(f"   {cn:>46s} | un plan au hasard {X[:, 0].mean():+.2f} | le mieux noté {X[:, 1].mean():+.2f} | MOYENNE pondérée par la note {X[:, 2].mean():+.2f} | moyenne des 3 mieux notés {X[:, 3].mean():+.2f} | moyenne simple des 10 {X[:, 4].mean():+.2f} | meilleur des 10 en vrai {X[:, 5].mean():+.2f}")
    log(f"total {time.time() - t_:.0f}s")


def check(a, log, enc, roll, m, f_obj, goal_batch, play, plans, wkw, T, t_, n):
    """CONTRÔLE DES CHIFFRES (user : « quelque chose cloche ») : chaque maillon mesuré à part, dans les scènes mêmes du test.
    A  l'instrument lit-il l'objet dans CES scènes (départ, arrivée vraie, image-but) ?   B  déplacement réel / lu sur le vrai / lu sur l'imaginé, par tranche
    C  la note « résumé → but » baisse-t-elle quand l'objet approche VRAIMENT du but (objet posé à 100, 75, 50, 25, 0 % du chemin) ? et son bruit quand l'objet ne bouge pas
    D  classement refait SEULEMENT parmi les plans qui déplacent l'objet (sans les ex æquo des plans qui ne touchent pas)"""
    nrm = lambda x: np.linalg.norm(x, axis=-1); cos = lambda u, w: float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9))
    E = {k: [] for k in ("départ", "arrivée vraie", "arrivée imaginée", "image-but", "plancher (dire le centre)", "plancher (dire la position de départ)", "main suivie")}
    HZ = {}; BK = {}; BK2 = {}; BK3 = {}; E0 = []; E1 = []; TPc, TPi, MONO = [], [], []; NOISE, SLOPE, LIVE = [], [], []; SUB = {}; FR = (1.0, 0.75, 0.5, 0.25, 0.0)
    log(f"   CONTRÔLE : tâche {a.task}, taille des objets × {a.task_scale} (le bébé a vécu avec × {wkw.get('obj_scale', 1.0)}), {a.n_ep} scènes, plans de 12 gestes")
    for ep in range(a.n_ep):
        env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=T + 26, obj_scale=a.task_scale); rng = np.random.default_rng(40_000 + ep)
        for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        Z0, S0 = enc([env.batch(0)]); r0 = m.read(Z0, S0); p0r = f_obj(r0.cpu())[0].numpy(); P0, g = env.P * H, env.g * H; d0 = env.dist() * H
        Zg, _ = enc([goal_batch(env, env.Hp)]); rg0 = m.read(Zg, None)
        E["départ"].append(nrm(p0r - P0)); E["image-but"].append(nrm(f_obj(rg0.cpu())[0].numpy() - g)); E["plancher (dire le centre)"].append(nrm(P0 - H / 2))
        cand = plans(rng, a.K, 12); K = len(cand); res = [play(env, c) for c in cand]; tru = np.array([r[1]["d"] for r in res])
        Zt, St = enc([r[0].batch(r[0].t - T + 1) for r in res]); rt = m.read(Zt, St); im = roll(r0.expand(K, -1), cand)[:, -1]
        Zg, _ = enc([goal_batch(env, r[1]["hand"]) for r in res]); rg = m.read(Zg, None)
        pt, pi = f_obj(rt.cpu()).numpy(), f_obj(im.cpu()).numpy(); PT = np.stack([r[0].P for r in res]) * H; mv = nrm(PT - P0)
        E["arrivée vraie"] += list(nrm(pt - PT)); E["arrivée imaginée"] += list(nrm(pi - PT)); E["plancher (dire la position de départ)"] += list(mv)
        E["main suivie"] += [float(nrm(r[1]["hand"] - r[0].Hp)) * H for r in res]
        for k in range(K):
            bk = "objet pas touché (0 px)" if mv[k] < 0.05 else "0–2 px" if mv[k] < 2 else "2–4 px" if mv[k] < 4 else "plus de 4 px"
            BK.setdefault(bk, []).append((mv[k], nrm(pt[k] - p0r), cos(pt[k] - p0r, PT[k] - P0), nrm(pi[k] - p0r), cos(pi[k] - p0r, PT[k] - P0)))
        cT, cI = (rt - rg).abs().mean(-1).cpu().numpy(), (im - rg).abs().mean(-1).cpu().numpy(); gI, gT = nrm(pi - g), nrm(pt - g)
        if (mv < 0.05).sum() >= 4: NOISE.append(cT[mv < 0.05].std())
        ix = np.where(mv >= 0.5)[0]
        if len(ix) >= 5 and tru[ix].std() > 0.3:
            for cn, c in (("note résumé, imaginé", cI), ("note résumé, VRAI résumé d'arrivée", cT), ("instrument, imaginé", gI), ("instrument, VRAI résumé d'arrivée", gT)):
                A = SUB.setdefault(cn, {"rho": [], "gain": [], "best": [], "moy": []}); A["rho"].append(spearmanr(c[ix], tru[ix])[0]); A["gain"].append(d0 - tru[ix][np.argmin(c[ix])]); A["best"].append(d0 - tru[ix].min()); A["moy"].append(d0 - tru[ix].mean())
        b1 = env.batch(env.t - n + 1)                                   # F. LE PRÉSENT EN DÉBUT DE FILM : ses n dernières images vécues, puis la suite du film figée (rien du futur)
        for k_ in ("X", "PROP"): b1[k_][:, n:] = b1[k_][:, n - 1:n]
        b1["PROP"][:, n:, 2:] = 0; b1["TOUCH"][:, n:] = 0; b1["CMD"][:, n:] = 0; b1["A"] = b1["A"].clone(); b1["A"].view(1, T, -1)[:, n:] = 0
        Z1, S1 = enc([b1], first=True); r1 = m.read(Z1, S1); p1r = f_obj(r1.cpu())[0].numpy(); E0.append(nrm(p1r - P0)); i1 = roll(r1.expand(K, -1), cand); pi1 = f_obj(i1[:, -1].cpu()).numpy()
        for k in range(K):
            bk = "objet pas touché (0 px)" if mv[k] < 0.05 else "0–2 px" if mv[k] < 2 else "2–4 px" if mv[k] < 4 else "plus de 4 px"
            BK2.setdefault(bk, []).append((mv[k], nrm(pi1[k] - p1r), cos(pi1[k] - p1r, PT[k] - P0), nrm(pi1[k] - PT[k])))
        Z3, S3 = enc([r[0].batch(env.t - n + 1) for r in res], first=True); r3 = m.read(Z3, S3); p3r = f_obj(r3.cpu()).numpy(); E1 += list(nrm(p3r - P0))   # G. même départ mais l'œil a VU LA SUITE du film (le plan joué pour de vrai), comme à l'entraînement
        pi3 = f_obj(torch.stack([roll(r3[k:k + 1], cand[k:k + 1])[0, -1] for k in range(K)]).cpu()).numpy()
        for k in range(K):
            bk = "objet pas touché (0 px)" if mv[k] < 0.05 else "0–2 px" if mv[k] < 2 else "2–4 px" if mv[k] < 4 else "plus de 4 px"
            BK3.setdefault(bk, []).append((mv[k], nrm(pi3[k] - p3r[k]), cos(pi3[k] - p3r[k], PT[k] - P0), nrm(pi3[k] - PT[k]), nrm(p3r[k] - P0)))
        for h_ in (1, 2, 4, 8, 12): HZ.setdefault((0.06, "PRÉSENT EN DÉBUT DE FILM, tous"), {}).setdefault(h_, []).extend(nrm(f_obj(i1[:, h_ - 1].cpu()).numpy()[mv < 0.05] - P0))
        for sd in (0.015, 0.03, 0.06):                                  # E. objet PAS TOUCHÉ : où l'imagination le met-elle, pas après pas, selon la force des gestes ?
            c2 = plans(rng, 24, 12, sd=sd); r2 = [play(env, c) for c in c2]; ok = np.array([float(np.linalg.norm(r[0].P - env.P)) * H < 0.05 for r in r2])
            blk = np.array([float(np.linalg.norm(r[0].Hp - (env.Hp + np.clip(c, -VMAX, VMAX).sum(0)))) > 0.03 for r, c in zip(r2, c2)]); i2 = roll(r0.expand(len(c2), -1), c2)
            for nm_, sel in (("main libre", ok & ~blk), ("main bloquée (mur, bout du bras)", ok & blk)):
                if sel.any():
                    for h_ in (1, 2, 4, 8, 12): HZ.setdefault((sd, nm_), {}).setdefault(h_, []).extend(nrm(f_obj(i2[:, h_ - 1].cpu()).numpy()[sel] - P0))
        Zf, _ = enc([goal_batch(env, env.Hp, P=env.g + f * (env.P - env.g)) for f in FR]); rf = m.read(Zf, None)       # objet POSÉ sur le chemin départ -> but, même main, même angle
        c = (rf - rg0).abs().mean(-1).cpu().numpy(); TPc.append(c); TPi.append(nrm(f_obj(rf.cpu()).numpy() - g)); MONO.append(bool(np.all(np.diff(c) < 0)))
        SLOPE.append((c[0] - c[1]) / (0.25 * d0 + 1e-9)); LIVE.append(float((r0 - rg0).abs().mean()))
        if (ep + 1) % 10 == 0: log(f"   scène {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    log("\n=== A. L'INSTRUMENT (lecteur fin de la position de l'objet) DANS LES SCÈNES DU TEST : erreur moyenne en px")
    for k, x in E.items(): log(f"   {k:>40s} : {np.mean(x):.2f} px (médiane {np.median(x):.2f})")
    log("\n=== B. DÉPLACEMENT DE L'OBJET après 12 gestes : réel | lu sur le VRAI résumé d'arrivée (amplitude, direction) | lu sur l'IMAGINÉ (amplitude, direction)")
    for bk in ("objet pas touché (0 px)", "0–2 px", "2–4 px", "plus de 4 px"):
        if bk in BK: X = np.array(BK[bk]); log(f"   {bk:>24s} ({len(X):4d} plans) : réel {X[:, 0].mean():.2f} px | vrai résumé {X[:, 1].mean():.2f} px, direction {X[:, 2].mean():+.2f} | imaginé {X[:, 3].mean():.2f} px, direction {X[:, 4].mean():+.2f}")
    TPc, TPi = np.array(TPc), np.array(TPi)
    log("\n=== C. LA NOTE « résumé → but » quand l'objet est POSÉ de plus en plus près du but (même main) : chemin restant 100 % / 75 % / 50 % / 25 % / 0 %")
    log(f"   note (écart de résumé) : {' / '.join(f'{x:.4f}' for x in TPc.mean(0))} | baisse à chaque cran dans {np.mean(MONO):.0%} des scènes")
    log(f"   instrument (px lus jusqu'au but) : {' / '.join(f'{x:.2f}' for x in TPi.mean(0))}")
    log(f"   pente de la note : {np.mean(SLOPE):.5f} par px | BRUIT de la note entre plans où l'objet n'a PAS bougé (écart-type) : {np.mean(NOISE):.5f} -> il faut déplacer l'objet de {np.mean(NOISE) / max(np.mean(SLOPE), 1e-9):.1f} px pour sortir du bruit")
    log(f"   note du résumé VÉCU de départ (avec ses sens) : {np.mean(LIVE):.4f} | note de la même scène en image figée, yeux seuls : {TPc[:, 0].mean():.4f}")
    log("\n=== D. CLASSEMENT REFAIT SEULEMENT PARMI LES PLANS QUI DÉPLACENT L'OBJET (≥ 0.5 px), 12 gestes")
    for cn, A in SUB.items(): log(f"   {cn:>36s} | accord {np.mean(A['rho']):+.2f} (sur {len(A['rho'])} scènes) | plan choisi : gain {np.mean(A['gain']):+.2f} px (au hasard {np.mean(A['moy']):+.2f}, meilleur possible {np.mean(A['best']):+.2f})")
    log("\n=== E. OBJET PAS TOUCHÉ : erreur (px) de sa position lue dans l'IMAGINÉ après 1 / 2 / 4 / 8 / 12 gestes (au départ, sur le vrai : %.2f px)" % np.mean(E["départ"]))
    for (sd, nm_), d_ in sorted(HZ.items()): log(f"   gestes de force {sd * H:.1f} px par pas en moyenne, {nm_:>32s} ({len(d_[1]):4d} plans) : {' / '.join(f'{np.mean(d_[h_]):.2f}' for h_ in (1, 2, 4, 8, 12))}")
    log("\n=== F. MÊME CHOSE EN PARTANT DU PRÉSENT PLACÉ EN DÉBUT DE FILM (comme à l'entraînement de la tête ; la suite du film est figée, rien du futur) : lecture du départ %.2f px" % np.mean(E0))
    for bk in ("objet pas touché (0 px)", "0–2 px", "2–4 px", "plus de 4 px"):
        if bk in BK2: X = np.array(BK2[bk]); log(f"   {bk:>24s} ({len(X):4d} plans) : réel {X[:, 0].mean():.2f} px | imaginé {X[:, 1].mean():.2f} px, direction {X[:, 2].mean():+.2f} | erreur de position à l'arrivée {X[:, 3].mean():.2f} px")
    log("\n=== G. MÊME DÉPART EN DÉBUT DE FILM, mais l'œil a VU LA SUITE du film (le plan joué pour de vrai) avant que la tête résume le départ — comme à l'entraînement : lecture du départ %.2f px" % np.mean(E1))
    for bk in ("objet pas touché (0 px)", "0–2 px", "2–4 px", "plus de 4 px"):
        if bk in BK3: X = np.array(BK3[bk]); log(f"   {bk:>24s} ({len(X):4d} plans) : réel {X[:, 0].mean():.2f} px | imaginé {X[:, 1].mean():.2f} px, direction {X[:, 2].mean():+.2f} | erreur de position à l'arrivée {X[:, 3].mean():.2f} px | erreur de lecture du DÉPART {X[:, 4].mean():.2f} px")
    log(f"total {time.time() - t_:.0f}s")


def check2(a, log, enc, m, f_obj, we, wkw, T, n, nI, dev, t_, rawsens):
    """SECONDE MESURE INDÉPENDANTE (user sceptique) : dans le JEU LIBRE du bébé (pas les scènes de la tâche), avec le déroulé m.roll de l'entraînement.
    Départ = fenêtre 0, 12 gestes -> fenêtre 12. Trois cas : suite VUE + ses gestes (= entraînement) | suite VUE + gestes d'UN AUTRE film | suite FIGÉE + ses gestes.
    Mesure sans biais de bruit : PROJECTION du déplacement imaginé sur le vrai déplacement (part retrouvée, 100 % = parfait, 0 % = rien). Main ET objet."""
    k = nI - 1; kw = {**we, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    def data(seed):
        w0 = gen_world0(250, "0e", T, H, seed=seed, nobj=(1, 1), **kw); b = to_torch(to_np([w0])); bf = {k_: x.clone() for k_, x in b.items()}
        for k_ in ("X", "PROP"): bf[k_][:, n:] = bf[k_][:, n - 1:n]
        bf["PROP"][:, n:, 2:] = 0; bf["TOUCH"][:, n:] = 0; bf["CMD"][:, n:] = 0; bf["A"].view(250, T, -1)[:, n:] = 0
        lab = lambda key, wi: torch.from_numpy((w0[key][:, wi:wi + n, 0] if key == "POS" else w0[key][:, wi:wi + n]).mean(1) * H).float()
        ct = lambda wi: torch.from_numpy(np.abs(w0["TOUCH"][:, wi:wi + n]).sum((1, 2)) > 0)
        return b, bf, b["CMD"].float().to(dev) / 0.05, lab, ct
    def sens(b, wi): return torch.cat([enc([{k_: x[i:i + 125] for k_, x in b.items()}], win=wi)[1] for i in (0, 125)])
    SN = []
    def summ(b, wi): return torch.cat([m.read(*enc([{k_: x[i:i + 125] for k_, x in b.items()}], win=wi)) for i in (0, 125)])
    Xh, Yh = [], []
    for c0 in range(4):
        b, bf, cmd, lab, ct = data(666_000 + c0)
        for wi in (0, 6, k): Xh.append(summ(b, wi).cpu()); Yh.append(lab("HAND", wi))
        Xh.append(summ(bf, 0).cpu()); Yh.append(lab("HAND", 0))
    torch.set_grad_enabled(True); f_hand = mlp_fit(torch.cat(Xh), torch.cat(Yh), dev); torch.set_grad_enabled(False); R = []
    for c0 in range(a.n_chunk):
        b, bf, cmd, lab, ct = data(999_000 + c0); r0, rT, rF = summ(b, 0), summ(b, k), summ(bf, 0); perm = torch.roll(torch.arange(250), 7).to(dev)
        im = {"vue": m.roll(r0, cmd, 0, k, n)[0][-1], "autre": m.roll(r0, cmd[perm], 0, k, n)[0][-1], "figée": m.roll(rF, cmd, 0, k, n)[0][-1], "figée_autre": m.roll(rF, cmd[perm], 0, k, n)[0][-1]}
        im["sent"] = m.roll(rF, cmd, 0, k, n, S=rawsens(b))[1][-1] if m.raw else im["figée"]                      # suite figée + ses gestes + RÉTROACTION : ses sens bruts de chaque pas
        for nm_, f, key in (("objet", f_obj, "POS"), ("main", f_hand, "HAND")):
            p0, pT = lab(key, 0), lab(key, k); q0, qF, qT = f(r0.cpu()), f(rF.cpu()), f(rT.cpu())
            R.append((nm_, (pT - p0).numpy(), (pT - p0)[perm.cpu()].numpy(), (qT - q0).numpy(), (f(im["vue"].cpu()) - q0).numpy(), (f(im["autre"].cpu()) - q0).numpy(), (f(im["figée"].cpu()) - qF).numpy(),
                      (q0 - p0).norm(dim=-1).numpy(), (qF - p0).norm(dim=-1).numpy(), (qT - pT).norm(dim=-1).numpy(), (f(im["figée_autre"].cpu()) - qF).numpy(), (f(im["sent"].cpu()) - qF).numpy()))
        Sk, S0 = sens(b, k).cpu(), sens(bf, 0).cpu(); d_ = Sk.size(-1); SN.append((Sk, S0, m.sh(im["figée"]).view(-1, 3, d_).cpu(), m.sh(im["figée_autre"]).view(-1, 3, d_).cpu(), m.sh(im["vue"]).view(-1, 3, d_).cpu(), ct(0), ct(k)))
        log(f"   lot {c0 + 1}/{a.n_chunk} | {time.time() - t_:.0f}s")
    log(f"\n=== H. SECONDE MESURE, JEU LIBRE DU BÉBÉ ({250 * a.n_chunk} films), départ fenêtre 0 -> 12 gestes ; « part » = projection du déplacement lu sur le VRAI déplacement (100 % = parfait)")
    for nm_ in ("main", "objet"):
        X = [np.concatenate([r[j] for r in R if r[0] == nm_]) for j in range(1, 12)]; d, do = X[0], X[1]; mv = np.linalg.norm(d, axis=-1); ok = np.isfinite(mv)
        log(f"--- {nm_} : erreur de lecture du départ {np.nanmean(X[6]):.2f} px (suite figée {np.nanmean(X[7]):.2f} px), de l'arrivée vraie {np.nanmean(X[8]):.2f} px")
        if nm_ == "objet":                       # CONTRE-VÉRIFICATION : l'objet imaginé suit-il simplement la MAIN ? objet resté immobile en vrai, main déplacée de plus de 4 px
            dH = np.concatenate([r[1] for r in R if r[0] == "main"]); mh = np.linalg.norm(dH, axis=-1); sh_ = ok & (mv < 0.5) & (mh > 4); uh = dH[sh_] / mh[sh_, None]; ph = lambda Y: float((Y[sh_] * uh).sum(-1).mean())
            log(f"   CONTRE-VÉRIFICATION objet IMMOBILE en vrai, main déplacée de {mh[sh_].mean():.1f} px (n={sh_.sum()}) : déplacement de l'objet lu DANS LE SENS DE LA MAIN (0 px = bien) : vrai résumé {ph(X[2]):+.2f} px | suite vue + ses gestes {ph(X[3]):+.2f} | suite figée + ses gestes {ph(X[5]):+.2f} | suite figée + gestes d'un autre {ph(X[9]):+.2f} | suite figée + ses gestes EN SENTANT {ph(X[10]):+.2f}")
            sm = ok & (mv >= 2); um = d[sm] / mv[sm, None]; uhm = dH[sm] / (mh[sm, None] + 1e-9); al = (um * uhm).sum(-1)
            log(f"   objets déplacés de ≥ 2 px (n={sm.sum()}) : leur vrai déplacement est aligné sur celui de la main à {al.mean():+.2f} (cosinus moyen) -> un objet imaginé qui « suit la main » gagnerait déjà {float(((dH[sm] * um).sum(-1)).mean() / mv[sm].mean()):+.0%} sans rien savoir du contact")
        for lo, hi in ((0, 0.5), (0.5, 2), (2, 4), (4, 8), (8, 99)):
            sel = ok & (mv >= lo) & (mv < hi)
            if sel.sum() < 20: continue
            if lo == 0: log(f"   immobile (< 0.5 px), n={sel.sum():5d} | faux déplacement lu : vrai résumé {np.linalg.norm(X[2][sel], axis=-1).mean():.2f} px | suite VUE {np.linalg.norm(X[3][sel], axis=-1).mean():.2f} | gestes d'un autre {np.linalg.norm(X[4][sel], axis=-1).mean():.2f} | suite FIGÉE {np.linalg.norm(X[5][sel], axis=-1).mean():.2f} | en sentant {np.linalg.norm(X[10][sel], axis=-1).mean():.2f}"); continue
            u = d[sel] / mv[sel, None]; part = lambda Y: float((Y[sel] * u).sum(-1).mean() / mv[sel].mean()); mo = np.linalg.norm(do[sel], axis=-1); uo = do[sel] / (mo[:, None] + 1e-9)
            po = lambda Y: float((Y[sel] * uo).sum(-1).mean() / (mo.mean() + 1e-9))
            extra = f" [main qui suit les gestes DONNÉS (ceux de l'autre film) : suite vue {po(X[4]):+.0%}, suite figée {po(X[9]):+.0%}]" if nm_ == "main" else ""
            log(f"   déplacé de {lo}–{hi} px, n={sel.sum():5d}, réel {mv[sel].mean():.2f} px | vrai résumé {part(X[2]):+.0%} | suite VUE + ses gestes {part(X[3]):+.0%} | suite VUE + gestes d'un autre {part(X[4]):+.0%} | suite FIGÉE + ses gestes {part(X[5]):+.0%} | suite FIGÉE + gestes d'un autre {part(X[9]):+.0%}{' | suite FIGÉE + ses gestes EN SENTANT (toucher, ouïe, bras du pas) ' + format(part(X[10]), '+.0%') if m.raw else ''}{extra}")
    from av_judge import auc; from av_resume import ridge
    Sk, S0, Pf, Pa, Pv, c0_, ck_ = (torch.cat([x[j] for x in SN]) for j in range(7)); N = len(Sk); tr = torch.arange(N) % 2 == 1; ft = ridge(Sk[tr][:, 1], ck_[tr].float()[:, None]); sel = ~tr & ~c0_; y = ck_[sel].numpy()
    log(f"\n=== I. CE QU'IL VA RESSENTIR (ses sens ANNONCÉS après 12 gestes : ouïe, toucher, bras ; écart aux vrais sens de ce moment-là, plus bas = mieux)")
    log(f"   suite FIGÉE + ses gestes {float((Pf - Sk).abs().mean()):.3f} | suite FIGÉE + gestes d'un autre {float((Pa - Sk).abs().mean()):.3f} | suite VUE + ses gestes {float((Pv - Sk).abs().mean()):.3f} | recopier ses sens du départ {float((S0 - Sk).abs().mean()):.3f} | dire la moyenne {float((Sk - Sk.mean(0)).abs().mean()):.3f}")
    for j_, nm_ in enumerate(("ouïe", "toucher", "bras")): log(f"      {nm_:>8s} : figée + ses gestes {float((Pf[:, j_] - Sk[:, j_]).abs().mean()):.3f} | figée + gestes d'un autre {float((Pa[:, j_] - Sk[:, j_]).abs().mean()):.3f} | suite vue {float((Pv[:, j_] - Sk[:, j_]).abs().mean()):.3f} | recopier {float((S0[:, j_] - Sk[:, j_]).abs().mean()):.3f}")
    log(f"   CONTACT À VENIR (pas de contact au départ, {y.mean():.0%} en auront un) lu sur son toucher annoncé : vrai toucher {auc(ft(Sk[sel][:, 1])[:, 0].numpy(), y):.2f} | figée + ses gestes {auc(ft(Pf[sel][:, 1])[:, 0].numpy(), y):.2f} | figée + gestes d'un autre {auc(ft(Pa[sel][:, 1])[:, 0].numpy(), y):.2f} | suite vue + ses gestes {auc(ft(Pv[sel][:, 1])[:, 0].numpy(), y):.2f} (0.50 = hasard)")
    log(f"total {time.time() - t_:.0f}s")


def check3(a, log, enc, m, f_obj, we, wkw, T, n, nI, dev, t_):
    """POURQUOI L'OBJET POUSSÉ GARDE ~50 % AVEC LES GESTES D'UN AUTRE (13 déc. 2026). Trois explications : (1) il « suit la main » même sans contact, (2) il comprend le contact
    (les gestes de l'autre amènent parfois la main sur l'objet : le suivre est alors JUSTE, remarque user), (3) l'objet bougeait déjà au départ (élan, lisible sans les gestes).
    Repère sans simulation : trajet de la main = position au présent + somme des gestes donnés ; distance minimale de ce trajet à l'objet (vérifié sur SES gestes : taux de vrai contact par tranche).
    Deux lectures indépendantes de l'imaginé : déplacement de l'objet (lecteur fin) et contact annoncé (son toucher annoncé). Suite figée partout (rien du futur)."""
    from av_resume import ridge
    k = nI - 1; kw = {**we, "obj_scale": float(wkw.get("obj_scale", 1.0))}; nrm = lambda x: np.linalg.norm(x, axis=-1); Q = {}
    def summ(b, wi): return torch.cat([m.read(*enc([{k_: x[i:i + 125] for k_, x in b.items()}], win=wi)) for i in (0, 125)])
    for c0 in range(a.n_chunk):
        w0 = gen_world0(250, "0e", T, H, seed=999_000 + c0, nobj=(1, 1), **kw); b = to_torch(to_np([w0])); bf = {k_: x.clone() for k_, x in b.items()}
        for k_ in ("X", "PROP"): bf[k_][:, n:] = bf[k_][:, n - 1:n]
        bf["PROP"][:, n:, 2:] = 0; bf["TOUCH"][:, n:] = 0; bf["CMD"][:, n:] = 0; bf["A"].view(250, T, -1)[:, n:] = 0
        cmd = b["CMD"].float().to(dev) / 0.05; pt = torch.roll(torch.arange(250), 7); pn = pt.numpy(); rF = summ(bf, 0); qF = f_obj(rF.cpu())
        imO, imA = m.roll(rF, cmd, 0, k, n)[0][-1], m.roll(rF, cmd[pt.to(dev)], 0, k, n)[0][-1]
        Sk = torch.cat([enc([{k_: x[i:i + 125] for k_, x in b.items()}], win=k)[1] for i in (0, 125)]).cpu(); d_ = Sk.size(-1)
        C = w0["CMD"][:, n:] * H; hs = w0["HAND"][:, n - 1] * H; ob = w0["POS"][:, n - 1, 0] * H; TO = np.abs(w0["TOUCH"]).sum(-1) > 0
        def path(c): pth = np.concatenate([hs[:, None], hs[:, None] + np.cumsum(c, 1)], 1); return nrm(pth - ob[:, None]).min(1), pth[:, -1] - hs
        dmO, gO = path(C); dmA, gA = path(C[pn]); P = w0["POS"][:, :, 0] * H
        V = dict(dmO=dmO, dmA=dmA, gO=gO, gA=gA, herr=nrm(hs + gO - w0["HAND"][:, T - 1] * H), dT=P[:, k:].mean(1) - P[:, :n].mean(1), mv0=nrm(P[:, n - 1] - P[:, 0]), c0=TO[:, :n].any(1), cf=TO[:, n:].any(1), ck=TO[:, k:].any(1),
                 dO=(f_obj(imO.cpu()) - qF).numpy(), dA=(f_obj(imA.cpu()) - qF).numpy(), Sk=Sk[:, 1].numpy(), PO=m.sh(imO).view(-1, 3, d_)[:, 1].cpu().numpy(), PA=m.sh(imA).view(-1, 3, d_)[:, 1].cpu().numpy())
        for k_, x in V.items(): Q.setdefault(k_, []).append(x)
        log(f"   lot {c0 + 1}/{a.n_chunk} | {time.time() - t_:.0f}s")
    Q = {k_: np.concatenate(x) for k_, x in Q.items()}; N = len(Q["dmO"]); ok = np.isfinite(Q["dT"]).all(-1) & np.isfinite(Q["dmO"]) & np.isfinite(Q["dmA"]); mvT = nrm(Q["dT"])
    tr = np.arange(N) % 2 == 1; ft = ridge(torch.from_numpy(Q["Sk"][tr]), torch.from_numpy(Q["ck"][tr]).float()[:, None]); sc = lambda X: ft(torch.from_numpy(X))[:, 0].numpy(); sO, sA, sV = sc(Q["PO"]), sc(Q["PA"]), sc(Q["Sk"])
    def along(Y, G, sel):                        # déplacement lu, projeté sur la direction du trajet de la main (px) ; trajets de plus de 2 px
        s_ = sel & (nrm(G) > 2); return float((Y[s_] * G[s_] / nrm(G[s_])[:, None]).sum(-1).mean()) if s_.sum() >= 15 else float("nan")
    def part(Y, sel): u = Q["dT"][sel] / (mvT[sel, None] + 1e-9); return float((Y[sel] * u).sum(-1).mean() / (mvT[sel].mean() + 1e-9)) if sel.sum() >= 15 else float("nan")
    BIN = ((0, 4), (4, 7), (7, 11), (11, 99)); rest = ok & ~Q["c0"] & (Q["mv0"] < 0.5); mov = ok & (Q["mv0"] >= 1)
    log(f"\n=== J. LE REPÈRE (trajet de la main = présent + somme des gestes) SUR SES GESTES, {N} films : écart à la vraie position finale de la main {Q['herr'].mean():.2f} px (médiane {np.median(Q['herr']):.2f})")
    log(f"   départs « au repos » (pas de contact, objet immobile avant le présent) : {rest.sum()} | départs « objet déjà en mouvement » (≥ 1 px avant le présent) : {mov.sum()} | lecture du contact sur le VRAI toucher (note moyenne : contact {sV[~tr & Q['ck']].mean():.2f}, pas de contact {sV[~tr & ~Q['ck']].mean():.2f})")
    log("\n=== K. DÉPARTS AU REPOS, par distance minimale du trajet de la main à l'objet. SES gestes : vérité connue. Gestes D'UN AUTRE : pas de vérité, on compare à la même tranche de SES gestes.")
    for lo, hi in BIN:
        so, sa = rest & (Q["dmO"] >= lo) & (Q["dmO"] < hi), rest & (Q["dmA"] >= lo) & (Q["dmA"] < hi)
        log(f"   trajet à {lo}–{hi} px de l'objet | SES gestes n={so.sum():4d} : vrai contact {Q['cf'][so].mean():.0%}, objet vraiment déplacé (≥ 1 px) {(mvT[so] >= 1).mean():.0%}, vrai déplacement le long du trajet {along(Q['dT'], Q['gO'], so):+.2f} px, IMAGINÉ {along(Q['dO'], Q['gO'], so):+.2f} px, contact annoncé {sO[so & ~tr].mean():.2f}"
            f" | GESTES D'UN AUTRE n={sa.sum():4d} : IMAGINÉ le long du trajet donné {along(Q['dA'], Q['gA'], sa):+.2f} px, contact annoncé {sA[sa & ~tr].mean():.2f}")
    log("\n=== L. OBJET DÉJÀ EN MOUVEMENT AU DÉPART (élan) : part du VRAI déplacement retrouvée (100 % = parfait)")
    for nm_, sel in (("tous", mov & (mvT >= 2)), ("gestes de l'autre LOIN de l'objet (> 11 px)", mov & (mvT >= 2) & (Q["dmA"] >= 11)), ("gestes de l'autre PRÈS de l'objet (< 7 px)", mov & (mvT >= 2) & (Q["dmA"] < 7))):
        log(f"   {nm_:>46s}, n={sel.sum():4d}, vrai {mvT[sel].mean() if sel.any() else float('nan'):.2f} px | ses gestes {part(Q['dO'], sel):+.0%} | gestes d'un autre {part(Q['dA'], sel):+.0%}")
    log("\n=== M. LES ~50 % DU CONTRÔLE 2 DÉCOMPOSÉS : objets vraiment déplacés de 4–8 px, part retrouvée avec les gestes d'un autre")
    s48 = ok & (mvT >= 4) & (mvT < 8); cs = (Q["gA"] * Q["dT"]).sum(-1) / (nrm(Q["gA"]) * mvT + 1e-9)
    for nm_, sel in (("tous (doit redonner le chiffre du contrôle 2)", s48), ("objet au repos au départ", s48 & rest), ("contact ou mouvement au départ", s48 & ~rest), ("main de l'autre dans le MÊME sens que le vrai déplacement (cos > 0.5)", s48 & (cs > 0.5)),
                     ("main de l'autre en TRAVERS (|cos| < 0.5)", s48 & (np.abs(cs) <= 0.5)), ("main de l'autre à l'OPPOSÉ (cos < -0.5)", s48 & (cs < -0.5)), ("au repos + main de l'autre LOIN (> 11 px)", s48 & rest & (Q["dmA"] >= 11))):
        log(f"   {nm_:>70s}, n={sel.sum():4d} | ses gestes {part(Q['dO'], sel):+.0%} | gestes d'un autre {part(Q['dA'], sel):+.0%}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
