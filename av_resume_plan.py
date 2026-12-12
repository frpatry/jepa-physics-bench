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
    p.add_argument("--task_scale", type=float, default=1.0); p.add_argument("--K", type=int, default=48); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4)).to(dev); m.load_state_dict(rk["m"]); m.eval(); ckZ, ckS = rk["ckZ"].to(dev)[nI - 1], rk["ckS"].to(dev)[nI - 1]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
    log(f"PLANIFIER DANS LE RÉSUMÉ, test avant de jouer : tâche {a.task}, {a.n_ep} scènes, tête au pas {rk['it']}, {a.K} plans par scène")

    @torch.no_grad()
    def enc(bs):                                 # lots (1, T, ...) -> cases et sens de la DERNIÈRE fenêtre (les n dernières images), dé-datés
        Zs_, Ss_ = [], []
        for i in range(0, len(bs), 64):
            b = {k: torch.cat([x[k] for x in bs[i:i + 64]]) for k in bs[0]}; tok, _ = to_tok0(b, st, v, P_, dev); B = len(tok)
            za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
            Zs_.append(za[:, :nv].view(B, T, npf, d)[:, T - n:].mean(1) - ckZ); Ss_.append(za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)[:, T - n:].mean(1) - ckS)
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
                Z, S = enc([{k_: x[i:i + 125] for k_, x in b.items()}]); Xs.append(m.read(Z, S).cpu()); Ys.append(torch.from_numpy(w0["POS"][i:i + 125, T - n:, 0].mean(1) * H).float())
    f_obj = mlp_fit(torch.cat(Xs), torch.cat(Ys), dev); torch.set_grad_enabled(False); log(f"   lecteur fin (instrument) prêt | {time.time() - t_:.0f}s")

    def goal_batch(env, hand):                   # image-but figée : l'objet au but, la main en `hand` ; sens muets
        b = env.batch(env.t - T + 1); g = (env.frame(env.g, hand, env.g_ang) * 255).round().astype(np.uint8)
        b["X"] = torch.from_numpy(np.repeat(g[None, None], T, 1)); b["A"] = torch.zeros_like(b["A"]); b["TOUCH"] = torch.zeros_like(b["TOUCH"]); b["CMD"] = torch.zeros_like(b["CMD"])
        b["PROP"] = torch.from_numpy(np.repeat(np.concatenate([hand, np.zeros(2, np.float32)])[None, None], T, 1).astype(np.float32)); return b

    def play(env, plan):                         # le plan joué POUR DE VRAI sur une copie
        e = copy.deepcopy(env); t0 = e.t; h = env.Hp.copy()
        for g in plan: e.step(g); h = env.place(h + np.clip(g, -VMAX, VMAX))
        return e, dict(d=e.dist() * H, touch=bool(np.abs(e.TOUCH[t0 + 1:e.t + 1]).sum() > 0), mv=float(np.linalg.norm(e.P - env.P)) * H, hand=h)

    def score(env, cand, r0, R0=None):           # -> coûts par plan (plus bas = mieux) et vérité
        K, Hh = cand.shape[:2]; res = [play(env, c) for c in cand]; tru = np.array([r[1]["d"] for r in res])
        Zg, _ = enc([goal_batch(env, r[1]["hand"]) for r in res]); rg = m.read(Zg, None)                                   # but vu yeux seuls, main là où le plan l'amène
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
    ACC = {nm: {} for nm, _, _ in MODES}; AVG = []
    for ep in range(a.n_ep):
        env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=T + 26, obj_scale=a.task_scale); rng = np.random.default_rng(40_000 + ep)
        for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        Z0, S0 = enc([env.batch(0)]); r0 = m.read(Z0, S0); m.train(); R0 = [m.read(Z0, S0) for _ in range(8)]; m.eval(); d0 = env.dist() * H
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


if __name__ == "__main__":
    main()
