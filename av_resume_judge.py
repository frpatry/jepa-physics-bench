"""
UN PETIT JUGE POUR LA NOTE (13 déc. 2026, accord user) — la note « écart entre deux résumés » ne classe pas les plans, même sur le vrai résumé d'arrivée.
Juge = petit lecteur appris sur le JEU LIBRE seulement (jamais sur la tâche), SANS étiquette du monde : deux moments d'un même film,
  A = un résumé vécu ou IMAGINÉ (départ sans futur + ses gestes), B = l'image d'un autre moment du film, FIGÉE et lue yeux seuls (le format d'une image-but),
  cible = COMBIEN DE POUSSÉE les sépare : le nombre d'images où IL A SENTI un contact entre les deux moments (son propre toucher).
  Une main qui se promène sans toucher ne compte pas : le juge doit regarder ce qui a changé chez l'objet, pas chez la main.
Note d'un plan = juge(résumé imaginé à la fin du plan, résumé de l'image-but avec sa main là où le plan l'amène) — plus bas = mieux.
MESURES (instruments, positions du monde : mesure seulement) :
  1 sur des films de jeu libre jamais vus : le juge suit-il la poussée ? le vrai déplacement de l'objet ? et PAS le déplacement de la main quand rien n'est touché ?
  2 dans les scènes de la tâche (plans joués pour de vrai) : accord de rang avec la vraie distance objet–but, sur le VRAI résumé d'arrivée (plafond) et sur l'IMAGINÉ,
    à côté de l'ancienne note et de deux lectures de position (repères : position lue − vrai but ; position lue − position lue dans l'image-but).
  python av_resume_judge.py --ckpt .../bebe5loc_0e_70k.pt --res .../resume5_nofut_sent.pt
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
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--res", required=True); p.add_argument("--task", default="objet"); p.add_argument("--n_ep", type=int, default=40); p.add_argument("--K", type=int, default=48)
    p.add_argument("--lots", type=int, default=14); p.add_argument("--steps", type=int, default=4000); p.add_argument("--out", default=""); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1; k = nI - 1; CZ, CS = rk["ckZ"].to(dev), rk["ckS"].to(dev)
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4), raw=rc.get("raw", 0)).to(dev); m.load_state_dict(rk["m"]); m.eval()
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}
    log(f"JUGE « combien de poussée sépare ces deux scènes » : tête au pas {rk['it']}, {a.lots} lots de 250 films de jeu libre (2 derniers jamais vus par le juge), puis {a.n_ep} scènes de la tâche {a.task}")

    def encs(b, wins, eyes=False):               # lot (B, T, ...) -> résumés (B, len(wins), D) des fenêtres demandées (eyes : yeux seuls)
        out = []
        for i in range(0, len(b["X"]), 64):
            tok, _ = to_tok0({k_: x[i:i + 64] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
            Z = za[:, :nv].view(B, T, npf, d); S = za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)
            out.append(torch.stack([m.read(Z[:, w:w + n].mean(1) - CZ[w], None if eyes else S[:, w:w + n].mean(1) - CS[w]) for w in wins], 1))
        return torch.cat(out)
    def frozen(b):                               # le présent (les n premières images), la suite figée, sens à venir muets : rien du futur
        bf = {k_: x.clone() for k_, x in b.items()}; B = len(bf["X"])
        for k_ in ("X", "PROP"): bf[k_][:, n:] = bf[k_][:, n - 1:n]
        bf["PROP"][:, n:, 2:] = 0; bf["TOUCH"][:, n:] = 0; bf["CMD"][:, n:] = 0; bf["A"].view(B, T, -1)[:, n:] = 0; return bf
    def static(b, t):                            # l'image t du film, FIGÉE, sens muets, sa main où elle est : le format d'une image-but
        bs = {k_: torch.zeros_like(x) for k_, x in b.items()}; bs["X"] = b["X"][:, t:t + 1].repeat(1, T, 1, 1, 1); bs["PROP"][..., :2] = b["PROP"][:, t:t + 1, :2]; return bs

    # ---------- 1. le juge, appris sur le jeu libre
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}; WA = (0, 2, 4, 6, 8, 10, 12); TB = (n - 1, n + 5, T - 1); DATA = []; Xo, Yo = [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0])); cmd = b["CMD"].float().to(dev) / 0.05
        rA = encs(b, WA); r = encs(frozen(b), (0,))[:, 0]; im = [r]                       # A vécu (fenêtres WA) ; A imaginé : départ sans futur + ses gestes
        for j in range(k): r = m.step(r, cmd[:, j + n]); im.append(r)
        rI = torch.stack([im[w] for w in WA], 1); rB = torch.stack([encs(static(b, t), (k,), eyes=True)[:, 0] for t in TB], 1)
        TO = np.abs(w0["TOUCH"]).sum(-1) > 0; cum = np.concatenate([np.zeros((250, 1)), np.cumsum(TO, 1)], 1); P = w0["POS"][:, :, 0] * H; Hd = w0["HAND"] * H
        for ia, w in enumerate(WA):
            tA = w + n - 1
            for ib, t in enumerate(TB):
                lo, hi = min(tA, t), max(tA, t); y = cum[:, hi + 1] - cum[:, lo + 1]
                for kind, rr in (("vécu", rA), ("imaginé", rI)):
                    DATA.append((c0, kind, torch.cat([rr[:, ia], rB[:, ib], rr[:, ia] - rB[:, ib]], -1).cpu(), torch.from_numpy(y).float(), np.linalg.norm(P[:, t] - P[:, w:w + n].mean(1), axis=-1), np.linalg.norm(Hd[:, t] - Hd[:, w:w + n].mean(1), axis=-1)))
        for w in (0, 6, k): Xo.append(rA[:, WA.index(w)].cpu()); Yo.append(torch.from_numpy(P[:, w:w + n].mean(1)).float())   # INSTRUMENT : lecteur fin de la position (étiquettes : mesure seulement)
        Xo.append(rB.flatten(0, 1).cpu()); Yo.append(torch.from_numpy(np.stack([P[:, t] for t in TB], 1).reshape(-1, 2)).float())
        if (c0 + 1) % 4 == 0: log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    tr = [x for x in DATA if x[0] < a.lots - 2]; te = [x for x in DATA if x[0] >= a.lots - 2]; torch.set_grad_enabled(True)
    judge = mlp_fit(torch.cat([x[2] for x in tr]), torch.cat([x[3] for x in tr])[:, None], dev, steps=a.steps)
    ok = torch.isfinite(torch.cat(Yo)).all(-1); f_obj = mlp_fit(torch.cat(Xo)[ok], torch.cat(Yo)[ok], dev); torch.set_grad_enabled(False)
    J = lambda rA_, rB_: judge(torch.cat([rA_, rB_, rA_ - rB_], -1).cpu())[:, 0].numpy()
    log(f"\n=== 1. LE JUGE SUR DES FILMS DE JEU LIBRE JAMAIS VUS (cible = images avec contact senti entre les deux moments) | {time.time() - t_:.0f}s")
    for kind in ("vécu", "imaginé"):
        X = [x for x in te if x[1] == kind]; pr = judge(torch.cat([x[2] for x in X]))[:, 0].numpy(); y = torch.cat([x[3] for x in X]).numpy(); dp = np.concatenate([x[4] for x in X]); dh = np.concatenate([x[5] for x in X]); f_ = np.isfinite(dp); z = f_ & (y == 0)
        log(f"   A {kind:>7s} ({len(y)} paires) : note du juge contre la poussée sentie {spearmanr(pr, y)[0]:+.2f} | contre le VRAI déplacement de l'objet {spearmanr(pr[f_], dp[f_])[0]:+.2f} (la cible elle-même : {spearmanr(y[f_], dp[f_])[0]:+.2f}) | "
            f"paires SANS contact ({z.mean():.0%}) : note moyenne {pr[z].mean():.2f} (avec contact {pr[f_ & (y > 0)].mean():.2f}), lien avec le déplacement de la MAIN {spearmanr(pr[z], dh[z])[0]:+.2f} (0 = bien)")

    # ---------- 2. dans les scènes de la tâche
    def one(b, win, eyes=False): return encs(b, (win,), eyes)[:, 0]
    def goal(env, hands):
        b = env.batch(env.t - T + 1); K = len(hands); g = np.stack([(env.frame(env.g, h, env.g_ang) * 255).round().astype(np.uint8) for h in hands])
        b = {k_: torch.zeros_like(x).repeat(K, *([1] * (x.dim() - 1))) for k_, x in b.items()}; b["X"] = torch.from_numpy(np.repeat(g[:, None], T, 1))
        b["PROP"] = torch.from_numpy(np.repeat(np.concatenate([hands, np.zeros_like(hands)], -1)[:, None], T, 1).astype(np.float32)); return one(b, k, eyes=True)
    def roll(r, cand):
        c = torch.from_numpy(cand).float().to(dev) / 0.05
        for j in range(c.size(1)): r = m.step(r, c[:, j])
        return r
    ACC = {}; nrm = lambda x: np.linalg.norm(x, axis=-1); TCH = []
    for hz in (8, 12):
        for ep in range(a.n_ep):
            env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + 26); rng = np.random.default_rng(40_000 + ep)
            for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
            s_ = np.clip(rng.normal(0, 0.06, (a.K, -(-hz // 4), 2)), -VMAX, VMAX); cand = np.repeat(s_, 4, 1)[:, :hz].astype(np.float32); cand[0] = 0; d0 = env.dist() * H; tru, mv, hands, arr = [], [], [], []
            for c in cand:
                e = copy.deepcopy(env); h = env.Hp.copy()
                for g in c: e.step(g); h = env.place(h + np.clip(g, -VMAX, VMAX))
                tru.append(e.dist() * H); mv.append(float(np.linalg.norm(e.P - env.P)) * H); hands.append(h); arr.append(e.batch(e.t - T + 1))
            tru, mv = np.array(tru), np.array(mv); TCH.append((mv >= 0.5).mean()); rg = goal(env, np.stack(hands)); rt = one({k_: torch.cat([x[k_] for x in arr]) for k_ in arr[0]}, k)
            r0 = one(frozen(env.batch(env.t - n + 1)), 0); im = roll(r0.expand(a.K, -1), cand); gpx = env.g * H; po = lambda r: f_obj(r.cpu()).numpy()
            V = {"JUGE, vrai résumé d'arrivée (plafond)": J(rt, rg), "JUGE, résumé IMAGINÉ": J(im, rg), "ancienne note (écart de résumés), vrai": (rt - rg).abs().mean(-1).cpu().numpy(), "ancienne note, imaginé": (im - rg).abs().mean(-1).cpu().numpy(),
                 "repère : position lue − vrai but, vrai": nrm(po(rt) - gpx), "repère : position lue − position lue dans l'image-but, vrai": nrm(po(rt) - po(rg)), "repère : position lue − position lue dans l'image-but, imaginé": nrm(po(im) - po(rg))}
            ix = np.where(mv >= 0.5)[0]
            for nm, c in V.items():
                A = ACC.setdefault((hz, nm), dict(rho=[], rho_mv=[], gain=[], best=[], rnd=[])); A["gain"].append(d0 - tru[int(np.argmin(c))]); A["best"].append(d0 - tru.min()); A["rnd"].append(d0 - tru.mean())
                if tru.std() > 0.05: A["rho"].append(spearmanr(c, tru)[0])
                if len(ix) >= 5 and tru[ix].std() > 0.3: A["rho_mv"].append(spearmanr(c[ix], tru[ix])[0])
        log(f"   plans de {hz} gestes faits | {time.time() - t_:.0f}s")
    log(f"\n=== 2. DANS LES SCÈNES DE LA TÂCHE ({a.n_ep} scènes, {a.K} plans joués pour de vrai ; plans qui déplacent l'objet : {np.mean(TCH):.0%}) : accord de rang entre la note et la vraie distance objet–but (+1 parfait, 0 hasard)")
    for (hz, nm), A in ACC.items():
        log(f"   {hz:2d} gestes | {nm:>62s} | accord {np.mean(A['rho']):+.2f} ± {np.std(A['rho']) / np.sqrt(len(A['rho'])):.2f}, parmi les plans qui déplacent l'objet {np.mean(A['rho_mv']) if A['rho_mv'] else float('nan'):+.2f} ({len(A['rho_mv'])} scènes) | "
            f"plan choisi : gain {np.mean(A['gain']):+.2f} px (au hasard {np.mean(A['rnd']):+.2f}, meilleur possible {np.mean(A['best']):+.2f})")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
