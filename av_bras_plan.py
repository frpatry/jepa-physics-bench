"""
PLANIFIER AU BRAS — ÉTAPE 1 : LE PLAFOND, avec le VRAI MONDE à la place de l'imagination (1er janv. 2027, accord user : « on teste plusieurs plans et on choisit le
meilleur pas à pas »). Répète le planificateur de décembre (av_plan0.py : plans en morceaux, note sur la FIN du plan, 4 gestes joués puis il replanifie, image-but
redessinée avec SON BRAS là où il sera) dans le monde du bras. Apporte : la recherche et la note trouvent-elles le DÉTOUR (se placer avant de pousser) au bras ?
À chaque regard : K plans (morceaux de gestes tirés au hasard + la suite du plan précédent + « ne rien faire ») ; chacun est JOUÉ DANS LE VRAI MONDE (la fabrique
rejouée depuis le début du film avec les mêmes gestes : aucune physique recopiée) ; la NOTE = écart, dans les cases de l'œil gelé, entre la dernière image du plan et
la même image où l'objet est AU BUT (même bras, même pose) ; il joue les --n_exec premiers gestes du meilleur plan puis regarde de nouveau.
Lignes : gestes au hasard | un plan tiré au hasard (mêmes plans, sans note) | plans + NOTE | plans + ORACLE (instrument : vraie distance de l'objet au but, plafond de la recherche).
Aucun apprentissage. --pred est accepté (même lanceur Kaggle) mais ne sert pas à l'étape 1.
  python av_bras_plan.py --ckpt .../bras2b_0e_135k.pt --scene droite --easy bas --hh 16 --gif /kaggle/working/gif_plan
"""
import argparse, copy, math, multiprocessing as mp, os, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, H
from av_world0 import VIEW
from av_world5 import shape_alpha
from av_bras0 import gen_bras_stage, PEAU
from av_bras_jeu import ik


def draw_arm(img, S, e, h, hw, Rh, xx, yy):
    """le bras par-dessus une image sans bras — le même dessin que la fabrique (vérifié au lancement : redonne X à partir de XNH)."""
    img = img.copy()
    for p0, p1 in ((S, e), (e, h)):
        v = p1 - p0; s_ = np.clip(((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / float(v @ v), 0, 1); dist = np.hypot(xx - (p0[0] + s_ * v[0]), yy - (p0[1] + s_ * v[1]))
        al = np.clip((hw - dist) * H + 0.5, 0, 1)[..., None].astype(np.float32); img = img * (1 - al) + PEAU * al
    u12 = (h - e) / (np.linalg.norm(h - e) + 1e-12); dx, dy = xx - h[0], yy - h[1]; a_ = dx * u12[0] + dy * u12[1]; b_ = -dx * u12[1] + dy * u12[0]
    hx = np.clip((Rh * 0.85 - np.maximum(abs(a_), abs(b_))) * H + 0.5, 0, 1)[..., None].astype(np.float32); return img * (1 - hx) + hx


_JOB = None
def _run(i): return _JOB(i)                                       # les plans rejoués en parallèle (processus fils par « fork » : ils héritent du monde en cours, ne font que du numpy)


def rank(x): r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r
def spear(x, y): return float(np.corrcoef(rank(x), rank(y))[0, 1]) if (np.std(x) > 1e-9 and np.std(y) > 1e-9) else np.nan


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", default=""); p.add_argument("--n_ep", type=int, default=20); p.add_argument("--steps", type=int, default=120)
    p.add_argument("--n_exec", type=int, default=4, help="gestes joués avant de regarder et replanifier"); p.add_argument("--hh", type=int, default=16, help="longueur d'un plan, en gestes"); p.add_argument("--chunk", type=int, default=4, help="gestes par morceau (un geste tenu)")
    p.add_argument("--k", type=int, default=64, help="plans tirés à chaque regard (+ la suite du précédent + ne rien faire)"); p.add_argument("--easy", default=""); p.add_argument("--scene", default="")
    p.add_argument("--dmin", type=float, default=0.12); p.add_argument("--dmax", type=float, default=0.22); p.add_argument("--warm", type=int, default=4); p.add_argument("--proc", type=int, default=4, help="processus pour rejouer les plans (1 = à la suite)")
    p.add_argument("--gif", default=""); p.add_argument("--viz_ep", type=int, default=8); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False); PI = math.pi
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0)); assert bras, "écrit pour le bébé au bras"
    av_phase0.BRAS = True
    if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev); e = T - 1
    VIe = torch.from_numpy(np.where((md == 0) & (fr == e))[0]).to(dev); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    gk = {**av_phase0.BRAS_KW, **we, "nobj": (1, 1), "nohand": True}; nch = a.hh // a.chunk; assert a.hh % a.chunk == 0 and a.warm + 1 + a.hh >= T
    yy, xx = (np.mgrid[0:H, 0:H].astype(np.float32) + 0.5) / H; FAIL = [a.proc <= 1]

    # ---- CONTRÔLE : mon dessin du bras redonne-t-il l'image de la fabrique ? ----
    hold = {}
    def grab(C): hold.update(S=C["S"], hw=C["hw"], Rh=C["Rh"]); return C["q"]
    er = []
    for s_ in range(10):
        w0 = gen_bras_stage(1, "0e", T, H, seed=770_000 + s_, init=grab, **gk)
        er += [np.abs(draw_arm(w0["XNH"][0, t], hold["S"], w0["ELBOW"][0, t].astype(np.float64), w0["HAND"][0, t].astype(np.float64), hold["hw"], hold["Rh"], xx, yy) - w0["X"][0, t]).max() for t in range(T)]
    log(f"DESSIN DU BRAS (image sans bras + mon dessin, contre l'image de la fabrique, 160 images) : écart maximal {np.max(er):.4f} (0 = identique ; les couleurs vont de 0 à 1) | {time.time() - t_:.0f}s")
    log(f"PLANIFIER AU BRAS, VRAI MONDE : plans de {a.hh} gestes en {nch} morceaux de {a.chunk}, {a.k} plans + la suite du précédent + « ne rien faire », {a.n_exec} gestes joués puis il replanifie ; note = cases de l'œil gelé, dernière image du plan contre la même image avec l'objet au but (même bras)")

    def note(W, g, ang0, C):                                            # W : les films joués de chaque plan -> (K,) écart avec « l'objet au but, mon bras pareil »
        ks = ("X", "XNH", "A", "TOUCH", "PROP", "CMD"); b0 = {k_: np.concatenate([w[k_] for w in W]) for k_ in ks}; bg = {k_: x.copy() for k_, x in b0.items()}
        go = C["cols"][0] * shape_alpha(C["kind"][0], C["s"][0], ang0, g[0], g[1], xx, yy, H)[..., None]
        for n_, w in enumerate(W): bg["X"][n_, e] = draw_arm(go, C["S"], w["E1"], w["H1"], C["hw"], C["Rh"], xx, yy); bg["XNH"][n_, e] = go
        out = []
        for b in (b0, bg):
            bt = to_torch(to_np([b])); zs = []
            for i in range(0, len(W), 34):
                with ac(): tok, _ = to_tok0({k_: x[i:i + 34] for k_, x in bt.items()}, st, v, P_, dev); zs.append(F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))[:, VIe])
            out.append(torch.cat(zs))
        return (out[0] - out[1]).pow(2).sum(-1).mean(-1).cpu().numpy()

    def episode(ep, mode):                                              # mode : hasard / plan_hasard / note / oracle
        E = dict(ok=False, plan=None, k=0, past=[], logs=[], g=None, gimg=None, C=None, chk=0.0); rng = np.random.default_rng(40_000 + ep)
        def init(C):
            r2 = np.random.default_rng(30_000 + ep); Lr = C["L1"] + C["L2"]; rc, Rh, S = float(C["rc"][0]), C["Rh"], C["S"]; off = {"derriere": 0.0, "cote": PI / 2, "devant": PI}.get(a.easy); sd = a.scene in ("droite", "haut"); ht = a.scene == "haut"; E["C"] = C
            if sd and abs(C["qc0"] + PI / 2) > 1e-6: return C["q"]
            for _ in range(5000):
                P = np.array([r2.uniform(0.35, 0.65), r2.uniform(0.45, 0.65)]) if ht else np.array([r2.uniform(0.22, 0.42), r2.uniform(0.30, 0.60)]) if sd else r2.uniform(0.25, 0.75, 2); a_ = -PI / 2 + r2.uniform(-0.2, 0.2) if ht else r2.uniform(-0.2, 0.2) if sd else r2.uniform(0, 2 * PI)   # « haut » (2 janv. 2027) : objet au milieu, but AU-DESSUS : pousser vers le haut, le geste naturel d'un bras qui entre par le bas; g = P + r2.uniform(a.dmin, a.dmax) * np.array([math.cos(a_), math.sin(a_)])
                if np.linalg.norm(P - S) > Lr - rc - 0.12 or not np.all((g > 0.15) & (g < 0.85)) or np.linalg.norm(g - S) > Lr - 0.05: continue
                b_ = a_ + PI + off * r2.choice([-1.0, 1.0]) if off is not None else r2.uniform(0, 2 * PI)
                if a.easy == "bas": b_ = PI / 2 + r2.uniform(-0.3, 0.3); off = 0.0
                hh = P + (rc + Rh + (r2.uniform(0.04, 0.10) if off is not None else r2.uniform(0.03, 0.20))) * np.array([math.cos(b_), math.sin(b_)])
                if not np.all((hh > 0.05) & (hh < 0.95)): continue
                q = ik(C, hh)
                if q is None or not np.all(np.linalg.norm(C["discs"](q) - P, axis=1) > 1.15 * C["s"][0] + C["DRAD"] + 0.01): continue
                C["P"][0] = P; E["g"] = g.astype(np.float32); E["ok"] = True; return q
            return C["q"]
        def sim(cand):                                                  # le VRAI monde : la fabrique rejouée depuis le début du film (gestes vécus, puis le plan)
            past = E["past"]; n0 = len(past); e2 = {}
            def init2(C2): q = init(C2); e2["C"] = C2; return q
            sv = (E["ok"], E["g"], E["C"]); w = gen_bras_stage(1, "0e", a.warm + 1 + n0 + len(cand), H, seed=50_000 + ep, init=init2, pilot=lambda t, C2: np.zeros(2) if t - a.warm - 1 < 0 else (past[t - a.warm - 1] if t - a.warm - 1 < n0 else cand[t - a.warm - 1 - n0]), **gk)
            E["ok"], E["g"], E["C"] = sv; return w
        def job(n_):                                                    # un plan joué dans le vrai monde -> seulement ce qui sert (les T dernières images et les instruments)
            tl = E["tl"]; w = sim(E["cand"][n_]); o = {k_: w[k_][:, -T:].copy() for k_ in ("X", "XNH", "A", "TOUCH", "PROP", "CMD")}
            o.update(E1=w["ELBOW"][0, -1].astype(np.float64), H1=w["HAND"][0, -1].astype(np.float64), P1=w["POS"][0, -1, 0].astype(np.float64), Ptl=w["POS"][0, tl, 0].copy(), tc=bool(np.abs(w["TOUCH"][0, tl + 1:]).sum() > 0)); return o
        def sims(cand, tl):
            global _JOB; E["cand"], E["tl"] = cand, tl; _JOB = job
            if not FAIL[0]:
                try:
                    with mp.get_context("fork").Pool(a.proc) as pool: return pool.map_async(_run, range(len(cand))).get(timeout=240)
                except Exception as ex: FAIL[0] = True; log(f"   (plans en parallèle impossibles : {type(ex).__name__} {ex} -> à la suite)")
            return [job(n_) for n_ in range(len(cand))]
        def tirer(C):
            Lr = C["L1"] + C["L2"]; ph = rng.uniform(0, 2 * PI, (a.k, nch)); sp = np.where(rng.random((a.k, nch)) < 0.15, 0.0, np.exp(rng.uniform(math.log(0.006), math.log(0.1), (a.k, nch))))
            cd = np.repeat(np.stack([sp * np.cos(ph) / Lr, sp * np.sin(ph) / C["L2"]], -1), a.chunk, 1); ex = [np.zeros((a.hh, 2))]
            if E["plan"] is not None: ex.append(np.concatenate([E["plan"][a.n_exec:], np.zeros((a.n_exec, 2))]))
            return np.concatenate([cd, np.stack(ex)])
        def pilot(t, C):
            j = t - a.warm - 1; tl = t - 1; i = C["i"]
            if j < 0 or not E["ok"]: return np.zeros(2)
            if mode == "hasard": ph = rng.uniform(0, 2 * PI); return 0.06 * np.array([math.cos(ph) / (C["L1"] + C["L2"]), math.sin(ph) / C["L2"]])
            if E["plan"] is None or E["k"] >= a.n_exec:
                cand = tirer(C); g = E["g"].astype(np.float64); P0 = C["POS"][i, tl, 0].astype(np.float64); h0 = C["HAND"][i, tl].astype(np.float64); d0 = float(np.linalg.norm(P0 - g)) * H
                if E["gimg"] is None: E["gimg"] = C["cols"][0] * shape_alpha(C["kind"][0], C["s"][0], float(C["ANG"][i, tl, 0]), g[0], g[1], xx, yy, H)[..., None]
                if mode == "plan_hasard": kc = int(rng.integers(a.k))
                else:
                    t1 = time.time(); W = sims(cand, tl); E["chk"] = max(E["chk"], max(float(np.abs(w["Ptl"] - C["POS"][i, tl, 0]).max()) for w in W) * H); t2 = time.time()
                    dE = np.array([np.linalg.norm(w["P1"] - g) for w in W]) * H; mv = np.array([np.linalg.norm(w["P1"] - P0) for w in W]) * H; tc = np.array([w["tc"] for w in W])
                    nt = note(W, g, float(C["ANG"][i, tl, 0]), C); kc = int(nt.argmin()) if mode == "note" else int((dE + 1e-3 * rng.random(len(dE))).argmin()); m_ = mv > 0.5; u = lambda q: q / (np.linalg.norm(q) + 1e-9)
                    E["logs"].append(dict(j=j, d=d0, acc=spear(nt, dE), accm=spear(nt[m_], dE[m_]) if m_.sum() >= 8 else np.nan, gain=d0 - dE[kc], best=d0 - dE.min(), moy=d0 - dE.mean(), touche=float(tc.mean()), ctouche=float(tc[kc]), bouge=float(m_.mean()), cbouge=float(m_[kc]),
                                          rien=float(kc == a.k), suite=float(kc == a.k + 1), side=float(u(P0 - h0) @ u(g - P0)), gap=float(np.linalg.norm(P0 - h0)) * H, ts=t2 - t1, tn=time.time() - t2))
                E["plan"] = cand[kc].copy(); E["k"] = 0
            om = E["plan"][E["k"]]; E["k"] += 1; E["past"].append(om.copy()); return om
        def pilot_h(t, C):
            om = pilot(t, C)
            if mode == "hasard" and t - a.warm - 1 >= 0: E["past"].append(om)
            return om
        w = gen_bras_stage(1, "0e", a.warm + 1 + a.steps, H, seed=50_000 + ep, pilot=pilot_h, init=init, **gk); return w, E

    POL = {"gestes au hasard": "hasard", "un plan tiré au hasard (sans note)": "plan_hasard", "plans + NOTE (vrai monde)": "note", "plans + ORACLE (instrument)": "oracle"}
    RES = {k: [] for k in POL}; LG = {k: [] for k in POL}; TL = {k: [] for k in POL}; VIZ = {k: [] for k in POL}; ep = 0; n_ok = 0; chk = 0.0
    while n_ok < a.n_ep and ep < 20 * a.n_ep:
        ok = True
        for nm, mode in POL.items():
            w, E = episode(ep, mode)
            if not E["ok"]: ok = False; break
            g = E["g"]; ts = a.warm; Pp = w["POS"][0, ts:, 0] * H; D = np.linalg.norm(Pp - g * H, axis=-1); mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(w["TOUCH"][0, ts + 1:]).sum(-1) > 0; part = w["PART"][0, ts + 1:, 0]; push = mvs > 0.2; chk = max(chk, E["chk"])
            Hm = np.linalg.norm(np.diff(w["HAND"][0, ts:] * H, axis=0), axis=-1); oh_ = Pp - w["HAND"][0, ts:] * H; og_ = g * H - Pp; sd = (oh_ * og_).sum(-1) / (np.linalg.norm(oh_, axis=-1) * np.linalg.norm(og_, axis=-1) + 1e-9)
            TL[nm].append(np.stack([Hm, mvs, tc.astype(np.float32), D[1:], sd[1:], np.linalg.norm(oh_, axis=-1)[1:]]))
            RES[nm].append(dict(d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), any=tc.any(), touch=tc.mean(), path=mvs.sum(), good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan, npush=int(push.sum()),
                                main=float((part == 3).sum() / max((part > 0).sum(), 1)) if (part > 0).any() else np.nan, out=float(np.mean(~w["INVIEW"][0, ts:])), der=float(np.mean(sd[1:] > 0.7))))
            for x_ in E["logs"]: x_["ep"] = ep
            LG[nm] += E["logs"]
            if mode in ("note", "oracle") and a.gif and len(VIZ[nm]) < a.viz_ep: VIZ[nm].append((ep, w["X"][0, ts:].copy(), E["gimg"], g.copy(), D))
            if n_ok == 0 and E["logs"]: log(f"   (1er épisode, {nm}) un regard = {np.mean([x['ts'] for x in E['logs']]):.1f} s de monde rejoué + {np.mean([x['tn'] for x in E['logs']]):.2f} s de note | {time.time() - t_:.0f}s")
        ep += 1
        if ok:
            n_ok += 1; log(f"   épisode {n_ok}/{a.n_ep} : " + " | ".join(f"{nm.split(' (')[0]} {RES[nm][-1]['d0']:.1f} -> {RES[nm][-1]['d0'] - RES[nm][-1]['fin']:.1f} px (au mieux {RES[nm][-1]['d0'] - RES[nm][-1]['best']:.1f})" for nm in POL) + f" | {time.time() - t_:.0f}s")
        else:
            for nm in POL: RES[nm] = RES[nm][:n_ok]; TL[nm] = TL[nm][:n_ok]; LG[nm] = [x for x in LG[nm] if x.get("ep") != ep - 1]; VIZ[nm] = [x for x in VIZ[nm] if x[0] != ep - 1]
    m = lambda nm, k_: float(np.nanmean([r[k_] for r in RES[nm]])); nom = "« " + a.easy + " »" if a.easy else "main n'importe où près de l'objet"; W_ = max(len(k) for k in POL)
    log(f"\nMONDE REJOUÉ : écart maximal entre le monde rejoué et le monde vécu, position de l'objet au moment du regard : {chk:.5f} px (0 = le même monde)")
    log(f"\n=== JOUE-T-IL AVEC L'OBJET ? ({n_ok} épisodes × {a.steps} gestes, départ {nom}, scène « {a.scene} » ; {ep - n_ok} tirages écartés)")
    for nm in POL:
        log(f"   {nm:>{W_}s} : touche l'objet dans {m(nm, 'any'):.0%} des épisodes ({m(nm, 'touch'):.0%} des gestes ; avec la MAIN {m(nm, 'main'):.0%} des contacts) | objet déplacé de {m(nm, 'path'):.1f} px en {m(nm, 'npush'):.0f} poussées | poussées qui rapprochent du but : {m(nm, 'good'):.0%} | main hors du champ {m(nm, 'out'):.0%} du temps | main DERRIÈRE l'objet vu du but {m(nm, 'der'):.0%} des gestes")
    log(f"\n=== L'OBJET ARRIVE-T-IL ? (but à {m('gestes au hasard', 'd0'):.1f} px au départ)")
    for nm in POL:
        log(f"   {nm:>{W_}s} : objet rapproché du but de {m(nm, 'fin'):+.1f} px à la fin ({m(nm, 'fin') / m(nm, 'd0'):+.0%} du chemin ; au mieux {m(nm, 'best'):+.1f} px) | épisodes où il se rapproche (> 1 px) : {np.mean([r['fin'] > 1 for r in RES[nm]]):.0%} | où il s'éloigne (> 1 px) : {np.mean([r['fin'] < -1 for r in RES[nm]]):.0%}")
    log("\n=== COMMENT FINIT CHAQUE ÉPISODE ? (arrivé = objet à moins de 2 px du but)")
    for nm in POL:
        R_ = RES[nm]; fin_ = np.array([r["d0"] - r["fin"] for r in R_]); min_ = np.array([r["d0"] - r["best"] for r in R_]); pa_ = np.array([r["path"] for r in R_])
        log(f"   {nm:>{W_}s} : ARRIVE ET RESTE {np.mean(fin_ < 2):.0%} | arrive puis REPOUSSE plus loin {np.mean((min_ < 2) & (fin_ >= 2)):.0%} | NE POUSSE PAS (objet déplacé de moins de 1 px) {np.mean(pa_ < 1):.0%} | pousse sans arriver {np.mean((min_ >= 2) & (pa_ >= 1)):.0%} | distance finale médiane {np.median(fin_):.1f} px")
    nb = 5; log(f"\n=== AU FIL DU TEMPS ({nb} tranches ; moyenne des épisodes)")
    for nm in POL:
        q_ = np.stack(TL[nm]); ed = np.linspace(0, q_.shape[2], nb + 1).astype(int); log(f"   {nm.strip()}")
        for b_ in range(nb): z = q_[:, :, ed[b_]:ed[b_ + 1]]; log(f"      gestes {ed[b_]:3d}–{ed[b_ + 1]:3d} : main {z[:, 0].mean():.2f} px par geste | au contact {z[:, 2].mean():.0%} des gestes | objet déplacé de {z[:, 1].sum(-1).mean():4.1f} px | but à {z[:, 3, -1].mean():4.1f} px | main DERRIÈRE l'objet vu du but (côté > +0,7) {np.mean(z[:, 4] > 0.7):.0%} des gestes (côté moyen {z[:, 4].mean():+.2f}) | main à {z[:, 5].mean():4.1f} px de l'objet")
    log("\n=== LA NOTE ET LA RECHERCHE (tous les regards ; « accord » = rang de la note contre rang de la vraie distance finale de l'objet au but, +1 = la note classe les plans comme la vérité, 0 = hasard)")
    for nm in ("plans + NOTE (vrai monde)", "plans + ORACLE (instrument)"):
        L_ = LG[nm]; f = lambda S_, k_: float(np.nanmean([x[k_] for x in S_])) if S_ else float("nan")
        for gn, S_ in (("tous les regards", L_), ("main PAS derrière (côté ≤ +0,7)", [x for x in L_ if x["side"] <= 0.7]), ("main derrière (> +0,7)", [x for x in L_ if x["side"] > 0.7]), ("objet à plus de 3 px du but", [x for x in L_ if x["d"] > 3]), ("objet à moins de 3 px du but", [x for x in L_ if x["d"] <= 3])):
            if len(S_) < 5: continue
            log(f"   {nm:>{W_}s} | {gn:>32s} : {len(S_):4d} regards | accord {f(S_, 'acc'):+.2f} (parmi les plans qui déplacent l'objet {f(S_, 'accm'):+.2f}) | plans qui touchent {f(S_, 'touche'):.0%}, qui déplacent l'objet {f(S_, 'bouge'):.0%} | le plan CHOISI : touche {f(S_, 'ctouche'):.0%}, déplace {f(S_, 'cbouge'):.0%}, « ne rien faire » {f(S_, 'rien'):.0%}, suite du précédent {f(S_, 'suite'):.0%} | à la fin du plan l'objet est rapproché de {f(S_, 'gain'):+.2f} px (le meilleur des plans {f(S_, 'best'):+.2f}, la moyenne des plans {f(S_, 'moy'):+.2f})")
    if a.gif:
        from PIL import Image; os.makedirs(a.gif, exist_ok=True); Z = 6
        def big(im, g=None):
            q = (np.clip(im, 0, 1) * 255).astype(np.uint8).repeat(Z, 0).repeat(Z, 1)
            if g is not None: cx, cy = int(g[0] * H * Z), int(g[1] * H * Z); q[max(cy - 1, 0):cy + 2, max(cx - 6, 0):cx + 7] = (0, 255, 0); q[max(cy - 6, 0):cy + 7, max(cx - 1, 0):cx + 2] = (0, 255, 0)
            return q
        for nm, tag in (("plans + NOTE (vrai monde)", "note"), ("plans + ORACLE (instrument)", "oracle")):
            rows = []
            for ep_, X_, gi, g, D in VIZ[nm]:
                fr_ = [Image.fromarray(np.concatenate([big(x, g), np.full((H * Z, 4, 3), 90, np.uint8), big(gi)], 1)) for x in X_]; fr_[0].save(f"{a.gif}/{tag}_ep{ep_}.gif", save_all=True, append_images=fr_[1:], duration=90, loop=0)
                rows.append(np.concatenate([big(X_[t], g) for t in np.linspace(0, len(X_) - 1, 13).astype(int)] + [big(gi)], 1)); log(f"   GIF {tag} épisode {ep_} : but {D[0]:.1f} -> {D[-1]:.1f} px (au mieux {D.min():.1f})")
            if rows: Image.fromarray(np.concatenate(rows, 0)).save(f"{a.gif}/{tag}_planche.jpg", quality=88)
        log(f"planches : {a.gif}/note_planche.jpg et oracle_planche.jpg (une ligne par épisode : 13 instants, croix verte = le but, dernière colonne = l'image du but)")
    log(f"fini | {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
