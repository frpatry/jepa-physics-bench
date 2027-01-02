"""
JOUER AVEC LE FILM À TROU, AU BRAS (1er janv. 2027, user : « essayons de voir si on arrive à jouer avec l'imagination »). Portage d'av_trou_play.py (13 déc.) au bébé au bras.
À chaque regard : début du film = ce qu'il vient de vivre (variante B : 1 image SANS son bras + ses sens ; A : 4 images avec son bras), dernière image = LE BUT (l'objet à
l'endroit voulu, SANS bras) ; il REMPLIT son sens du bras ; on lit dans le bras rempli les ANGLES que son bras lui donnerait (lecteur de SON sens du bras, appris sur le jeu
libre) et sa volonté est d'aller vers ces angles ; après --n_exec gestes il regarde de nouveau. Pas de plans à comparer, pas de note, aucun apprentissage sur la tâche.
MONDE JOUABLE = la fabrique de ses films elle-même (av_bras0.gen_bras, pilotée de l'extérieur) : même physique, mêmes sens, même dessin. Contrôle au début : ses vrais gestes
rejoués dans le monde jouable redonnent le même film. UN objet (comme les films de mesure), objet et but à portée du bras.
VERDICT = l'objet (part du chemin vers le but) et, d'abord, JOUE-T-IL (touche, pousse, dans le bon sens). Contrôles : sans image du but ; gestes au hasard.
  python av_bras_jeu.py --ckpt .../bras2b_0e_135k.pt --pred .../trou_bras_c.pt --easy derriere --gif /kaggle/working/gif_derriere
"""
import argparse, copy, math, os, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import VIEW, cont_sound, fric_sound
from av_world5 import shape_alpha
from av_jepa import render_audio, SPF, SR
from av_bras0 import gen_bras_stage
from av_trou_train import wrap
import av_trou_sens
from av_trou_sens import lecteur_nl


def ik(C, ht):
    """pose (épaule, coude) qui met la main en ht, ou None (hors de portée, butée) — même calcul que la pose de départ de la fabrique."""
    S, L1, L2, side, qc0 = C["S"], C["L1"], C["L2"], C["side"], C["qc0"]; q1lo, q1hi, q2lo, q2hi = C["lim"]; dv = ht - S; d = float(np.linalg.norm(dv))
    if d > 0.98 * (L1 + L2) or d < abs(L1 - L2) + 0.02: return None
    q2 = side * math.acos(float(np.clip((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1))); q1 = math.atan2(dv[1], dv[0]) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q1 = (q1 - qc0 + math.pi) % (2 * math.pi) - math.pi + qc0
    return np.array([q1, q2]) if (q1lo <= q1 <= q1hi and q2lo <= q2 <= q2hi) else None


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=40); p.add_argument("--steps", type=int, default=120)
    p.add_argument("--var", default="B"); p.add_argument("--n_exec", type=int, default=4, help="gestes exécutés avant de regarder et remplir de nouveau"); p.add_argument("--easy", default="", help="derriere / cote / devant : où démarre la main par rapport à l'objet, vu du but ; vide = n'importe où près de l'objet")
    p.add_argument("--scene", default="", help="droite (1er janv. 2027, test « presque facile » de l'user) : le bras entre par le BAS de l'image, l'objet est à GAUCHE, le but à sa DROITE ; avec --easy bas la main démarre SOUS l'objet (du côté de l'épaule), avec --easy derriere à sa gauche")
    p.add_argument("--pas", type=int, default=1, help="FILMS ESPACÉS (1er janv. 2027) : l'imagination a appris sur des films à une image sur N -> le but est posé (T − 1) × N gestes plus loin, le bras rempli a un point tous les N gestes ; lecteurs refaits sur des films espacés ; variante B seulement")
    p.add_argument("--dmin", type=float, default=0.12); p.add_argument("--dmax", type=float, default=0.22); p.add_argument("--lots", type=int, default=8, help="lots de 250 films de jeu libre pour les lecteurs"); p.add_argument("--warm", type=int, default=4, help="images immobiles avant le premier regard")
    p.add_argument("--gif", default="", help="dossier : un GIF par épisode (les --viz_ep premiers, avec l'image du but) + une planche"); p.add_argument("--viz_ep", type=int, default=8); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0)); assert bras, "écrit pour le bébé au bras"
    av_phase0.BRAS = True; av_trou_sens.PAS = a.pas; assert a.pas == 1 or a.var == "B", "films espacés : variante B seulement (le début = l'instant présent)"
    if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    VI = [torch.from_numpy(np.where((md == 0) & (fr == t))[0]).to(dev) for t in range(T)]; arm = nv + 2 * T + np.arange(T); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    gk = {**av_phase0.BRAS_KW, **we, "nobj": (1, 1), "nohand": True}; hum = float(gk.get("hum", 0.15)); a_sub = int(gk.get("a_sub", 2)); t0 = 3 if a.var == "A" else 0; e = T - 1; PI = math.pi

    # ---- CONTRÔLE DU MONDE JOUABLE : ses vrais gestes rejoués redonnent-ils le même film ? ----
    dq, dh, do = [], [], []
    for s_ in range(20):
        w0 = gen_bras_stage(1, "0e", T, H, seed=770_000 + s_, **gk); w1 = gen_bras_stage(1, "0e", T, H, seed=770_000 + s_, pilot=lambda t, C: w0["CMD"][0, t], **gk)
        dq.append(np.abs(w1["Q"] - w0["Q"]).max()); dh.append(np.linalg.norm(w1["HAND"] - w0["HAND"], axis=-1).max() * H); do.append(np.nanmax(np.linalg.norm(w1["POS"][:, :, 0] - w0["POS"][:, :, 0], axis=-1)) * H)
    log(f"MONDE JOUABLE (la fabrique pilotée) — vrais gestes rejoués, 20 films : écart maximal des angles {np.max(dq):.5f} rad, de la main {np.max(dh):.3f} px, de l'objet {np.max(do):.3f} px (médiane {np.median(do):.3f}) | {time.time() - t_:.0f}s")

    # ---- LECTEURS de SON sens du bras (jeu libre, un objet) : latent du bras -> les angles que son bras lui donne ; -> la main (instrument, pour décrire) ----
    Xa, Yq, Yh = [], [], []
    for c0 in range(a.lots):
        w0 = av_trou_sens.gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), nohand=True, **we); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            with ac(): tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Yq.append(torch.from_numpy(w0["PROP"][i:i + 50, :, :2].reshape(-1, 2)).float()); Yh.append(torch.from_numpy((w0["HAND"][i:i + 50] * H).reshape(-1, 2)).float())
    Xa, Yq, Yh = torch.cat(Xa), torch.cat(Yq), torch.cat(Yh); cut = len(Xa) * 4 // 5; fq = lecteur_nl(Xa[:cut], Yq[:cut], dev); fh = lecteur_nl(Xa[:cut], Yh[:cut], dev)
    log(f"JOUER AU BRAS (imagination du pas {pk.get('it', '?')}) : variante {a.var}, but posé à l'image {e} du film = {(e - t0) * a.pas} gestes plus loin (une image sur {a.pas}), {a.n_exec} gestes puis il regarde de nouveau | lecteurs de son sens du bras (films jamais vus) : "
        f"angles {float((fq(Xa[cut:]) - Yq[cut:]).abs().mean()) * 180:.2f}° ; main {float((fh(Xa[cut:]) - Yh[cut:]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")

    rga = np.random.default_rng(7); pad = lambda x: np.concatenate([x, np.zeros((T - len(x),) + x.shape[1:], x.dtype)]) if len(x) < T else x

    def fill(C, tl, end, g):                                            # -> angles remplis (e - t0, 2) en radians, mains lues (e - t0, 2) en unités du monde
        i = C["i"]; s0 = tl - t0; W_ = slice(s0, s0 + T); k = tl - s0
        Hh = pad(C["HAND"][i, W_].copy()); Pp = pad(C["POS"][i, W_, :1].copy()); hv = pad(np.asarray(C["hv"][W_], np.float64).copy()); Hh[k + 1:] = Hh[k]; Pp[k + 1:] = Pp[k]; hv[k + 1:] = 0
        extra = cont_sound(2 * hum * hv / 0.08, np.clip(Hh[:, 0], 0, 1), T, rga, "froisse") + (fric_sound(Pp, C["mat"], C["m"], T, hum) if hum > 0 else 0)
        ev = [(x[0] - s0,) + tuple(x[1:]) for x in C["ev"] if 0 <= x[0] - s0 < T]
        A = render_audio(ev, C["mat"], C["m"], T, a_sub, rga, C["W"], C["win"], np.arange(T * SPF) / SR, 1, np.zeros(T, bool), extra)
        Xn = pad(C["XNH"][i, W_].copy())
        if end:                                                         # l'image du but : l'objet (tourné comme maintenant) à l'endroit voulu, sans bras
            al = shape_alpha(C["kind"][0], C["s"][0], float(C["ANG"][i, tl, 0]), g[0], g[1], C["xx"], C["yy"], H)[..., None]; Xn[e] = C["cols"][0] * al
        b = to_torch(to_np([dict(X=pad(C["X"][i, W_].copy())[None], XNH=Xn[None], A=A[None], TOUCH=pad(C["TOUCH"][i, W_].copy())[None], PROP=pad(C["PROP"][i, W_].copy())[None], CMD=pad(C["CMD"][i, W_].copy())[None])]))
        tok, cmd = to_tok0(b, st, v, P_, dev); tokn, _ = to_tok0({**b, "X": b["XNH"]}, st, v, P_, dev); tm = tok.clone()
        if t0 == 0: tm[:, VI[0]] = tokn[:, VI[0]]
        if end: tm[:, VI[e]] = tokn[:, VI[e]]
        ti0 = np.where((md != 0) & (fr > t0) & (fr <= e))[0]; ci = torch.from_numpy(np.where((fr <= t0) | (((md == 0) & (fr == e)) if end else False))[0]).to(dev)[None]; ti = torch.from_numpy(ti0).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
        with ac(): pr = pred(baby.context(_gather(tm, ci), ci), ti, c3, ci).float().cpu()[0]
        za = pr[torch.from_numpy(md[ti0] == 3)]; qq = fq(za).numpy(); return np.stack([qq[:, 0] * PI - PI, qq[:, 1] * PI], 1), fh(za).numpy() / H, Xn[e].copy()

    def episode(ep, end):                                               # end : None = hasard, True = image du but, False = sans image du but
        E = dict(ok=False, plan=None, k=0, logs=[], g=None, gimg=None); rng = np.random.default_rng(40_000 + ep)
        def init(C):
            r2 = np.random.default_rng(30_000 + ep); Lr = C["L1"] + C["L2"]; rc, Rh, S = float(C["rc"][0]), C["Rh"], C["S"]; off = {"derriere": 0.0, "cote": PI / 2, "devant": PI}.get(a.easy); sd = a.scene == "droite"
            if sd and abs(C["qc0"] + PI / 2) > 1e-6: return C["q"]        # scène « droite » : seulement les corps dont le bras entre par le bas
            for _ in range(5000):
                P = np.array([r2.uniform(0.22, 0.42), r2.uniform(0.30, 0.60)]) if sd else r2.uniform(0.25, 0.75, 2); a_ = r2.uniform(-0.2, 0.2) if sd else r2.uniform(0, 2 * PI); g = P + r2.uniform(a.dmin, a.dmax) * np.array([math.cos(a_), math.sin(a_)])
                if np.linalg.norm(P - S) > Lr - rc - 0.12 or not np.all((g > 0.15) & (g < 0.85)) or np.linalg.norm(g - S) > Lr - 0.05: continue
                b_ = a_ + PI + off * r2.choice([-1.0, 1.0]) if off is not None else r2.uniform(0, 2 * PI)
                if a.easy == "bas": b_ = PI / 2 + r2.uniform(-0.3, 0.3); off = 0.0   # main SOUS l'objet (vers l'épaule), à la distance des départs « faciles »
                hh = P + (rc + Rh + (r2.uniform(0.04, 0.10) if off is not None else r2.uniform(0.03, 0.20))) * np.array([math.cos(b_), math.sin(b_)])
                if not np.all((hh > 0.05) & (hh < 0.95)): continue
                q = ik(C, hh)
                if q is None or not np.all(np.linalg.norm(C["discs"](q) - P, axis=1) > 1.15 * C["s"][0] + C["DRAD"] + 0.01): continue
                C["P"][0] = P; E["g"] = g.astype(np.float32); E["ok"] = True; return q
            return C["q"]
        def pilot(t, C):
            j = t - a.warm - 1; tl = t - 1; i = C["i"]
            if j < 0 or not E["ok"]: return np.zeros(2)
            if end is None: ph = rng.uniform(0, 2 * PI); return 0.06 * np.array([math.cos(ph) / (C["L1"] + C["L2"]), math.sin(ph) / C["L2"]])
            if E["plan"] is None or E["k"] >= a.n_exec:
                E["plan"], ph_, gi = fill(C, tl, end, E["g"]); E["k"] = 0; E["gimg"] = gi if E["gimg"] is None else E["gimg"]
                h, P, g = C["HAND"][i, tl].astype(np.float64), C["POS"][i, tl, 0].astype(np.float64), E["g"]; u = lambda q: q / (np.linalg.norm(q) + 1e-9); og, oh = g - P, P - h; ix = min(max(math.ceil(a.n_exec / a.pas) - 1, 0), len(ph_) - 1); pd = ph_[ix] - h; sd_ = lambda x: float(u(P - x) @ u(og)); kn = int(np.linalg.norm(ph_ - P, axis=1).argmin())
                E["logs"].append(dict(j=j, d=float(np.linalg.norm(og)) * H, side=float(u(oh) @ u(og)), toobj=float(u(pd) @ u(oh)), togoal=float(u(pd) @ u(og)), amp=float(np.linalg.norm(pd)) * H, gap=float(np.linalg.norm(oh)) * H, full=float(np.linalg.norm(ph_[-1] - h)) * H, endobj=float(np.linalg.norm(ph_[-1] - P)) * H, dside=sd_(ph_[ix]) - sd_(h), sidemin=sd_(ph_[kn]), tmin=(kn + 1) * a.pas))
            qs = np.array([C["PROP"][i, tl, 0] * PI - PI, C["PROP"][i, tl, 1] * PI]); ix = min(E["k"] // a.pas, len(E["plan"]) - 1); om = (E["plan"][ix] - qs) / (a.pas - E["k"] % a.pas); E["k"] += 1; return om   # la volonté qui mène son bras là où il l'a rempli
        w = gen_bras_stage(1, "0e", a.warm + 1 + a.steps, H, seed=50_000 + ep, pilot=pilot, init=init, **gk); return w, E

    POL = {"hasard": None, "film à trou, image du but": True, "contrôle : film à trou SANS image du but": False}; RES = {k: [] for k in POL}; LG = {k: [] for k in POL}; TL = {k: [] for k in POL}; VIZ = []; ep = 0; n_ok = 0
    while n_ok < a.n_ep and ep < 20 * a.n_ep:
        ok = True
        for nm, end in POL.items():
            w, E = episode(ep, end)
            if not E["ok"]: ok = False; break
            g = E["g"]; ts = a.warm; Pp = w["POS"][0, ts:, 0] * H; D = np.linalg.norm(Pp - g * H, axis=-1); mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(w["TOUCH"][0, ts + 1:]).sum(-1) > 0; part = w["PART"][0, ts + 1:, 0]; push = mvs > 0.2
            Hm = np.linalg.norm(np.diff(w["HAND"][0, ts:] * H, axis=0), axis=-1); oh_ = Pp - w["HAND"][0, ts:] * H; og_ = g * H - Pp; sd = (oh_ * og_).sum(-1) / (np.linalg.norm(oh_, axis=-1) * np.linalg.norm(og_, axis=-1) + 1e-9)
            TL[nm].append(np.stack([Hm, mvs, tc.astype(np.float32), D[1:], sd[1:], np.linalg.norm(oh_, axis=-1)[1:]]))
            RES[nm].append(dict(d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), any=tc.any(), touch=tc.mean(), path=mvs.sum(), good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan, npush=int(push.sum()),
                                main=float((part == 3).sum() / max((part > 0).sum(), 1)) if (part > 0).any() else np.nan, out=float(np.mean(~w["INVIEW"][0, ts:]))))
            for i_, x_ in enumerate(E["logs"]): x_["dn"] = E["logs"][i_ + 1]["d"] if i_ + 1 < len(E["logs"]) else float(D[-1]); x_["ep"] = ep
            LG[nm] += E["logs"]
            if end is True and a.gif and len(VIZ) < a.viz_ep: VIZ.append((ep, w["X"][0, ts:].copy(), E["gimg"], g.copy(), D, list(E["logs"])))
        ep += 1
        if ok:
            n_ok += 1
            if n_ok % 5 == 0: log(f"   épisode {n_ok}/{a.n_ep} | {time.time() - t_:.0f}s")
        else:
            for nm in POL: RES[nm] = RES[nm][:n_ok]; TL[nm] = TL[nm][:n_ok]; LG[nm] = [x for x in LG[nm] if x.get("ep") != ep - 1]
    m = lambda nm, k_: float(np.nanmean([r[k_] for r in RES[nm]])); nom = "« " + a.easy + " »" if a.easy else "main n'importe où près de l'objet"
    log(f"\n=== JOUE-T-IL AVEC L'OBJET ? ({n_ok} épisodes × {a.steps} gestes, départ {nom} ; {ep - n_ok} tirages écartés)")
    for nm in POL:
        log(f"   {nm:>42s} : touche l'objet dans {m(nm, 'any'):.0%} des épisodes ({m(nm, 'touch'):.0%} des gestes ; avec la MAIN {m(nm, 'main'):.0%} des contacts) | objet déplacé de {m(nm, 'path'):.1f} px en {m(nm, 'npush'):.0f} poussées | poussées qui rapprochent du but : {m(nm, 'good'):.0%} | main hors du champ {m(nm, 'out'):.0%} du temps")
    log(f"\n=== L'OBJET ARRIVE-T-IL ? (but à {m('hasard', 'd0'):.1f} px au départ)")
    for nm in POL:
        log(f"   {nm:>42s} : objet rapproché du but de {m(nm, 'fin'):+.1f} px à la fin ({m(nm, 'fin') / m(nm, 'd0'):+.0%} du chemin ; au mieux {m(nm, 'best'):+.1f} px) | épisodes où il se rapproche (> 1 px) : {np.mean([r['fin'] > 1 for r in RES[nm]]):.0%} | où il s'éloigne (> 1 px) : {np.mean([r['fin'] < -1 for r in RES[nm]]):.0%}")
    log("\n=== COMMENT FINIT CHAQUE ÉPISODE ? (arrivé = objet à moins de 2 px du but)")
    for nm in POL:
        R_ = RES[nm]; fin_ = np.array([r["d0"] - r["fin"] for r in R_]); min_ = np.array([r["d0"] - r["best"] for r in R_]); pa_ = np.array([r["path"] for r in R_])
        log(f"   {nm:>42s} : ARRIVE ET RESTE {np.mean(fin_ < 2):.0%} | arrive puis REPOUSSE plus loin {np.mean((min_ < 2) & (fin_ >= 2)):.0%} | NE POUSSE PAS (objet déplacé de moins de 1 px) {np.mean(pa_ < 1):.0%} | pousse sans arriver {np.mean((min_ >= 2) & (pa_ >= 1)):.0%} | distance finale médiane {np.median(fin_):.1f} px")
    nb = 5; log(f"\n=== AU FIL DU TEMPS ({nb} tranches ; moyenne des épisodes) : la main bouge de … px par geste | gestes au contact | objet déplacé dans la tranche | distance au but")
    for nm in POL:
        q_ = np.stack(TL[nm]); ed = np.linspace(0, q_.shape[2], nb + 1).astype(int); log(f"   {nm.strip()}")
        for b_ in range(nb): z = q_[:, :, ed[b_]:ed[b_ + 1]]; log(f"      gestes {ed[b_]:3d}–{ed[b_ + 1]:3d} : main {z[:, 0].mean():.2f} px par geste | au contact {z[:, 2].mean():.0%} des gestes | objet déplacé de {z[:, 1].sum(-1).mean():4.1f} px | but à {z[:, 3, -1].mean():4.1f} px | main DERRIÈRE l'objet vu du but (côté > +0,7) {np.mean(z[:, 4] > 0.7):.0%} des gestes (côté moyen {z[:, 4].mean():+.2f}) | main à {z[:, 5].mean():4.1f} px de l'objet")
    log("\n=== LES BRAS REMPLIS (tous les regards) : où va la main dans le bras qu'il remplit ?")
    for nm in POL:
        L_ = LG[nm]
        if not L_: continue
        for gn, S_ in (("tous les regards", L_), ("main DERRIÈRE l'objet (> +0,7)", [x for x in L_ if x["side"] > 0.7]), ("main ailleurs", [x for x in L_ if x["side"] <= 0.7]), ("main LOIN de l'objet (> 8 px)", [x for x in L_ if x["gap"] > 8])):
            if len(S_) >= 5: log(f"   {nm:>42s} | {gn:>30s} : {len(S_):4d} regards | les {a.n_exec} gestes remplis partent vers l'objet {np.mean([x['toobj'] for x in S_]):+.2f}, dans le sens du but {np.mean([x['togoal'] for x in S_]):+.2f}, longueur {np.mean([x['amp'] for x in S_]):.1f} px | bras entier : long de {np.mean([x['full'] for x in S_]):.1f} px, finit à {np.mean([x['endobj'] for x in S_]):.1f} px de l'objet (la main en était à {np.mean([x['gap'] for x in S_]):.1f}) | au regard suivant le but est {np.mean([x['dn'] - x['d'] for x in S_]):+.2f} px plus loin | SE PLACE-T-IL ? ses premiers gestes remplis changent le côté de {np.mean([x['dside'] for x in S_]):+.2f} ; au plus près de l'objet (dans {np.mean([x['tmin'] for x in S_]):.0f} gestes) la main remplie est du côté {np.mean([x['sidemin'] for x in S_]):+.2f} (+1 = pile derrière)")
    if a.gif and VIZ:
        from PIL import Image; os.makedirs(a.gif, exist_ok=True); Z = 6
        def big(im, g=None):
            q = (np.clip(im, 0, 1) * 255).astype(np.uint8).repeat(Z, 0).repeat(Z, 1)
            if g is not None: cx, cy = int(g[0] * H * Z), int(g[1] * H * Z); q[max(cy - 1, 0):cy + 2, max(cx - 6, 0):cx + 7] = (0, 255, 0); q[max(cy - 6, 0):cy + 7, max(cx - 1, 0):cx + 2] = (0, 255, 0)
            return q
        rows = []
        for ep_, X_, gi, g, D, _ in VIZ:
            fr_ = [Image.fromarray(np.concatenate([big(x, g), np.full((H * Z, 4, 3), 90, np.uint8), big(gi)], 1)) for x in X_]; fr_[0].save(f"{a.gif}/ep{ep_}.gif", save_all=True, append_images=fr_[1:], duration=90, loop=0)
            rows.append(np.concatenate([big(X_[t], g) for t in np.linspace(0, len(X_) - 1, 9).astype(int)] + [big(gi)], 1)); log(f"   GIF épisode {ep_} : but {D[0]:.1f} -> {D[-1]:.1f} px (au mieux {D.min():.1f})")
        Image.fromarray(np.concatenate(rows, 0)).save(f"{a.gif}/planche.jpg", quality=88); log(f"planche : {a.gif}/planche.jpg (une ligne par épisode : 9 instants, croix verte = le but, dernière colonne = l'image du but donnée)")
    log(f"fini | {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
