"""
JOUER AVEC LE FILM À TROU (13 déc. 2026, user : « le but est toujours l'objet au bon endroit ; les sens, le bras, la main sont une façon d'y arriver »).
À chaque décision : début du film = ce qu'il vient de vivre (variante A : 4 images avec sa main et ses sens ; B : 1 image sans sa main + ses sens),
dernière image = LE BUT (l'objet à l'endroit voulu, SANS main) ; il REMPLIT son bras ; on lit dans le bras rempli la position que son bras lui donnerait
(lecteur de SON sens du bras, appris sur le jeu libre) et il fait le geste qui y mène ; après --n_exec gestes il regarde de nouveau et remplit de nouveau.
Pas de plans à comparer, pas de note. VERDICT = l'objet : part du chemin vers le but réellement parcourue (mêmes épisodes que les tests « facile » / « de loin »).
Contrôle : le même sans l'image du but (remplir sans savoir où aller) ; repère : gestes au hasard.
  python av_trou_play.py --ckpt .../bebe5loc_0e_70k.pt --pred /kaggle/working/trou_sens2.pt --easy derriere
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume import ridge
from av_plan0 import Push0, VMAX, save_gif
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=20); p.add_argument("--steps", type=int, default=48)
    p.add_argument("--var", default="A", help="A : début = 4 images vécues avec sa main ; B : début = 1 image sans sa main + ses sens"); p.add_argument("--e", type=int, default=15, help="image du film où l'on pose le but")
    p.add_argument("--n_exec", type=int, default=4, help="gestes exécutés avant de regarder et remplir de nouveau"); p.add_argument("--easy", default=""); p.add_argument("--dmin", type=float, default=0.12); p.add_argument("--dmax", type=float, default=0.22)
    p.add_argument("--task", default="objet", choices=["objet", "pusht"], help="pusht : amener le T sur une position ET une orientation (image du but = le T-but sans main ; jugé à la couverture)"); p.add_argument("--task_scale", type=float, default=1.0, help="taille de l'objet de la tâche (1 = taille normale)"); p.add_argument("--mur", type=float, default=0.0, help="ne garder que les épisodes où l'objet ET le but sont à plus de --mur (unités du monde) de tous les murs"); p.add_argument("--meme", type=int, default=0, help="1 : ajoute le cas « image du but = l'image de maintenant (sans main) » : part-il quand même pousser ?"); p.add_argument("--dump", default="", help="fichier .png : les images RÉELLEMENT données au réseau aux 5 premiers regards (image 0, image du but) à côté de la vraie scène"); p.add_argument("--gap", type=float, default=-1.0, help=">= 0 : la main démarre derrière l'objet, à cette distance du contact (unités du monde)"); p.add_argument("--pause", type=int, default=0, help="gestes SANS BOUGER avant chaque nouveau regard (main et objet immobiles quand il regarde)"); p.add_argument("--gif", default="", help="dossier : un GIF par épisode (les --viz_ep premiers, avec l'image du but)"); p.add_argument("--viz", default="", help="fichier image : une planche des premiers épisodes (une ligne par épisode : ce qu'il remplit à chaque fois qu'il regarde, puis tout l'épisode)"); p.add_argument("--viz_ep", type=int, default=4); p.add_argument("--lisse", type=int, default=0, help="> 0 : ajoute le cas « bras LISSÉ » — les 15 positions remplies (un seul bras) sont lissées par une moyenne glissante sur 2 × lisse + 1 positions, en partant de sa main (idée user, 14 déc. : les petits zigzags gênent)"); p.add_argument("--multi", default="", help="ex. 15,12,9,6 : ajoute le cas « moyenne de plusieurs bras » — il remplit son bras avec le but posé à chacune de ces images du film, on prend la MOYENNE LISSÉE des premiers gestes (idée user, 14 déc.)"); p.add_argument("--hmin", type=float, default=0.0); p.add_argument("--hmax", type=float, default=0.0); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); arm = nv + 2 * T + np.arange(T)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    Xa, Ya = [], []                                                   # lecteur de SON sens du bras : latent du bras -> position que son bras lui donne (jeu libre)
    for c0 in range(2):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy(w0["PROP"][i:i + 50, :, :2].reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = ridge(Xa[:cut], Ya[:cut]); t0 = 3 if a.var == "A" else 0; e = a.e
    log(f"JOUER AVEC LE FILM À TROU (imagination du pas {pk['it']}) : variante {a.var}, but posé à l'image {e} du film, {a.n_exec} gestes puis il regarde de nouveau ; lecteur de son sens du bras : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()) * H:.2f} px | {time.time() - t_:.0f}s")

    FED = []
    def fill(env, end, e=e):                                               # -> positions de son bras remplies pour les e - t0 images à venir (unités du monde)
        b = env.batch(env.t - t0); X = b["X"].clone()
        if a.var == "B": X[0, 0] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8))
        if end == "meme": X[0, e] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8))
        elif end: X[0, e] = torch.from_numpy((env.frame(env.g, env.Hp, ang=getattr(env, "g_ang", None) if a.task == "pusht" else None, hand=False) * 255).round().astype(np.uint8))
        if a.dump and end is True and len(FED) < 5: FED.append((X[0, 0].numpy().copy(), X[0, e].numpy().copy(), env.X[env.t].copy(), env.t, float(np.linalg.norm(env.P - env.g)) * H, float(X[0, 1:e].float().abs().max())))
        tok, cmd = to_tok0({**b, "X": X}, st, v, P_, dev); cm = (fr <= t0) | (((md == 0) & (fr == e)) if end else False)
        ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[t0 + 1:e + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    POL = {"hasard": None, "film à trou, image du but": True, "contrôle : film à trou SANS image du but": False}; POL.update({"but = l'image de MAINTENANT (rien à faire)": "meme"} if a.meme else {}); POL.update({"moyenne lissée de plusieurs bras (but aux images %s)" % a.multi: "multi"} if a.multi else {}); POL.update({"bras LISSÉ (moyenne glissante sur %d positions)" % (2 * a.lisse + 1): "lisse"} if a.lisse else {}); DETL = {}; SAME = []; ES = [int(x) for x in a.multi.split(",")] if a.multi else []; MS = []; DETM = {}; RES = {k: [] for k in POL}; TL = {}; DET = {}; PL = {k: [] for k in POL}
    mk = lambda ep: Push0(ep, task=a.task, obj_scale=a.task_scale, dmin=a.dmin, dmax=a.dmax, hd=(a.hmin, a.hmax) if a.hmax > 0 else None, easy=a.easy or None, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + a.steps * (1 + a.pause))
    EPS = []; c_ = 0
    while len(EPS) < a.n_ep and c_ < 5000:
        if a.mur <= 0: EPS.append(c_)
        else:
            e_ = mk(c_); q_ = np.concatenate([e_.P, e_.g])
            if min(q_.min(), 1 - q_.max()) > a.mur: EPS.append(c_)
        c_ += 1
    if a.mur > 0: log(f"   loin des murs (> {a.mur * H:.0f} px) : {len(EPS)} épisodes gardés sur {c_} tirés")
    for ie, ep in enumerate(EPS):
        for nm, end in POL.items():
            env = mk(ep)
            if a.gap >= 0:                                            # main placée DERRIÈRE l'objet (vu du but), à --gap du contact (rayons compris)
                u_ = (env.g - env.P) / (np.linalg.norm(env.g - env.P) + 1e-9); env.Hp = env.place(env.P - u_ * (env.rc + env.Rh + a.gap)); env.PROP[0] = np.concatenate([env.Hp, np.zeros(2, np.float32)]); env.record(0)
            rng = np.random.default_rng(40_000 + ep)
            for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.0 if a.easy else 0.03, 2), -VMAX, VMAX))
            PT = a.task == "pusht"; dpos = lambda: float(np.linalg.norm(env.P - env.g)) * H; ts = env.t; D = [dpos()]; CV = [env.coverage() if PT else 0.0]; plan, k = None, 0; LOGS = []
            for j in range(a.steps):
                if end is None: g = np.clip(rng.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32)
                else:
                    if plan is None or k >= min(a.n_exec, len(plan)):
                        if plan is not None:
                            for _ in range(a.pause): env.step(np.zeros(2, np.float32)); D.append(dpos()); CV.append(env.coverage() if PT else 0.0)   # tout s'immobilise avant qu'il regarde
                        if end == "multi":                            # plusieurs bras (but posé à des images différentes du film), puis la moyenne lissée des premiers gestes
                            pls = [fill(env, True, e_) for e_ in ES]; nm_ = min(len(q) for q in pls); mp = np.mean([q[:nm_] for q in pls], 0); sq = np.concatenate([env.Hp[None], mp, mp[-1:]]); plan, k = ((sq[:-2] + 2 * sq[1:-1] + sq[2:]) / 4).astype(np.float32), 0
                            n4 = min(a.n_exec, nm_); rch = float(env.rc + env.Rh); tch = lambda q: float(np.linalg.norm(q[:n4] - env.P, axis=-1).min()) < rch
                            MS.append((dpos(), float(np.mean([np.linalg.norm(pls[i_][:n4] - pls[j_][:n4], axis=-1).mean() for i_ in range(len(pls)) for j_ in range(i_ + 1, len(pls))])) * H, float(np.mean([tch(q) for q in pls])), float(tch(plan)), float(np.mean([np.linalg.norm(q[n4 - 1] - env.Hp) for q in pls])) * H, float(np.linalg.norm(plan[n4 - 1] - env.Hp)) * H))
                        elif end == "lisse":                          # un seul bras (but à l'image e), lissé : chaque position = moyenne de ses voisines, la main actuelle en tête
                            sq = np.concatenate([env.Hp[None], fill(env, True)]); plan, k = np.stack([sq[max(0, i_ - a.lisse):i_ + a.lisse + 1].mean(0) for i_ in range(1, len(sq))]).astype(np.float32), 0
                        else: plan, k = fill(env, end), 0
                        if end is True:                               # MÊME SCÈNE, DEUX QUESTIONS (idée user, 14 déc.) : le bras rempli avec l'image du but, et celui rempli avec deux images PAREILLES (début = fin = maintenant) — non exécuté
                            pm = fill(env, "meme"); n4 = min(a.n_exec, len(plan)); rch = float(env.rc + env.Rh); tch = lambda q: float(np.linalg.norm(q[:n4] - env.P, axis=-1).min()) < rch
                            SAME.append((dpos(), float(np.linalg.norm(env.Hp - env.P) - rch) * H, float(tch(plan)), float(tch(pm)), float(np.linalg.norm(plan[n4 - 1] - env.Hp)) * H, float(np.linalg.norm(pm[n4 - 1] - env.Hp)) * H, float(np.linalg.norm(plan[:n4] - pm[:n4], axis=-1).mean()) * H, float(np.linalg.norm(pm[-1] - env.P) - rch) * H))
                        og = env.g - env.P; oh = env.P - env.Hp; pd = plan[min(a.n_exec, len(plan)) - 1] - env.Hp; u = lambda q: q / (np.linalg.norm(q) + 1e-9)
                        PL[nm].append((float(np.linalg.norm(plan[-1] - env.Hp)) * H, float(np.linalg.norm(plan[-1] - env.P)) * H, float(np.linalg.norm(env.Hp - env.P)) * H))
                        LOGS.append(dict(j=j, t=env.t, img=env.X[env.t].copy(), hand=env.Hp.copy(), obj=env.P.copy(), plan=plan.copy(), d=dpos(), side=float(u(oh) @ u(og)), toobj=float(u(pd) @ u(oh)), togoal=float(u(pd) @ u(og)), amp=float(np.linalg.norm(pd)) * H, gap=float(np.linalg.norm(oh)) * H, reach=float(env.rc + env.Rh) * H, gimg=env.frame(env.g, env.Hp, ang=getattr(env, "g_ang", None) if a.task == "pusht" else None, hand=False) if j == 0 else None))
                    g = np.clip(plan[k] - env.PROP[env.t, :2], -VMAX, VMAX).astype(np.float32); k += 1     # le geste qui mène son bras là où il l'a rempli
                env.step(g); D.append(dpos()); CV.append(env.coverage() if PT else 0.0)
            D = np.array(D); Pp = env.POS[ts:env.t + 1] * H; mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(env.TOUCH[ts + 1:env.t + 1]).sum(-1) > 0; push = mvs > 0.2
            if end is True and a.gif and ie < a.viz_ep:
                import os; os.makedirs(a.gif, exist_ok=True); save_gif(env, ts, f"{a.gif}/ep{ep}.gif", f"film a trou | ep. {ep} | but {D[0]:.1f} -> {D[-1]:.1f} px (min {D.min():.1f})", max_frames=a.steps + 1, cov=PT)
            for i_, x_ in enumerate(LOGS): x_["dn"] = LOGS[i_ + 1]["d"] if i_ + 1 < len(LOGS) else float(D[-1])   # distance au but au regard SUIVANT (après les gestes exécutés)
            if end == "lisse": DETL.setdefault(ep, (LOGS, None, None, env.g.copy(), D))
            if end == "multi": DETM.setdefault(ep, (LOGS, None, None, env.g.copy(), D))
            if end is True: DET.setdefault(ep, (LOGS, env.HAND[ts:env.t + 1].copy(), env.POS[ts:env.t + 1].copy(), env.g.copy(), D))
            Hm = np.linalg.norm(np.diff(env.HAND[ts:env.t + 1] * H, axis=0), axis=-1); n_ = min(len(Hm), len(mvs), len(tc), len(D) - 1); TL.setdefault(nm, []).append(np.stack([Hm[:n_], mvs[:n_], tc[:n_].astype(np.float32), D[1:n_ + 1], np.array(CV[1:n_ + 1], np.float32)]))   # AU FIL DU TEMPS : main, objet, contact, distance, couverture, geste par geste
            RES[nm].append(dict(cv0=CV[0], cvf=CV[-1], cvm=max(CV), ok=float(max(CV) >= 0.95), d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), any=tc.any(), touch=tc.mean(), path=mvs.sum(), good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan))
        if (ie + 1) % 5 == 0: log(f"   épisode {ie + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    m = lambda nm, k_: float(np.nanmean([r[k_] for r in RES[nm]]))
    log(f"\n=== L'OBJET ARRIVE-T-IL ? ({a.n_ep} épisodes × {a.steps} gestes, test {'« ' + a.easy + ' »' if a.easy else 'ordinaire'}, but à {m('hasard', 'd0'):.1f} px au départ)")
    for nm in POL:
        log(f"   {nm:>42s} : objet rapproché du but de {m(nm, 'fin'):+.1f} px à la fin ({m(nm, 'fin') / m(nm, 'd0'):+.0%} du chemin ; au mieux {m(nm, 'best'):+.1f} px) | épisodes où il se rapproche : {np.mean([r['fin'] > 1 for r in RES[nm]]):.0%}"
            f" | touche l'objet dans {m(nm, 'any'):.0%} des épisodes ({m(nm, 'touch'):.0%} des gestes) | objet déplacé de {m(nm, 'path'):.1f} px | poussées qui rapprochent : {m(nm, 'good'):.0%}")
    log("\n=== COMMENT FINIT CHAQUE ÉPISODE ? (arrivé = objet à moins de 2 px du but)")
    for nm in POL:
        R_ = RES[nm]; fin_ = np.array([r["d0"] - r["fin"] for r in R_]); min_ = np.array([r["d0"] - r["best"] for r in R_]); pa_ = np.array([r["path"] for r in R_])
        log(f"   {nm:>42s} : ARRIVE ET RESTE {np.mean(fin_ < 2):.0%} | arrive puis REPOUSSE plus loin {np.mean((min_ < 2) & (fin_ >= 2)):.0%} | NE POUSSE PAS (objet déplacé de moins de 1 px) {np.mean(pa_ < 1):.0%}"
            f" | pousse sans arriver {np.mean((min_ >= 2) & (pa_ >= 1)):.0%} | à la fin plus loin qu'au départ {np.mean(fin_ > np.array([r['d0'] for r in R_]) + 1):.0%} | distance finale médiane {np.median(fin_):.1f} px")
    if a.steps >= 100:                                                 # question user (14 déc.) : s'arrête-t-il ? reste-t-il immobile vers la fin, comme s'il savait que la fin approche ?
        nb = 10 if a.steps >= 400 else 5; log(f"\n=== AU FIL DU TEMPS ({nb} tranches de l'épisode ; moyenne des {a.n_ep} épisodes) : la main bouge de … px par geste | épisodes où la main est IMMOBILE (< 0,3 px par geste dans la tranche) | gestes au contact | objet déplacé dans la tranche | distance au but" + (" | couverture" if a.task == "pusht" else ""))
        for nm in POL:
            q_ = TL[nm]; n_ = min(x.shape[1] for x in q_); q_ = np.stack([x[:, :n_] for x in q_]); ed = np.linspace(0, n_, nb + 1).astype(int); log(f"   {nm.strip()}")
            for b_ in range(nb):
                z = q_[:, :, ed[b_]:ed[b_ + 1]]; log(f"      gestes {ed[b_]:3d}–{ed[b_ + 1]:3d} : main {z[:, 0].mean():.2f} px par geste | immobile dans {np.mean(z[:, 0].mean(-1) < 0.3):.0%} des épisodes | au contact {z[:, 2].mean():.0%} des gestes | objet déplacé de {z[:, 1].sum(-1).mean():4.1f} px | but à {z[:, 3, -1].mean():4.1f} px" + (f" | couverture {z[:, 4, -1].mean():.0%}" if a.task == "pusht" else ""))
    log("\n=== LES PLANS (tous les regards) : longueur du plan (de la main à la 15e position) | écart entre la fin du plan et l'objet | écart main–objet au moment du regard")
    for nm in POL:
        if PL[nm]: q_ = np.array(PL[nm]); log(f"   {nm:>42s} : plan long de {q_[:, 0].mean():.1f} px | la fin du plan est à {q_[:, 1].mean():.1f} px de l'objet (la main en était à {q_[:, 2].mean():.1f} px) | plans de moins de 2 px : {np.mean(q_[:, 0] < 2):.0%} | {len(q_)} plans")
    if a.task == "pusht":
        log("\n=== PUSH-T (jamais appris ; T de taille × %.1f) : part du T-but couverte par le T" % a.task_scale)
        for nm in POL: log(f"   {nm:>42s} : couverture au départ {m(nm, 'cv0'):.0%} | à la fin {m(nm, 'cvf'):.0%} | au mieux dans l'épisode {m(nm, 'cvm'):.0%} | épisodes ≥ 95 % : {m(nm, 'ok'):.0%}")
    log("\n=== ÉPISODE PAR ÉPISODE (avec l'image du but) : à chaque fois qu'il regarde — distance objet–but | la main est-elle derrière l'objet (+1 = pile derrière, vu du but) | écart main–objet | le bras rempli part-il vers l'objet / dans le sens du but (+1 = oui) | longueur des 4 gestes remplis")
    for ep in sorted(DET)[:max(a.viz_ep, 6)]:
        LG = DET[ep][0]; log(f"   épisode {ep} :"); [log(f"      geste {x['j']:2d} : but à {x['d']:4.1f} px | derrière {x['side']:+.2f} | main–objet {x['gap']:4.1f} px | vers l'objet {x['toobj']:+.2f}, sens du but {x['togoal']:+.2f} | {x['amp']:.1f} px") for x in LG]
        if a.n_exec >= 8: [log(f"      AUTOPSIE geste {x['j']:2d} : main ({x['hand'][0] * H:.1f}, {x['hand'][1] * H:.1f}) | objet ({x['obj'][0] * H:.1f}, {x['obj'][1] * H:.1f}) | but ({DET[ep][3][0] * H:.1f}, {DET[ep][3][1] * H:.1f}) | les {len(x['plan'])} positions remplies : " + " ".join(f"({q[0] * H:.1f},{q[1] * H:.1f})" for q in x['plan'])) for x in LG]
    AL = [x for ep in DET for x in DET[ep][0]]; beh = [x for x in AL if x["side"] > 0.7]; oth = [x for x in AL if x["side"] <= 0.7]
    for nm_, L_ in (("main DERRIÈRE l'objet", beh), ("main ailleurs", oth)):
        if L_: log(f"   {nm_} ({len(L_)} regards) : le bras rempli part vers l'objet {np.mean([x['toobj'] for x in L_]):+.2f}, dans le sens du but {np.mean([x['togoal'] for x in L_]):+.2f}, longueur {np.mean([x['amp'] for x in L_]):.1f} px")
    # PRÈS DU BUT (question user, 14 déc.) : quand l'objet est déjà sur le but, le bras qu'il remplit va-t-il TOUCHER l'objet (objet vu comme un disque) ? et l'objet sort-il vraiment ?
    def touch_(x, n_): q_ = x["plan"][:n_]; return float(np.linalg.norm(q_ - x["obj"], axis=-1).min()) * H < x["reach"]
    log(f"\n=== PRÈS DU BUT : le bras qu'il remplit touche-t-il l'objet ? (tous les regards des {len(DET)} épisodes, avec l'image du but ; « sorti » = l'objet est à plus de 1 px plus loin du but au regard suivant)")
    ALM = [x for ep in DETM for x in DETM[ep][0]]; ALL_ = [x for ep in DETL for x in DETL[ep][0]]
    for nm_, L_ in (("objet SUR le but (< 1,5 px)", [x for x in AL if x["d"] < 1.5]), ("objet près (1,5 à 4 px)", [x for x in AL if 1.5 <= x["d"] < 4]), ("objet loin (> 4 px)", [x for x in AL if x["d"] >= 4])) + ((("MOYENNE de plusieurs bras : SUR le but", [x for x in ALM if x["d"] < 1.5]), ("MOYENNE : près (1,5 à 4 px)", [x for x in ALM if 1.5 <= x["d"] < 4]), ("MOYENNE : loin (> 4 px)", [x for x in ALM if x["d"] >= 4])) if ALM else ()) + ((("bras LISSÉ : SUR le but", [x for x in ALL_ if x["d"] < 1.5]), ("bras LISSÉ : près (1,5 à 4 px)", [x for x in ALL_ if 1.5 <= x["d"] < 4]), ("bras LISSÉ : loin (> 4 px)", [x for x in ALL_ if x["d"] >= 4])) if ALL_ else ()):
        if not L_: log(f"   {nm_} : aucun regard"); continue
        t4 = np.array([touch_(x, a.n_exec) for x in L_]); t15 = np.array([touch_(x, len(x["plan"])) for x in L_]); out = np.array([x["dn"] > x["d"] + 1 for x in L_]); st = np.array([x["amp"] < 1 for x in L_])
        log(f"   {nm_:>28s} : {len(L_)} regards | main à {np.mean([x['gap'] for x in L_]):.1f} px de l'objet (contact à {np.mean([x['reach'] for x in L_]):.1f} px) | les {a.n_exec} gestes remplis : longueur {np.mean([x['amp'] for x in L_]):.1f} px, presque immobiles (< 1 px) {st.mean():.0%}, TOUCHENT l'objet {t4.mean():.0%} | le bras entier (15 positions) touche l'objet {t15.mean():.0%}"
            f" | objet sorti au regard suivant : {out.mean():.0%} (quand les gestes remplis touchent : {out[t4].mean() if t4.any() else float('nan'):.0%} ; quand ils ne touchent pas : {out[~t4].mean() if (~t4).any() else float('nan'):.0%})")
    if a.viz:                                                          # planche : les moments où l'objet était SUR le but — d'abord ceux où il en est sorti juste après, puis ceux où il y est resté
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        nr = [(ep, x) for ep in sorted(DET) for x in DET[ep][0] if x["d"] < 1.5]; sel = [q for q in nr if q[1]["dn"] > q[1]["d"] + 1][:21] + [q for q in nr if q[1]["dn"] <= q[1]["d"] + 1][:14]
        if sel:
            nc = 7; nrw = (len(sel) + nc - 1) // nc; fig, ax = plt.subplots(nrw, nc, figsize=(2.0 * nc, 2.1 * nrw), squeeze=False)
            for A in ax.ravel(): A.set_xticks([]); A.set_yticks([])
            for k_, (ep, x) in enumerate(sel):
                A = ax[k_ // nc, k_ % nc]; g = DET[ep][3]; A.imshow(np.clip(x["img"], 0, 1), interpolation="nearest"); pl = np.concatenate([x["hand"][None], x["plan"]]) * H - 0.5
                A.plot(pl[:, 0], pl[:, 1], "-", color="orange", lw=1.2); A.plot(pl[1:a.n_exec + 1, 0], pl[1:a.n_exec + 1, 1], ".", color="orange", ms=5); A.plot([pl[-1, 0]], [pl[-1, 1]], "x", color="red", ms=5)
                A.plot([g[0] * H - 0.5], [g[1] * H - 0.5], "+", color="lime", ms=9, mew=1.8); A.set_title(f"ép. {ep}, geste {x['j']} : but à {x['d']:.1f} px\nensuite {x['dn']:.1f} px", fontsize=7, color="red" if x["dn"] > x["d"] + 1 else "black"); A.set_xlim(-0.5, H - 0.5); A.set_ylim(H - 0.5, -0.5)
            fig.suptitle("objet SUR le but (< 1,5 px) : orange = le bras qu'il remplit (points = gestes exécutés, croix rouge = fin du bras) ; titre rouge = l'objet est sorti juste après", fontsize=8); fig.tight_layout(); f_ = a.viz.replace(".png", "_but.png"); fig.savefig(f_, dpi=110); log(f"planche près du but : {f_}")
    if SAME:
        q_ = np.array(SAME); log(f"\n=== DEUX IMAGES PAREILLES (même scène, deux questions ; {len(q_)} regards du jeu avec l'image du but) : ses 4 premiers gestes touchent-ils l'objet ? avec l'image du but / avec début = fin = l'image de maintenant | longueur de ces 4 gestes | écart entre les deux bras | où finit le bras « images pareilles » (distance au contact ; < 0 = dans l'objet)")
        for nm_, m_ in (("objet SUR le but (< 1,5 px)", q_[:, 0] < 1.5), ("objet près (1,5 à 4 px)", (q_[:, 0] >= 1.5) & (q_[:, 0] < 4)), ("objet loin (> 4 px)", q_[:, 0] >= 4)):
            for nh_, mh_ in (("main COLLÉE (à moins de 1,5 px du contact)", q_[:, 1] < 1.5), ("main à 1,5–5 px du contact", (q_[:, 1] >= 1.5) & (q_[:, 1] < 5)), ("main plus loin", q_[:, 1] >= 5)):
                z = q_[m_ & mh_]
                if len(z) >= 5: log(f"   {nm_:>28s} | {nh_:>42s} : {len(z):4d} regards | touchent : but {z[:, 2].mean():.0%}, images pareilles {z[:, 3].mean():.0%} | longueur : but {z[:, 4].mean():.1f} px, pareilles {z[:, 5].mean():.1f} px | écart entre les deux bras {z[:, 6].mean():.1f} px | fin du bras « pareilles » à {z[:, 7].mean():+.1f} px du contact (dans l'objet : {np.mean(z[:, 7] < 0):.0%})")
    if MS:                                                             # les bras remplis pour des buts posés à des images différentes se ressemblent-ils ?
        q_ = np.array(MS); log(f"\n=== PLUSIEURS BRAS (but posé aux images {a.multi} du film ; {len(q_)} regards) : écart entre les bras sur les {a.n_exec} premiers gestes | part des bras dont ces gestes touchent l'objet | la moyenne lissée touche-t-elle | longueur des {a.n_exec} gestes (un bras seul / la moyenne lissée)")
        for nm_, m_ in (("objet SUR le but (< 1,5 px)", q_[:, 0] < 1.5), ("objet près (1,5 à 4 px)", (q_[:, 0] >= 1.5) & (q_[:, 0] < 4)), ("objet loin (> 4 px)", q_[:, 0] >= 4)):
            if m_.any(): z = q_[m_]; log(f"   {nm_:>28s} : {len(z)} regards | écart entre les bras {z[:, 1].mean():.2f} px | bras qui touchent {z[:, 2].mean():.0%} (les bras sont tous d'accord dans {np.mean((z[:, 2] == 0) | (z[:, 2] == 1)):.0%} des regards) | la moyenne touche {z[:, 3].mean():.0%} | longueur : un bras {z[:, 4].mean():.1f} px, la moyenne {z[:, 5].mean():.1f} px")
    if a.viz:                                                          # LE PREMIER PLAN de chaque jeu (demande user, 14 déc.) : les 15 positions remplies, posées sur l'image de départ (main, objet) avec le but
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        eps = sorted(DET)[:12]; nc = 4; nrw = (len(eps) + nc - 1) // nc; fig, ax = plt.subplots(nrw, 2 * nc, figsize=(2.7 * 2 * nc, 2.9 * nrw), squeeze=False)
        for A in ax.ravel(): A.set_xticks([]); A.set_yticks([])
        for k_, ep in enumerate(eps):
            x = DET[ep][0][0]; g = DET[ep][3]; A = ax[k_ // nc, 2 * (k_ % nc)]; B = ax[k_ // nc, 2 * (k_ % nc) + 1]; A.imshow(np.clip(x["img"], 0, 1), interpolation="nearest"); pl = x["plan"] * H - 0.5; hd = x["hand"] * H - 0.5
            A.plot(np.r_[hd[0], pl[:, 0]], np.r_[hd[1], pl[:, 1]], "-", color="orange", lw=1); A.scatter(pl[:, 0], pl[:, 1], c=np.arange(len(pl)), cmap="autumn_r", s=22, edgecolors="k", linewidths=0.4, zorder=3)
            for i_ in (0, 3, 7, 11, len(pl) - 1): A.annotate(str(i_ + 1), pl[i_], xytext=(3, -3), textcoords="offset points", fontsize=6, color="white")
            A.plot([g[0] * H - 0.5], [g[1] * H - 0.5], "+", color="lime", ms=11, mew=2); A.set_title(f"ép. {ep} : départ, but à {x['d']:.1f} px\nses {len(pl)} positions remplies (1 = 1er geste)", fontsize=7); A.set_xlim(-0.5, H - 0.5); A.set_ylim(H - 0.5, -0.5)
            B.imshow(np.clip(x["gimg"], 0, 1), interpolation="nearest"); B.plot(pl[:, 0], pl[:, 1], "-", color="orange", lw=0.8, alpha=0.7); B.plot([pl[-1, 0]], [pl[-1, 1]], "x", color="red", ms=6); B.set_title("l'image du but qu'on lui donne\n(croix rouge = fin de son bras)", fontsize=7); B.set_xlim(-0.5, H - 0.5); B.set_ylim(H - 0.5, -0.5)
        fig.suptitle("LE PREMIER PLAN de chaque jeu : jaune → rouge = positions 1 à %d de son bras ; + vert = le but" % (e - t0), fontsize=9); fig.tight_layout(); f_ = a.viz.replace(".png", "_plan1.png"); fig.savefig(f_, dpi=120); log(f"planche du premier plan : {f_}")
    if a.dump and FED:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, len(FED), figsize=(2.4 * len(FED), 7.6), squeeze=False)
        for j, (x0, xe, xr, t_, d_, mx) in enumerate(FED):
            for r, (im, ti_) in enumerate(((xr, f"regard {j} (t={t_}) : la vraie scene\nobjet a {d_:.1f} px du but"), (x0, "image 0 DONNEE\n(sans main)"), (xe, f"image 15 DONNEE (le but)\nimages 1-14 : max {mx:.0f}"))):
                ax[r, j].imshow(np.clip(im.astype(np.float32) / (255 if im.max() > 1.5 else 1), 0, 1)); ax[r, j].set_title(ti_, fontsize=7); ax[r, j].axis("off")
        fig.tight_layout(); fig.savefig(a.dump, dpi=80); log(f"images données : {a.dump}")
    if a.viz:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        eps = sorted(DET)[:a.viz_ep]; nc = 7; fig, ax = plt.subplots(len(eps), nc, figsize=(2.0 * nc, 2.05 * len(eps)), squeeze=False)
        for r_, ep in enumerate(eps):
            LG, HH, PP, g, D = DET[ep]
            for c_ in range(nc):
                A = ax[r_, c_]; A.set_xticks([]); A.set_yticks([])
                if c_ < nc - 1 and c_ < len(LG):
                    x = LG[c_]; A.imshow(np.clip(x["img"], 0, 1), interpolation="nearest"); pl = np.concatenate([x["hand"][None], x["plan"]]) * H - 0.5; A.plot(pl[:, 0], pl[:, 1], "-", color="orange", lw=1.2); A.plot(pl[1:a.n_exec + 1, 0], pl[1:a.n_exec + 1, 1], ".", color="orange", ms=4)
                    A.plot([g[0] * H - 0.5], [g[1] * H - 0.5], "+", color="lime", ms=9, mew=1.8); A.set_title(f"ép. {ep}, geste {x['j']} : but à {x['d']:.1f} px", fontsize=7)
                elif c_ == nc - 1:
                    A.imshow(np.clip(LG[0]["img"], 0, 1) * 0.5, interpolation="nearest"); A.plot(HH[:, 0] * H - 0.5, HH[:, 1] * H - 0.5, "-", color="yellow", lw=1); A.plot(PP[:, 0] * H - 0.5, PP[:, 1] * H - 0.5, "-", color="cyan", lw=1.5)
                    A.plot([g[0] * H - 0.5], [g[1] * H - 0.5], "+", color="lime", ms=9, mew=1.8); A.set_title(f"tout l'épisode : {D[0]:.1f} -> {D[-1]:.1f} px (min {D.min():.1f})", fontsize=7)
                A.set_xlim(-0.5, H - 0.5); A.set_ylim(H - 0.5, -0.5)
        fig.suptitle("orange = le bras qu'il remplit (points = les 4 gestes exécutés) ; + vert = le but ; dernière colonne : jaune = sa main, cyan = l'objet", fontsize=8); fig.tight_layout(); fig.savefig(a.viz, dpi=110); log(f"planche : {a.viz}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
