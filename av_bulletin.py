"""
BULLETIN DES GESTES (25 déc. 2026, user : « analyser ce qu'il a appris ; un bébé apprend tranquillement à utiliser ses gestes »).
Le même modèle, marche par marche, dans le monde jouable (1 objet, physique de ses films). À chaque épreuve : première image (sans sa main) + ses sens,
image de fin (sans main), il remplit son bras UNE fois et exécute --e gestes. Repères sur les MÊMES scènes : gestes au hasard, lui SANS image de fin.
  1. S'ABSTENIR   : image de fin = image de maintenant (rien à faire), main loin / près / collée à l'objet -> déplace-t-il l'objet ?
  2. ATTEINDRE    : objet à déplacer de 5 px, main LOIN -> arrive-t-il au contact ? du bon côté ?
  3. POUSSER      : main derrière, près -> l'objet bouge-t-il, et vers le but ?
  4. DOSER        : main derrière, but à 1, 2, 3, 5, 8 px -> de combien le déplace-t-il ?
  5. VISER        : même épreuve que 3, objet à combien de px du but à la fin ?
  6. CONTOURNER   : main sur le côté / devant l'objet -> rapproche-t-il l'objet ?
Pas de plafond ici (il n'y a pas de « vrais gestes » pour un but fabriqué) : le plafond du dosage est dans av_trou_vecu.py.
  python av_bulletin.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_pause.pt --n_ep 150
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume import ridge
from av_plan0 import Push0, VMAX
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=150)
    p.add_argument("--e", type=int, default=15); p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; e = a.e
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); arm = nv + 2 * T + np.arange(T)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    Xa, Ya = [], []
    for c0 in range(2):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy(w0["PROP"][i:i + 50, :, :2].reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = ridge(Xa[:cut], Ya[:cut])
    log(f"BULLETIN DES GESTES (imagination du pas {pk['it']}) : {a.n_ep} scènes par épreuve, un remplissage puis {e} gestes ; lecteur de son sens du bras : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()) * H:.2f} px | {time.time() - t_:.0f}s")

    def fill(env, gimg):
        b = env.batch(env.t); X = b["X"].clone(); X[0, 0] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8))
        if gimg is not None: X[0, e] = torch.from_numpy((gimg * 255).round().astype(np.uint8))
        tok, cmd = to_tok0({**b, "X": X}, st, v, P_, dev); cm = (fr <= 0) | (((md == 0) & (fr == e)) if gimg is not None else False)
        ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[1:e + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    def epreuve(titre, meme=False, **kw):                             # kw : réglages de la scène (dmin, dmax, hd, easy) + colle (main posée au contact, derrière)
        colle = kw.pop("colle", False); R = {"hasard": [], "SANS image de fin": [], "avec l'image de fin": []}; n_ok = 0; ep = 0
        while n_ok < a.n_ep and ep < 20 * a.n_ep:
            ep += 1; e0 = Push0(ep, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + e + 2, **kw); q_ = np.concatenate([e0.P, e0.g])
            if min(q_.min(), 1 - q_.max()) < 0.2: continue             # loin des murs
            n_ok += 1
            for nm in R:
                env = Push0(ep, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + e + 2, **kw)
                if colle:
                    u_ = (env.g - env.P) / (np.linalg.norm(env.g - env.P) + 1e-9); env.Hp = env.place(env.P - u_ * (env.rc + env.Rh + 0.005)); env.PROP[0] = np.concatenate([env.Hp, np.zeros(2, np.float32)]); env.record(0)
                for _ in range(T - 1): env.step(np.zeros(2, np.float32))
                P0, H0 = env.P.copy(), env.Hp.copy(); rg = np.random.default_rng(80_000 + ep); t1 = env.t; rch = float(env.rc + env.Rh)
                if nm == "hasard": plan = None
                else: plan = fill(env, None if nm.startswith("SANS") else (env.XN[env.t] if meme else env.frame(env.g, env.Hp, hand=False)))
                cote = np.nan; dmin_ = float(np.linalg.norm(env.Hp - env.P)) - rch
                for k in range(e):
                    g = np.clip(rg.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32) if plan is None else np.clip(plan[k] - env.PROP[env.t, :2], -VMAX, VMAX).astype(np.float32)
                    env.step(g); dd = float(np.linalg.norm(env.Hp - env.P)) - rch; dmin_ = min(dmin_, dd)
                    if np.isnan(cote) and (np.abs(env.TOUCH[env.t]).sum() > 0 or dd < 0.01):
                        u1 = (env.P - env.Hp) / (np.linalg.norm(env.P - env.Hp) + 1e-9); u2 = (env.g - P0) / (np.linalg.norm(env.g - P0) + 1e-9); cote = float(u1 @ u2)
                mv = env.P - P0; og = env.g - P0; dep = float(np.linalg.norm(mv)) * H
                R[nm].append(dict(dep=dep, touche=float(np.abs(env.TOUCH[t1 + 1:env.t + 1]).sum() > 0), cote=cote, cos=float(mv @ og / (np.linalg.norm(mv) * np.linalg.norm(og) + 1e-9)) if dep > 0.5 else np.nan,
                                  d0=float(np.linalg.norm(og)) * H, dfin=float(np.linalg.norm(env.P - env.g)) * H, main=float(np.linalg.norm(env.Hp - H0)) * H, ecart0=(float(np.linalg.norm(H0 - P0)) - rch) * H, pres=dmin_ * H))
        g0 = R["hasard"]; log(f"\n--- {titre} | {n_ok} scènes | but à {np.mean([r['d0'] for r in g0]):.1f} px, main à {np.mean([r['ecart0'] for r in g0]):.1f} px du contact au départ")
        for nm, S in R.items():
            f = lambda k_: np.array([r[k_] for r in S], float)
            if meme: log(f"   {nm:>20s} : objet déplacé À TORT de plus de 1 px : {np.mean(f('dep') > 1):.0%} (en moyenne {f('dep').mean():.1f} px) | touche l'objet : {f('touche').mean():.0%} | sa main parcourt {f('main').mean():.1f} px")
            else: log(f"   {nm:>20s} : TOUCHE l'objet {f('touche').mean():.0%} (du bon côté : {np.nanmean(f('cote') > 0.5) if np.isfinite(f('cote')).any() else float('nan'):.0%} des contacts) | objet BOUGÉ de plus de 1 px : {np.mean(f('dep') > 1):.0%}, déplacé de {f('dep').mean():.1f} px"
                          f" | VERS le but (à moins de 45°) : {np.nanmean(f('cos')[np.isfinite(f('cos'))] > 0.707) if np.isfinite(f('cos')).any() else float('nan'):.0%} des objets bougés | rapproché de {(f('d0') - f('dfin')).mean():+.1f} px | à la fin à {f('dfin').mean():.1f} px du but (moins de 1 px : {np.mean(f('dfin') < 1):.0%}, de 2 px : {np.mean(f('dfin') < 2):.0%})")
        log(f"      | {time.time() - t_:.0f}s")

    log("\n=== 1. S'ABSTENIR : l'image de fin est l'image de maintenant (rien à faire)")
    epreuve("main LOIN de l'objet", meme=True, hd=(0.25 + 0.2, 0.45 + 0.2))
    epreuve("main PRÈS de l'objet", meme=True)
    epreuve("main COLLÉE à l'objet", meme=True, colle=True)
    log("\n=== 2. ATTEINDRE : objet à déplacer de 5 px, main LOIN (elle doit d'abord venir jusqu'à lui)")
    epreuve("main loin, n'importe où autour", dmin=5 / 32, dmax=5 / 32, hd=(0.25 + 0.2, 0.45 + 0.2))
    log("\n=== 3 et 5. POUSSER puis VISER : main DERRIÈRE l'objet, près ; but à 5 px")
    epreuve("main derrière, près", dmin=5 / 32, dmax=5 / 32, easy="derriere")
    log("\n=== 4. DOSER : main derrière, près ; but de plus en plus loin")
    for dpx in (1, 2, 3, 8): epreuve(f"but à {dpx} px", dmin=dpx / 32, dmax=dpx / 32, easy="derriere")
    log("\n=== 6. CONTOURNER : la main n'est pas du bon côté ; but à 5 px")
    epreuve("main sur le CÔTÉ", dmin=5 / 32, dmax=5 / 32, easy="cote")
    epreuve("main DEVANT (entre l'objet et le but)", dmin=5 / 32, dmax=5 / 32, easy="devant")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
