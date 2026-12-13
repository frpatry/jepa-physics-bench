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
from av_plan0 import Push0, VMAX
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=20); p.add_argument("--steps", type=int, default=48)
    p.add_argument("--var", default="A", help="A : début = 4 images vécues avec sa main ; B : début = 1 image sans sa main + ses sens"); p.add_argument("--e", type=int, default=15, help="image du film où l'on pose le but")
    p.add_argument("--n_exec", type=int, default=4, help="gestes exécutés avant de regarder et remplir de nouveau"); p.add_argument("--easy", default=""); p.add_argument("--dmin", type=float, default=0.12); p.add_argument("--dmax", type=float, default=0.22)
    p.add_argument("--hmin", type=float, default=0.0); p.add_argument("--hmax", type=float, default=0.0); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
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

    def fill(env, end):                                               # -> positions de son bras remplies pour les e - t0 images à venir (unités du monde)
        b = env.batch(env.t - t0); X = b["X"].clone()
        if a.var == "B": X[0, 0] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8))
        if end: X[0, e] = torch.from_numpy((env.frame(env.g, env.Hp, hand=False) * 255).round().astype(np.uint8))
        tok, cmd = to_tok0({**b, "X": X}, st, v, P_, dev); cm = (fr <= t0) | (((md == 0) & (fr == e)) if end else False)
        ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[t0 + 1:e + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    POL = {"hasard": None, "film à trou, image du but": True, "contrôle : film à trou SANS image du but": False}; RES = {k: [] for k in POL}
    for ep in range(a.n_ep):
        for nm, end in POL.items():
            env = Push0(ep, task="objet", dmin=a.dmin, dmax=a.dmax, hd=(a.hmin, a.hmax) if a.hmax > 0 else None, easy=a.easy or None, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + a.steps)
            rng = np.random.default_rng(40_000 + ep)
            for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.0 if a.easy else 0.03, 2), -VMAX, VMAX))
            ts = env.t; D = [env.dist() * H]; plan, k = None, 0
            for j in range(a.steps):
                if end is None: g = np.clip(rng.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32)
                else:
                    if plan is None or k >= min(a.n_exec, len(plan)): plan, k = fill(env, end), 0
                    g = np.clip(plan[k] - env.PROP[env.t, :2], -VMAX, VMAX).astype(np.float32); k += 1     # le geste qui mène son bras là où il l'a rempli
                env.step(g); D.append(env.dist() * H)
            D = np.array(D); Pp = env.POS[ts:env.t + 1] * H; mvs = np.linalg.norm(np.diff(Pp, axis=0), axis=-1); tc = np.abs(env.TOUCH[ts + 1:env.t + 1]).sum(-1) > 0; push = mvs > 0.2
            RES[nm].append(dict(d0=D[0], fin=D[0] - D[-1], best=D[0] - D.min(), any=tc.any(), touch=tc.mean(), path=mvs.sum(), good=float((np.diff(D)[push] < 0).mean()) if push.any() else np.nan))
        if (ep + 1) % 5 == 0: log(f"   épisode {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    m = lambda nm, k_: float(np.nanmean([r[k_] for r in RES[nm]]))
    log(f"\n=== L'OBJET ARRIVE-T-IL ? ({a.n_ep} épisodes × {a.steps} gestes, test {'« ' + a.easy + ' »' if a.easy else 'ordinaire'}, but à {m('hasard', 'd0'):.1f} px au départ)")
    for nm in POL:
        log(f"   {nm:>42s} : objet rapproché du but de {m(nm, 'fin'):+.1f} px à la fin ({m(nm, 'fin') / m(nm, 'd0'):+.0%} du chemin ; au mieux {m(nm, 'best'):+.1f} px) | épisodes où il se rapproche : {np.mean([r['fin'] > 1 for r in RES[nm]]):.0%}"
            f" | touche l'objet dans {m(nm, 'any'):.0%} des épisodes ({m(nm, 'touch'):.0%} des gestes) | objet déplacé de {m(nm, 'path'):.1f} px | poussées qui rapprochent : {m(nm, 'good'):.0%}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
