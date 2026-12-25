"""
COMPTAGE D'ESSAIS RÉPARÉS (25 déc. 2026, après la relecture du run trou_soi). AUCUN entraînement : on compte seulement quels films ses essais produiraient.
Défauts du run trou_soi : (1) le but venait d'un jeu libre parti de SA main -> toujours atteignable en poussant tout droit ; (2) le tremblement est rattrapé
au geste suivant -> il n'explore qu'autour de son plan. Essai réparé : but INDÉPENDANT de sa main (objet à déplacer dans une direction quelconque) ; avant
d'essayer, un GRAND GESTE AU HASARD (k gestes vers un point tiré près de lui), puis il remplit son bras (15 − k gestes) et exécute. Rien n'est trié.
Sur les MÊMES scènes, trois façons de produire un film de 15 gestes :
   babillage      : des grands gestes au hasard pendant tout le film
   essai direct   : il remplit son bras tout de suite (comme trou_soi, mais but indépendant de sa main)
   essai réparé   : grand geste au hasard, puis il remplit et exécute
On compte les films « DE PLACEMENT » : l'objet a bougé de plus de 2 px dans une direction à plus de 60° de la ligne main -> objet du départ
(la main a donc dû changer de côté), en séparant ceux où l'objet va VERS le but.
  python av_essais_compte.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_soi_50000.pt --n_ep 300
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
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=300)
    p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; E = T - 1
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
    log(f"COMPTAGE D'ESSAIS RÉPARÉS (imagination du pas {pk['it']}) : {a.n_ep} scènes, films de {E} gestes ; lecteur de son sens du bras : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()) * H:.2f} px | {time.time() - t_:.0f}s")

    def fill(env, gimg, e):                                           # il remplit son bras sur e gestes (variante B : image de maintenant sans sa main + ses sens, image de fin sans main)
        b = env.batch(env.t); X = b["X"].clone(); X[0, 0] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8)); X[0, e] = torch.from_numpy((gimg * 255).round().astype(np.uint8))
        tok, cmd = to_tok0({**b, "X": X}, st, v, P_, dev); cm = (fr <= 0) | ((md == 0) & (fr == e))
        ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[1:e + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    def hasard(env, r, n):                                            # n grands gestes au hasard : vers un point tiré près de lui, vitesse tirée, nouveau point tous les 2 à 8 gestes
        left = 0
        for _ in range(n):
            if left <= 0: cible = env.Hp + r.normal(0, 0.2, 2); vit = float(np.exp(r.uniform(np.log(0.03), np.log(0.1)))); left = int(r.integers(2, 9))
            dd = cible - env.Hp; env.step(np.clip(dd / (np.linalg.norm(dd) + 1e-9) * min(vit, float(np.linalg.norm(dd))), -VMAX, VMAX).astype(np.float32)); left -= 1

    R = {"babillage": [], "essai direct": [], "essai réparé": []}; n_ok = 0; ep = 0; kw = dict(damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=3 * T + 2, dmin=3 / 32, dmax=8 / 32)
    while n_ok < a.n_ep and ep < 20 * a.n_ep:
        ep += 1; e0 = Push0(ep, **kw); q_ = np.concatenate([e0.P, e0.g])
        if min(q_.min(), 1 - q_.max()) < 0.2: continue                 # loin des murs
        n_ok += 1
        for nm in R:
            env = Push0(ep, **kw)
            for _ in range(T - 1): env.step(np.zeros(2, np.float32))
            P0, H0 = env.P.copy(), env.Hp.copy(); r = np.random.default_rng(90_000 + ep); gimg = env.frame(env.g, env.Hp, hand=False); k = int(r.integers(2, 9)); Pk = P0
            if nm == "babillage": hasard(env, r, E)
            else:
                if nm == "essai réparé": hasard(env, r, k); Pk = env.P.copy()
                else: k = 0
                plan = fill(env, gimg, E - k)
                for j in range(E - k): env.step(np.clip(plan[j] - env.PROP[env.t, :2], -VMAX, VMAX).astype(np.float32))
            mv = (env.P - P0) * H; u0 = (P0 - H0) / (np.linalg.norm(P0 - H0) + 1e-9); og = (env.g - P0) * H; dep = float(np.linalg.norm(mv))
            R[nm].append(dict(dep=dep, c0=float(mv @ u0 / (dep + 1e-9)), cg=float(mv @ og / (dep * np.linalg.norm(og) + 1e-9)), d0=float(np.linalg.norm(og)), dfin=float(np.linalg.norm(env.P - env.g)) * H,
                              avant=float(np.linalg.norm(Pk - P0)) * H, cbut=float(og @ u0 / (np.linalg.norm(og) + 1e-9))))
    g0 = R["babillage"]; cb = np.array([x["cbut"] for x in g0])
    log(f"\n{n_ok} scènes | but à {np.mean([x['d0'] for x in g0]):.1f} px ; but à plus de 60° de la ligne main -> objet (il FAUDRAIT se placer) : {np.mean(cb < 0.5):.0%} des scènes | {time.time() - t_:.0f}s")
    for nm, S in R.items():
        f = lambda k_: np.array([x[k_] for x in S], float); b2 = f("dep") > 2; pl = b2 & (f("c0") < 0.5); vb = f("cg") > 0.707; faut = cb < 0.5
        log(f"   {nm:>13s} : objet bougé de plus de 2 px {b2.mean():.0%} | film DE PLACEMENT (bougé à plus de 60° de son côté de départ) {pl.mean():.0%} | de placement ET vers le but (à moins de 45°) {(pl & vb).mean():.0%}"
            f" | objet rapproché de {(f('d0') - f('dfin')).mean():+.1f} px, finit à moins de 2 px {np.mean(f('dfin') < 2):.0%} | là où il faudrait se placer : rapproché de {(f('d0') - f('dfin'))[faut].mean():+.1f} px, à moins de 2 px {np.mean(f('dfin')[faut] < 2):.0%}"
            + (f" | objet déjà bougé de plus de 1 px par le grand geste : {np.mean(f('avant') > 1):.0%}" if nm == "essai réparé" else ""))
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
