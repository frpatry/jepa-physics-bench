"""
REFAIT-IL CE QU'IL A VÉCU ? (25 déc. 2026, idée user : « au lieu de lui montrer Push-T, on lui montre une scène qu'il a déjà vue : reproduit-il ce
qu'il a vécu ou agit-il au hasard ? »)
Pour chaque épisode : une scène du monde jouable (même physique que ses films, 1 objet, main près de l'objet). Un FILM VÉCU de --e images est d'abord
joué avec des gestes de babillage (la main va vers un point tiré près de l'objet, à une vitesse tirée, puis vers un autre : parfois elle pousse,
parfois non — ce n'est PAS la fabrique exacte de ses films, c'est du jeu libre dans le même monde). On repart ensuite du MÊME départ, on lui donne
la vraie première image et la VRAIE dernière image du film vécu (sans main, comme à l'entraînement), il remplit son bras UNE fois et exécute.
VERDICT = l'objet finit-il là où il finissait dans le film vécu ? Repères : ne rien faire, gestes au hasard, lui SANS image de fin, et les vrais
gestes rejoués (doit donner 0 : vérifie que le monde est bien rejoué à l'identique).
  python av_trou_vecu.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_pause_40000.pt --n_ep 300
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
    p.add_argument("--e", type=int, default=15, help="longueur du film vécu (l'image de fin est posée à l'image e)"); p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; e = a.e
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); arm = nv + 2 * T + np.arange(T)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    Xa, Ya = [], []                                                   # lecteur de SON sens du bras (comme av_trou_play)
    for c0 in range(2):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy(w0["PROP"][i:i + 50, :, :2].reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = ridge(Xa[:cut], Ya[:cut])
    log(f"REFAIT-IL CE QU'IL A VÉCU ? (imagination du pas {pk['it']}) film vécu de {e} images, {a.n_ep} épisodes ; lecteur de son sens du bras : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()) * H:.2f} px | {time.time() - t_:.0f}s")

    def fill(env, gimg):                                              # variante B : 1 image sans sa main + ses sens ; image de fin = gimg (ou rien)
        b = env.batch(env.t); X = b["X"].clone(); X[0, 0] = torch.from_numpy((env.XN[env.t] * 255).round().astype(np.uint8))
        if gimg is not None: X[0, e] = torch.from_numpy((gimg * 255).round().astype(np.uint8))
        tok, cmd = to_tok0({**b, "X": X}, st, v, P_, dev); cm = (fr <= 0) | (((md == 0) & (fr == e)) if gimg is not None else False)
        ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[1:e + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    mk = lambda ep: Push0(ep, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + e + 2)
    def depart(ep):                                                   # même départ pour toutes les façons de jouer
        env = mk(ep); rng = np.random.default_rng(40_000 + ep)
        for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        return env
    def babille(env, ep):                                             # gestes de jeu libre : vers un point tiré près de l'objet, vitesse tirée, durée tirée
        r = np.random.default_rng(60_000 + ep); G = []; left = 0
        for _ in range(e):
            if left <= 0:
                cible = env.P + r.normal(0, 0.12, 2); vit = float(np.exp(r.uniform(np.log(0.008), np.log(0.07)))); left = int(r.integers(2, 9)); arret = r.random() < 0.15
            dd = cible - env.Hp; g = np.zeros(2) if arret else dd / (np.linalg.norm(dd) + 1e-9) * min(vit, float(np.linalg.norm(dd)))
            g = np.clip(g + r.normal(0, 0.004, 2), -VMAX, VMAX).astype(np.float32); G.append(g); env.step(g); left -= 1
        return G

    R = []
    for ie in range(a.n_ep):
        ref = depart(ie); P0, H0 = ref.P.copy(), ref.Hp.copy(); G = babille(ref, ie); Pf = ref.P.copy(); Hf = ref.Hp.copy()
        gimg = ref.frame(ref.P, ref.Hp, ang=ref.ang, hand=False); dref = float(np.linalg.norm(Pf - P0)) * H; touche = bool((np.abs(ref.TOUCH[T:ref.t + 1]).sum(-1) > 0).any())
        row = dict(dref=dref, touche=touche, main=float(np.linalg.norm(Hf - H0)) * H)
        for nm in ("vrais gestes rejoués", "hasard", "avec la VRAIE image de fin", "SANS image de fin"):
            env = depart(ie); rg = np.random.default_rng(80_000 + ie)
            if nm == "vrais gestes rejoués": gs = G
            elif nm == "hasard": gs = [np.clip(rg.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32) for _ in range(e)]
            else: plan = fill(env, gimg if nm.startswith("avec") else None); gs = None
            for k in range(e):
                g = gs[k] if gs is not None else np.clip(plan[k] - env.PROP[env.t, :2], -VMAX, VMAX).astype(np.float32)
                env.step(g)
            mv = env.P - P0; mr = Pf - P0
            row[nm] = dict(err=float(np.linalg.norm(env.P - Pf)) * H, dep=float(np.linalg.norm(mv)) * H, cos=float(mv @ mr / (np.linalg.norm(mv) * np.linalg.norm(mr) + 1e-9)) if min(np.linalg.norm(mv), np.linalg.norm(mr)) * H > 0.5 else np.nan,
                           errmain=float(np.linalg.norm(env.Hp - Hf)) * H, plan=(float(np.linalg.norm(np.diff(np.concatenate([H0[None], plan]), axis=0), axis=-1).sum()) * H if gs is None else np.nan))
        R.append(row)
        if (ie + 1) % 25 == 0: log(f"   épisode {ie + 1}/{a.n_ep} | {time.time() - t_:.0f}s")

    dref = np.array([r["dref"] for r in R]); log(f"\n=== FILMS VÉCUS : objet déplacé de {np.median(dref):.1f} px (médiane) ; pas bougé (< 0,5 px) {np.mean(dref < 0.5):.0%} ; contact senti {np.mean([r['touche'] for r in R]):.0%} ; trajet main début-fin {np.median([r['main'] for r in R]):.1f} px")
    for lo, hi, t in ((-1, 0.5, "objet PAS BOUGÉ dans le film vécu (< 0,5 px)"), (0.5, 2, "poussé de 0,5 à 2 px"), (2, 5, "poussé de 2 à 5 px"), (5, 99, "poussé de plus de 5 px"), (0.5, 99, "TOUS les films avec poussée (> 0,5 px)")):
        S = [r for r in R if lo <= r["dref"] < hi]
        if len(S) < 5: log(f"\n--- {t} : {len(S)} films (trop peu)"); continue
        log(f"\n--- {t} : {len(S)} films | vrai déplacement {np.mean([r['dref'] for r in S]):.1f} px | repère « ne rien faire » : objet à {np.mean([r['dref'] for r in S]):.1f} px de sa vraie fin")
        for nm in ("vrais gestes rejoués", "hasard", "SANS image de fin", "avec la VRAIE image de fin"):
            g = lambda k_: np.array([r[nm][k_] for r in S], float)
            log(f"   {nm:>28s} : objet à {g('err').mean():.1f} px de sa vraie fin (médiane {np.median(g('err')):.1f}) | à moins de 1 px : {np.mean(g('err') < 1):.0%}, de 2 px : {np.mean(g('err') < 2):.0%} | il l'a déplacé de {g('dep').mean():.1f} px (plus de 1 px : {np.mean(g('dep') > 1):.0%})"
                f" | direction {np.nanmean(g('cos')):+.2f} | part du vrai déplacement {np.mean(g('dep')) / max(np.mean([r['dref'] for r in S]), 1e-6):.0%} | main à {g('errmain').mean():.1f} px de sa vraie fin" + (f" | longueur du bras rempli {np.nanmean(g('plan')):.1f} px" if nm.endswith("fin") else ""))
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
