"""
LE FILM À TROU (13 déc. 2026, idée user) — « il a appris sur des films : montrons-lui un film dont le début = maintenant et la dernière image = le but,
et qu'il REMPLISSE le milieu (images, bras, sensations) ; les gestes se lisent dans le bras qu'il remplit ».
Première étape, SANS rien réentraîner : le bébé actuel sait-il déjà le faire un peu ? Films de JEU LIBRE vraiment vécus (jamais vus), on cache le milieu.
  début montré  = images 0..3 avec tous ses sens (vue, ouïe, toucher, bras) et ses gestes ;
  à deviner     = son BRAS aux images 4..15 (cible = latent de son œil-cible) ;
  quatre façons : A gestes connus, fin cachée (ce qu'il a appris : repère haut)      B gestes inconnus (mis à zéro), fin cachée (repère bas)
                  C gestes inconnus, IMAGE DE FIN montrée (l'idée)                   D comme C + son bras de fin montré (pour séparer « lire la main dans l'image » de « remplir »)
INSTRUMENT (mesure seulement) : sonde linéaire latent du bras -> position de la main (px), apprise sur les vrais latents d'autres films.
Repères sans modèle : recopier la main de l'image 3 ; ligne droite de la main de l'image 3 à la VRAIE main de fin.
⚠ il n'a jamais connu cette devinette (masques d'entraînement : tubes, blocs, futur avec gestes, un sens entier) ni des gestes « inconnus » : un échec ici dit « à apprendre », pas « impossible ».
  python av_trou.py --ckpt .../bebe5loc_0e_70k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume import ridge


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--lots", type=int, default=8); p.add_argument("--t0", type=int, default=3); p.add_argument("--pred", default="", help="imagination réentraînée (av_trou_train.py) : gestes inconnus = signal appris, et non gestes nuls"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pred = baby.pred
    if a.pred:
        from av_trou_train import wrap; pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval(); log(f"imagination réentraînée au pas {pk['it']} (gestes inconnus = signal appris)")
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); N = len(md); t0 = a.t0
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    log(f"FILM À TROU : début montré = images 0..{t0} (tous ses sens), à deviner = son bras aux images {t0 + 1}..{T - 1} ; {a.lots} lots de 250 films de jeu libre (moitié pour la sonde, moitié pour la mesure) ; prédicteur causal : {bool(cfg.get('causal', 0))}")
    arm = nv + 2 * T + np.arange(T); base = fr <= t0; fin_img = (md == 0) & (fr == T - 1); fin_arm = (md == 3) & (fr == T - 1)
    tgt_m = np.zeros(N, bool); tgt_m[arm[t0 + 1:]] = True
    CON = {"A gestes connus, fin cachée (repère haut)": (base, True), "B gestes inconnus, fin cachée (repère bas)": (base, False), "C gestes inconnus, IMAGE DE FIN montrée (l'idée)": (base | fin_img, False),
           "D comme C + son bras de fin montré": (base | fin_img | fin_arm, False), "E gestes connus + image de fin": (base | fin_img, True)}
    Xs, Ys, PR, HD, MV = [], [], {k: [] for k in CON}, [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=333_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0])); hand = w0["HAND"] * H; test = c0 >= a.lots // 2
        for i in range(0, 250, 50):
            tok, cmd = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,))
            if not test: Xs.append(z[:, arm].flatten(0, 1).cpu()); Ys.append(torch.from_numpy(hand[i:i + 50].reshape(-1, 2)).float()); continue
            cm0 = cmd.clone(); cm0[:, t0 + 1:] = 0
            if a.pred: cm0 = torch.cat([cm0, torch.zeros_like(cmd[..., :1])], -1); cm0[:, t0 + 1:, 2] = 1
            for nm, (cmk, known) in CON.items():
                tm = tgt_m & ~cmk; ci = torch.from_numpy(np.where(cmk)[0]).to(dev).expand(B, -1); ti = torch.from_numpy(np.where(tm)[0]).to(dev).expand(B, -1)
                pr = pred(baby.context(_gather(tok, ci), ci), ti, cmd if known else cm0, ci).float(); full = torch.full((B, T, d), float("nan")); full[:, np.where(tm)[0] - arm[0]] = pr.cpu(); PR[nm].append(full)
        if test: HD.append(hand); MV.append(np.abs(w0["TOUCH"]).sum(-1) > 0)
        log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    Xs, Ys = torch.cat(Xs), torch.cat(Ys); cut = len(Xs) * 4 // 5; f = ridge(Xs[:cut], Ys[:cut]); HD = np.concatenate(HD); n_ = len(HD)
    log(f"\nsonde (instrument) latent du bras -> main, sur de vrais latents jamais vus : {float((f(Xs[cut:]) - Ys[cut:]).norm(dim=-1).mean()):.2f} px")
    dep = HD[:, T - 1] - HD[:, t0]; far = np.linalg.norm(dep, axis=-1) > 6; mid = np.arange(t0 + 1, T - 1); tm_ = (mid - t0) / (T - 1 - t0)
    copy_ = np.repeat(HD[:, t0:t0 + 1], len(mid), 1); line = HD[:, t0:t0 + 1] + tm_[None, :, None] * dep[:, None]; e = lambda q: np.linalg.norm(q - HD[:, mid], axis=-1)
    log(f"\n=== LE BRAS QU'IL REMPLIT ({n_} films jamais vus ; la main parcourt {np.linalg.norm(dep, axis=-1).mean():.1f} px entre l'image {t0} et la dernière ; « grands trajets » = plus de 6 px : {far.mean():.0%} des films)")
    log(f"   erreur sur la main aux images du milieu ({mid[0]}..{mid[-1]}), en px — tous les films | grands trajets")
    log(f"   {'repère : recopier la main de l image ' + str(t0):>52s} : {e(copy_).mean():5.2f} | {e(copy_)[far].mean():5.2f}")
    log(f"   {'repère : ligne droite vers la VRAIE main de fin':>52s} : {e(line).mean():5.2f} | {e(line)[far].mean():5.2f}")
    for nm in CON:
        q = torch.cat(PR[nm]); pos = np.full((n_, T, 2), np.nan); ok = torch.isfinite(q).all(-1)[0].numpy(); pos[:, ok] = f(q[:, ok].flatten(0, 1)).numpy().reshape(n_, -1, 2)
        em = e(pos[:, mid]); last = T - 1 if ok[T - 1] else T - 2; dp = pos[:, last] - HD[:, t0]; dt = HD[:, last] - HD[:, t0]
        cos = (dp * dt).sum(-1) / (np.linalg.norm(dp, axis=-1) * np.linalg.norm(dt, axis=-1) + 1e-9); amp = np.linalg.norm(dp, axis=-1)[far].mean() / np.linalg.norm(dt, axis=-1)[far].mean()
        log(f"   {nm:>52s} : {em.mean():5.2f} | {em[far].mean():5.2f}   | main devinée à l'image {last} : à {np.linalg.norm(pos[:, last] - HD[:, last], axis=-1)[far].mean():.2f} px de la vraie (grands trajets), direction du trajet {np.nanmean(cos[far]):+.2f} (+1 = bonne), ampleur {amp:.0%} du vrai")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
