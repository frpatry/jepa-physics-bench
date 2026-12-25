"""
SON ŒIL ACTUEL VERRAIT-IL UN BRAS ? (25 déc. 2026, question user : « je serais curieux de voir si l'œil et les sens seraient en mesure de le voir dès maintenant »)
AUCUN entraînement du bébé : œil GELÉ (bebe5loc_0e_70k), les lecteurs ne sont que des instruments de mesure. Le monde n'est pas changé : on DESSINE un bras
articulé sur ses images habituelles (épaule fixe sous l'image, coude, avant-bras jusqu'à sa main ; couleur peau, sous la main, par-dessus les objets).
Piège évité : avec des segments de longueur fixe, le coude se déduit de la position de la main -> « lire le coude » ne prouverait rien. Ici la longueur des segments
et le côté du coude sont tirés au hasard par scène : la direction de l'avant-bras ne se déduit PAS de la main, il faut VOIR le bras.
Mesures (lecteur linéaire sur l'image entière, appris sur 60 % des scènes, lu sur 25 % d'autres) :
  1. direction de l'avant-bras (erreur en degrés) lue dans : ses latents SANS bras dessiné (plancher : ce que la main seule permet) | ses latents AVEC le bras |
     les pixels bruts AVEC le bras (repère) | repère géométrique « l'avant-bras est dans l'axe épaule -> main ».
  2. position de sa main (px) lue dans ses latents SANS et AVEC le bras : le bras dérange-t-il ce qu'il sait déjà lire ?
  3. position de l'objet (scènes à un objet) SANS et AVEC le bras : idem.
Les autres sens (toucher, sens du bras) ne contiennent rien du bras aujourd'hui : rien à mesurer de ce côté.
  python av_bras_vu.py --ckpt .../bebe5loc_0e_70k.pt --n 2000 --viz .../bras_vu.png
"""
import argparse, copy, math, time
import numpy as np, torch
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, KEYS, H
from av_world0 import gen_world0, VIEW, SHOULDER

PEAU = np.array([0.85, 0.6, 0.45], np.float32)


def bras(w0, rng):
    """dessine le bras sur w0["X"] (n, T, H, H, 3) ; rend les images avec bras, la direction de l'avant-bras (n, T, 2) et l'angle avant-bras / axe épaule -> main (n, T)."""
    X = w0["X"].copy(); n, T = X.shape[:2]; c = (np.arange(H) + 0.5) / H; xx, yy = np.meshgrid(c, c); U = np.zeros((n, T, 2), np.float32); DEV = np.zeros((n, T), np.float32)
    for i in range(n):
        hd = w0["HAND"][i].astype(np.float64); d = np.linalg.norm(hd - SHOULDER, axis=-1); L = d.max() / 2 * rng.uniform(1.05, 1.5); side = rng.choice([-1.0, 1.0]); Rh = float(w0["RH"][i]); hw = 0.5 * 0.85 * Rh
        for t in range(T):
            ax = (hd[t] - SHOULDER) / d[t]; e = (SHOULDER + hd[t]) / 2 + side * math.sqrt(max(L * L - (d[t] / 2) ** 2, 0.0)) * np.array([-ax[1], ax[0]])
            u = (hd[t] - e) / np.linalg.norm(hd[t] - e); U[i, t] = u; DEV[i, t] = math.degrees(math.acos(float(np.clip(u @ ax, -1, 1))))
            img = X[i, t]
            for p0, p1 in ((SHOULDER.astype(np.float64), e), (e, hd[t])):
                v = p1 - p0; s_ = np.clip(((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / (v @ v), 0, 1); dist = np.hypot(xx - (p0[0] + s_ * v[0]), yy - (p0[1] + s_ * v[1]))
                al = np.clip((hw - dist) * H + 0.5, 0, 1)[..., None].astype(np.float32); img = img * (1 - al) + PEAU * al
            hx = np.clip((Rh * 0.85 - np.maximum(abs(xx - hd[t, 0]), abs(yy - hd[t, 1]))) * H + 0.5, 0, 1)[..., None].astype(np.float32); X[i, t] = img * (1 - hx) + hx
    return X, U, DEV


@torch.no_grad()
def feats(tgt, W, st, P_, dev, T, FR, bs=16):
    """œil-cible gelé, vue seule, toute la séquence -> latents (n, F, npf·d) et pixels des cases (n, F, npf·48)."""
    nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; Z, PX = [], []
    for i in range(0, len(W["X"]), bs):
        tok, _ = to_tok0(to_torch(W, slice(i, i + bs)), st, v, P_, dev); B = len(tok); ix = torch.arange(nv, device=dev).expand(B, -1)
        Z.append(tgt(tok[:, :nv], ix).float().view(B, T, npf, -1)[:, FR].reshape(B, len(FR), -1).half().cpu()); PX.append(tok[:, :nv, :P_ * P_ * 3].reshape(B, T, npf, -1)[:, FR].reshape(B, len(FR), -1).half().cpu())
    return torch.cat(Z), torch.cat(PX)


def ridge(X, Y, itr, iva, ite, dev):
    """lecteur linéaire (ridge exacte, forme duale, λ choisi sur la validation) -> prédictions sur ite."""
    Xt = X[itr].to(dev).float(); mu = Xt.mean(0); Xt = Xt - mu; t = Y[itr].to(dev); tm = t.mean(0); K = Xt @ Xt.T; s = K.diagonal().mean(); best = None
    Xv, Xe = X[iva].to(dev).float() - mu, X[ite].to(dev).float() - mu
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        Wr = Xt.T @ torch.linalg.solve(K + lam * s * torch.eye(len(K), device=dev), t - tm); ev = (Xv @ Wr + tm - Y[iva].to(dev)).norm(dim=-1).mean().item()
        if best is None or ev < best[0]: best = (ev, Wr)
    return (Xe @ best[1] + tm).cpu()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--seed", type=int, default=81_000); p.add_argument("--viz", default="")
    p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu"); a = p.parse_args(); dev = a.dev; t0 = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]; T = int(cfg.get("T", 16)); FR = [3, 7, 11, 15]; rng = np.random.default_rng(a.seed)
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; log(f"SON ŒIL VERRAIT-IL UN BRAS ? {a.n} scènes, images {FR} | {a.ckpt} (pas {ck['state']['it']}) | monde : {wkw}")
    Ws, Wb, U, DEV, HD, OB, NO = [], [], [], [], [], [], []
    for c0 in range(0, a.n, 250):
        w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=a.seed + c0 // 250, **wkw); Xb, u, dv = bras(w0, rng)
        Ws.append(to_np([w0])); Wb.append(to_np([{**w0, "X": Xb}])); U.append(u); DEV.append(dv); HD.append(w0["HAND"]); OB.append(w0["POS"][:, :, 0]); NO.append(w0["NOBJ"])
    cat = lambda L_: {k: np.concatenate([w[k] for w in L_]) for k in KEYS}; Ws, Wb = cat(Ws), cat(Wb); U, DEV, HD, OB, NO = (np.concatenate(x) for x in (U, DEV, HD, OB, NO)); n = len(U)
    st = {k: (x.to(dev) if torch.is_tensor(x) else x) for k, x in ck["norm"].items()}; m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); del m
    Zs, _ = feats(tgt, Ws, st, cfg["P"], dev, T, FR); Zb, PXb = feats(tgt, Wb, st, cfg["P"], dev, T, FR); log(f"latents {tuple(Zs.shape)} | {time.time() - t0:.0f}s")
    prm = np.random.default_rng(5).permutation(n); part = np.zeros(n, int); part[prm[int(0.6 * n):int(0.75 * n)]] = 1; part[prm[int(0.75 * n):]] = 2; F = len(FR)
    sc = np.repeat(np.arange(n), F); pt = part[sc]; flat = lambda A_: A_.reshape(n * F, -1); Yu = torch.from_numpy(U[:, FR].reshape(n * F, 2)); Yh = torch.from_numpy(HD[:, FR].reshape(n * F, 2).astype(np.float32))
    inv = np.all((HD[:, FR] > 0.03) & (HD[:, FR] < 0.97), axis=-1).reshape(-1)                       # main dans le champ
    def lire(Z, Y, ok):
        tr, va, te = (np.where((pt == k) & ok)[0] for k in range(3)); return ridge(flat(Z), Y, tr, va, te, dev), te
    def deg(pr, te): y = Yu[te]; c_ = (pr * y).sum(-1) / (pr.norm(dim=-1) + 1e-9); return torch.rad2deg(torch.acos(c_.clamp(-1, 1))).numpy()
    log(f"\n1. DIRECTION DE L'AVANT-BRAS (erreur en degrés, main dans le champ ; hasard pur = 90°)")
    te = np.where((pt == 2) & inv)[0]; log(f"   repère géométrique « dans l'axe épaule -> main » (ne connaît que la main) : {DEV[:, FR].reshape(-1)[te].mean():5.1f}°  ({len(te)} images lues)")
    for nm, Z in (("ses latents, image SANS bras (plancher)", Zs), ("ses LATENTS, image AVEC le bras", Zb), ("pixels bruts, image AVEC le bras", PXb)):
        pr, te = lire(Z, Yu, inv); e = deg(pr, te); log(f"   {nm:<44s} : {e.mean():5.1f}° en moyenne, médiane {np.median(e):5.1f}°, à moins de 15° : {np.mean(e < 15):.0%}")
    log(f"\n2. POSITION DE SA MAIN (px, lecteur linéaire) : le bras dérange-t-il ?")
    for nm, Z in (("ses latents, image SANS bras", Zs), ("ses latents, image AVEC le bras", Zb)):
        pr, te = lire(Z, Yh, inv); e = (pr - Yh[te]).norm(dim=-1).numpy() * H; log(f"   {nm:<44s} : {e.mean():5.2f} px, médiane {np.median(e):5.2f} px")
    one = np.repeat(NO == 1, F) & np.isfinite(OB[:, FR].reshape(n * F, 2)).all(-1) & np.all((OB[:, FR].reshape(n * F, 2) > 0) & (OB[:, FR].reshape(n * F, 2) < 1), axis=-1)
    Yo = torch.from_numpy(np.nan_to_num(OB[:, FR].reshape(n * F, 2)).astype(np.float32)); log(f"\n3. POSITION DE L'OBJET (px, scènes à un objet, {int(one.sum())} images) : le bras dérange-t-il ?")
    for nm, Z in (("ses latents, image SANS bras", Zs), ("ses latents, image AVEC le bras", Zb)):
        pr, te = lire(Z, Yo, one); e = (pr - Yo[te]).norm(dim=-1).numpy() * H; log(f"   {nm:<44s} : {e.mean():5.2f} px, médiane {np.median(e):5.2f} px")
    if a.viz:
        from PIL import Image
        im = np.concatenate([np.concatenate([Wb["X"][i, t] for t in FR], 1) for i in range(6)], 0); Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save(a.viz); log(f"\nplanche -> {a.viz} (6 scènes, images {FR}, avec le bras dessiné)")
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
