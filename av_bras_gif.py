"""
QU'A APPRIS LE BÉBÉ « MON BRAS » ? — GIF de lecture (27 déc. 2026, demande user ; bébé GELÉ, aucun entraînement du bébé)
Même principe que av_posgif.py : un lecteur (instrument : LocalReader, appris sur 80 % des scènes) lit dans les latents de l'œil-cible (VUE SEULE) le centre de
sa MAIN, de son COUDE et (scènes à un objet) de l'OBJET ; sur des scènes jamais vues par le lecteur, on dessine sur la vraie image :
  croix = VRAI centre, rond = là où l'œil le situe | objet : vert / jaune | main : bleu / rouge | coude : blanc / magenta.
Deux mondes : A. UN objet (main, coude, objet)   B. SON JEU, 4–5 objets (main, coude : « l'objet » n'y est pas unique).
Trois lignes à chaque fois : PLANCHER (toujours répondre la position moyenne) | PIXELS bruts des cases (même lecteur) | ses LATENTS.
Une chose hors de l'image n'est ni apprise ni notée (le lecteur ne peut répondre que dans l'image).
  python av_bras_gif.py --ckpt .../bras.pt --out .../bras_lu
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import VIEW
from av_bras0 import gen_bras_stage
from av_plan0 import LocalReader

COL = {"objet": ((60, 255, 60), (255, 230, 40)), "main": ((60, 160, 255), (255, 60, 60)), "coude": ((255, 255, 255), (255, 60, 255))}


class Glob(torch.nn.Module):
    """LECTEUR GLOBAL (instrument) : un vecteur par image (les 3 cases des sens : ouïe, toucher, bras) -> positions normalisées."""
    def __init__(s, D, nout, m, sd):
        super().__init__(); s.register_buffer("m", m); s.register_buffer("sd", sd)
        s.f = torch.nn.Sequential(torch.nn.Linear(D, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, nout))
    def forward(s, x): return s.f((x.flatten(1) - s.m) / s.sd)


def lecteur(Z, Y, M, ntr, steps, dev, glob=False, extra=None):
    """glob=True : Z (n, T, 1, D), lecteur global Glob. Sinon LocalReader sur Z (n, T, npf, d) -> positions (n, T, 2k) ; M (n, T, k) = la chose est dans l'image (seule apprise). Rend les positions lues sur les scènes >= ntr."""
    n, T, npf, d = Z.shape; k = M.shape[-1]; De = 0 if extra is None else extra.shape[-1]; get = (lambda A, E, i: A[i]) if extra is None else (lambda A, E, i: torch.cat([A[i], E[i].expand(-1, npf, -1)], -1)); Etr = None if extra is None else extra[:ntr].flatten(0, 1); Ztr, Ytr, Mtr = Z[:ntr].flatten(0, 1), Y[:ntr].flatten(0, 1), M[:ntr].flatten(0, 1).repeat_interleave(2, -1).float()
    mu = (Ytr * Mtr).sum(0) / Mtr.sum(0).clamp(min=1); sd = (((Ytr - mu) ** 2 * Mtr).sum(0) / Mtr.sum(0).clamp(min=1)).sqrt() + 1e-6; torch.manual_seed(0)
    ro = (Glob(d, 2 * k, Ztr.float().mean(0).flatten(), Ztr.float().std(0).flatten() + 1e-3) if glob else LocalReader(d + De, npf, 2 * k, mu=mu, sd=sd)).to(dev); opt = torch.optim.AdamW(ro.parameters(), 3e-4, weight_decay=0.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        bi = torch.randint(0, len(Ztr), (256,)); m_ = Mtr[bi].to(dev); l = (((ro(get(Ztr, Etr, bi).to(dev).float()) - ((Ytr[bi] - mu) / sd).to(dev)) ** 2) * m_).sum() / m_.sum().clamp(min=1); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    ro.eval(); Zt = Z[ntr:].flatten(0, 1); Et = None if extra is None else extra[ntr:].flatten(0, 1)
    with torch.no_grad(): P = torch.cat([(ro(get(Zt, Et, slice(i, i + 512)).to(dev).float()).cpu() * sd + mu) for i in range(0, len(Zt), 512)]).view(n - ntr, T, 2 * k)
    return P, mu


def monde(nom, names, w, tgt, st, cfg, a, dev, log, t0):
    T = int(cfg.get("T", 16)); d = cfg["d"]; P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; ix = torch.arange(nv, device=dev); n = len(w["X"]); k = len(names)
    b = to_torch(to_np([w])); X = w["X"]; pts = {"objet": w["POS"][:, :, 0], "main": w["HAND"]}; pts.update({"coude": w["ELBOW"]} if "ELBOW" in w else {})
    Y = torch.from_numpy(np.nan_to_num(np.concatenate([pts[x] for x in names], -1))).float()                         # (n, T, 2k) dans [0, 1]
    M = torch.from_numpy(np.stack([np.isfinite(pts[x]).all(-1) & np.all((pts[x] > 0.02) & (pts[x] < 0.98), axis=-1) for x in names], -1))   # (n, T, k) : dans l'image
    Z, ZS, RAW, PX = [], [], [], []; ia = torch.arange(nv + 3 * T, device=dev); par_im = lambda z: torch.stack([z[:, nv + j * T:nv + (j + 1) * T] for j in range(3)], 2).flatten(2)[:, :, None]   # (B, T, 1, 3·…) ouïe | toucher | bras
    with torch.no_grad():
        for i in range(0, n, 50):
            tok, _ = to_tok0({kk: x[i:i + 50] for kk, x in b.items()}, st, v, P_, dev)
            Z.append(F.layer_norm(tgt(tok[:, :nv], ix.expand(len(tok), -1)).float(), (d,)).view(-1, T, npf, d).half().cpu()); PX.append(tok[:, :nv, :P_ * P_ * 3].float().view(-1, T, npf, P_ * P_ * 3).half().cpu())
            za = F.layer_norm(tgt(tok, ia.expand(len(tok), -1)).float(), (d,))                                       # TOUS LES SENS donnés (vue, ouïe, toucher, sens du bras)
            ZS.append(par_im(za).half().cpu()); RAW.append(par_im(tok.float()).half().cpu())
    Z, ZS, RAW, PX = (torch.cat(x) for x in (Z, ZS, RAW, PX)); ntr = int(0.8 * n); Yt, Mt = Y[ntr:], M[ntr:]
    Pv, mu = lecteur(Z, Y, M, ntr, a.steps, dev); Pp, _ = lecteur(PX, Y, M, ntr, a.steps, dev); Pc = mu.expand_as(Pv)
    # TOUS LES SENS : l'œil est encodé à part (--sep : la fusion = le prédicteur) -> le lecteur reçoit chaque case de vue + les 3 cases des sens de l'image
    Pl, _ = lecteur(Z, Y, M, ntr, a.steps, dev, extra=ZS); Ps, _ = lecteur(ZS, Y, M, ntr, a.steps, dev, glob=True); Pr, _ = lecteur(RAW, Y, M, ntr, a.steps, dev, glob=True)
    err = lambda P: (P - Yt).view(n - ntr, T, k, 2).norm(dim=-1) * H; El, Ep, Ec, Ev, Es, Er = err(Pl), err(Pp), err(Pc), err(Pv), err(Ps), err(Pr)
    VAR = (("PIXELS bruts (cases de vue)           ", Ep, Pp), ("LATENTS vue seule (cases de vue)      ", Ev, Pv), ("LATENTS TOUS LES SENS (vue + 3 sens)  ", El, Pl),
           ("sens BRUTS sans la vue (ouïe+toucher+bras)", Er, Pr), ("LATENTS des 3 cases des sens, tout donné", Es, Ps))
    log(f"\n===== {nom} : {n} scènes, lecteur appris sur {ntr}, lu sur {n - ntr} jamais vues | erreur en px (image de {H} px) | {time.time() - t0:.0f}s")
    for j, x in enumerate(names):
        m = Mt[..., j]; q = lambda E: f"moyenne {float(E[..., j][m].mean()):5.2f}, médiane {float(E[..., j][m].median()):5.2f}, 9 fois sur 10 sous {float(E[..., j][m].quantile(0.9)):5.2f}"
        log(f"  {x.upper():<6s} ({int(m.sum())} images où il est dans l'image, {float(m.float().mean()):.0%})\n     PLANCHER (position moyenne)             : {q(Ec)}\n" + "\n".join(f"     {nm} : {q(E)}" for nm, E, _ in VAR))
    for j, x in enumerate(names):               # l'erreur dépend-elle du NUMÉRO de l'image (œil causal : peu de passé au début) ?
        m = Mt[..., j]; log(f"  {x.upper():<6s} erreur moyenne des LATENTS par numéro d'image (0..{T - 1}) : " + " ".join(f"{float(El[:, t, j][m[:, t]].mean()):.1f}" for t in range(T)) + "  | PIXELS : " + " ".join(f"{float(Ep[:, t, j][m[:, t]].mean()):.1f}" for t in range(T)))
    if "objet" in names:                        # le déplacement de l'objet se lit-il ? (même mesure que av_posgif)
        j = names.index("objet"); sl = slice(2 * j, 2 * j + 2); jm = names.index("main"); mo = Mt[..., j]
        hd = (Yt[..., sl] - Yt[..., 2 * jm:2 * jm + 2]).norm(dim=-1) * H; hd[~Mt[..., jm]] = 99.0                    # distance main–objet (centres) ; main hors image = loin
        mvo = torch.zeros_like(mo); mvo[:, 1:] = ((Yt[:, 1:, sl] - Yt[:, :-1, sl]).norm(dim=-1) * H > 0.3)           # l'objet bouge à cette image
        for nm, E, _ in VAR:
            log(f"  OBJET selon la MAIN, {nm} : " + " | ".join(f"main à {lo}–{hi} px ({int((mo & (hd >= lo) & (hd < hi)).sum())} images) {float(E[..., j][mo & (hd >= lo) & (hd < hi)].mean()):.2f}" for lo, hi in ((0, 5), (5, 8), (8, 12), (12, 100)))
                + f" || objet immobile {float(E[..., j][mo & ~mvo].mean()):.2f}, objet qui bouge ({int((mo & mvo).sum())} images) {float(E[..., j][mo & mvo].mean()):.2f}")
        ok = (Mt[:, 1:, j] & Mt[:, :-1, j]); dt = (Yt[:, 1:, sl] - Yt[:, :-1, sl]) * H; big = (dt.norm(dim=-1) > 0.5) & ok; still = (dt.norm(dim=-1) < 0.05) & ok
        for nm, _, P in VAR:
            dl = (P[:, 1:, sl] - P[:, :-1, sl]) * H
            log(f"  DÉPLACEMENT de l'objet d'une image à la suivante, {nm} : quand il bouge de > 0.5 px (n={int(big.sum())}) vrai {float(dt[big].norm(dim=-1).mean()):.2f} px, lu {float(dl[big].norm(dim=-1).mean()):.2f} px, direction (cos) {float(F.cosine_similarity(dl[big], dt[big], dim=-1).mean()):+.2f} | immobile (n={int(still.sum())}) : lu {float(dl[still].norm(dim=-1).mean()):.2f} px")
    # ---------- GIF : d'abord les scènes où l'objet (ou la main) bouge le plus, puis quelconques
    mvt = (Yt[:, 1:, :2] - Yt[:, :-1, :2]).norm(dim=-1).sum(1); order = torch.argsort(-mvt); top = [int(x) for x in order[:a.show // 2]]; show = top + [x for x in range(n - ntr) if x not in set(top)][:a.show - len(top)]
    S = a.scale; W = H * S; cols = min(3, len(show)); rows = (len(show) + cols - 1) // cols; frames = []
    def cross(dr, x, y, c, r=6): dr.line([x - r, y, x + r, y], fill=c, width=2); dr.line([x, y - r, x, y + r], fill=c, width=2)
    def ring(dr, x, y, c, r=5): dr.ellipse([x - r, y - r, x + r, y + r], outline=c, width=2)
    for t in range(T):
        im = Image.new("RGB", (cols * (W + 6), rows * (W + 22) + 16), (20, 20, 20)); dr = ImageDraw.Draw(im)
        dr.text((4, 2), f"image {t} | croix = VRAI, rond = lu dans ses latents, TOUS LES SENS donnés | " + ", ".join(f"{x} croix {('verte', 'bleue', 'blanche')[('objet', 'main', 'coude').index(x)]} / rond {('jaune', 'rouge', 'magenta')[('objet', 'main', 'coude').index(x)]}" for x in names), fill=(230, 230, 230))
        for kk, s_ in enumerate(show):
            x0, y0 = (kk % cols) * (W + 6), 16 + (kk // cols) * (W + 22)
            im.paste(Image.fromarray((np.clip(X[ntr + s_, t], 0, 1) * 255).astype(np.uint8)).resize((W, W), Image.NEAREST), (x0, y0 + 16))
            dr.text((x0 + 2, y0 + 2), " | ".join(f"{x} {float(El[s_, t, j]):.1f}" if bool(Mt[s_, t, j]) else f"{x} hors image" for j, x in enumerate(names)) + " px", fill=(200, 200, 200))
            for j, x in enumerate(names):
                if not bool(Mt[s_, t, j]): continue
                yt, pt = Yt[s_, t, 2 * j:2 * j + 2] * W, Pl[s_, t, 2 * j:2 * j + 2] * W
                cross(dr, x0 + float(yt[0]), y0 + 16 + float(yt[1]), COL[x][0]); ring(dr, x0 + float(pt[0]), y0 + 16 + float(pt[1]), COL[x][1])
        frames.append(im)
    out = f"{a.out}_{nom.split()[0]}.gif"; frames[0].save(out, save_all=True, append_images=frames[1:], duration=450, loop=0); log(f"  GIF : {out} ({T} images, {len(show)} scènes)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--out", default="bras_lu"); p.add_argument("--n", type=int, default=3000); p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--show", type=int, default=6); p.add_argument("--scale", type=int, default=10)
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; av_phase0.T = int(cfg.get("T", 16)); T = av_phase0.T
    m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); del m
    wkw = cfg.get("wkw", {}); log(f"QU'A APPRIS LE BÉBÉ « MON BRAS » ? {a.ckpt} (pas {ck['state']['it']}) | œil-cible gelé, VUE SEULE et TOUS LES SENS | monde : {wkw}")
    br = bool(cfg.get("bras", 0)); av_phase0.BRAS = br          # 29 déc. 2026 : même lecture sur un bébé de l'ANCIEN monde (main qui flotte, pas de coude) pour comparer les deux yeux
    if not br: wkw = {k: x for k, x in wkw.items() if k not in ("circ", "same_col")}
    mk = gen_bras_stage if br else av_phase0.gen_world0; keys = ("X", "A", "TOUCH", "PROP", "CMD", "POS", "HAND") + (("ELBOW",) if br else ()); corps = ["main", "coude"] if br else ["main"]
    gen = lambda seed, **kw: {k: np.concatenate([w[k] for w in ws]) for ws in [[mk(min(500, a.n - c), "0e", T, H, seed=seed + c // 500, **{**wkw, **kw}) for c in range(0, a.n, 500)]] for k in keys}
    monde("A_un_objet (un seul objet)", ["objet"] + corps, gen(778_000, nobj=(1, 1)), tgt, st, cfg, a, dev, log, t0)
    monde("B_son_jeu (son monde d'entraînement)", corps, gen(779_000), tgt, st, cfg, a, dev, log, t0)
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
