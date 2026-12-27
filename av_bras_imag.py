"""
L'IMAGINATION DU BÉBÉ « MON BRAS » DÉPLACE-T-ELLE L'OBJET ? (27 déc. 2026, accord user ; bébé GELÉ, aucun entraînement du bébé)
Critère user : pas la netteté, mais « peut-il BOUGER des éléments avec son imagination » (poussé bouge / non touché reste).
Même mesure que « objet poussé réel / imaginé » des anciens bébés (av_plan0 --obj_diag), sur le bras, TOUS LES SENS donnés.
  Il VIT les images 0..7 (vue, ouïe, toucher, sens du bras), puis IMAGINE les images 8..15 avec ses gestes (prédicteur du bébé, tel quel).
  Un lecteur (instrument : LocalReader, cases de vue + 3 cases des sens lues ensemble, appris sur 80 % des films) lit dans ce qu'il imagine
  où sont l'OBJET et sa MAIN ; noté sur des films jamais vus par le lecteur, monde à UN objet.
Lignes (toujours toutes affichées) :
  RECOPIER (plancher)   : la chose reste où elle était à l'image 7.
  PLAFOND               : lu dans les VRAIS latents des images 8..15 (ce que le lecteur sait faire de mieux).
  IMAGINÉ, SES gestes   : lecteur appris sur le VRAI, et lecteur appris sur l'IMAGINÉ (deux mesures indépendantes : le format de l'imaginé diffère du vrai).
  IMAGINÉ, gestes d'un AUTRE film : mêmes lecteurs ; si l'imagination se sert de ses gestes, elle doit faire moins bien.
Par film : déplacement RÉEL de l'image 7 à l'image 7+h (px) ; déplacement imaginé PROJETÉ sur la vraie direction (px ; le bruit du lecteur s'y annule en moyenne) ;
direction (cos) ; erreur de position finale (à comparer à RECOPIER = le déplacement réel).
  python av_bras_imag.py --ckpt .../bras.pt --out .../bras_imag
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import VIEW
from av_bras0 import gen_bras_stage
from av_plan0 import LocalReader


def lire(Z, E, Y, M, autres, steps, dev):
    """apprend un LocalReader sur Z (N, npf, d) + E (N, 1, De) -> Y (N, 2k) là où M (N, k) ; rend ses lectures sur chaque (Z, E) de `autres`."""
    N, npf, d = Z.shape; k = M.shape[-1]; De = E.shape[-1]; Mf = M.repeat_interleave(2, -1).float(); cat = lambda z, e: torch.cat([z, e.expand(-1, npf, -1)], -1).to(dev).float()
    mu = (Y * Mf).sum(0) / Mf.sum(0).clamp(min=1); sd = (((Y - mu) ** 2 * Mf).sum(0) / Mf.sum(0).clamp(min=1)).sqrt() + 1e-6; torch.manual_seed(0)
    ro = LocalReader(d + De, npf, 2 * k, mu=mu, sd=sd).to(dev); opt = torch.optim.AdamW(ro.parameters(), 3e-4, weight_decay=0.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        bi = torch.randint(0, N, (256,)); m_ = Mf[bi].to(dev); l = (((ro(cat(Z[bi], E[bi])) - ((Y[bi] - mu) / sd).to(dev)) ** 2) * m_).sum() / m_.sum().clamp(min=1); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    ro.eval(); out = []
    with torch.no_grad():
        for z, e in autres: out.append(torch.cat([ro(cat(z[i:i + 512], e[i:i + 512])).cpu() * sd + mu for i in range(0, len(z), 512)]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--out", default="bras_imag"); p.add_argument("--n", type=int, default=3000); p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--show", type=int, default=6); p.add_argument("--scale", type=int, default=10)
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; av_phase0.T = int(cfg.get("T", 16)); T = av_phase0.T; hT = T // 2
    m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); m.eval(); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval()
    for q in list(m.parameters()) + list(tgt.parameters()): q.requires_grad_(False)
    wkw = cfg.get("wkw", {}); d = cfg["d"]; P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; n = a.n
    log(f"L'IMAGINATION DÉPLACE-T-ELLE L'OBJET ? {a.ckpt} (pas {ck['state']['it']}) | bébé GELÉ : 0 paramètre du bébé n'apprend (les lecteurs sont des instruments) | il vit les images 0..{hT - 1}, imagine {hT}..{T - 1} | monde : {wkw}")
    ws = [gen_bras_stage(min(500, n - c), "0e", T, H, seed=781_000 + c // 500, **{**wkw, "nobj": (1, 1)}) for c in range(0, n, 500)]
    w = {k: np.concatenate([x[k] for x in ws]) for k in ("X", "A", "TOUCH", "PROP", "CMD", "POS", "HAND")}; b = to_torch(to_np([w])); X = w["X"]
    pts = {"objet": w["POS"][:, :, 0], "main": w["HAND"]}; names = ["objet", "main"]
    Y = torch.from_numpy(np.nan_to_num(np.concatenate([pts[x] for x in names], -1))).float()
    M = torch.from_numpy(np.stack([np.isfinite(pts[x]).all(-1) & np.all((pts[x] > 0.02) & (pts[x] < 0.98), axis=-1) for x in names], -1))
    md, fr = layout(nv, npf); ci0, ti0 = torch.from_numpy(np.where(fr < hT)[0]).to(dev), torch.from_numpy(np.where(fr >= hT)[0]).to(dev); ia = torch.arange(nv + 3 * T, device=dev)
    assert bool((ti0[:hT * npf] < nv).all()) and int(ti0[hT * npf]) == nv + hT, "ordre des cases à imaginer : vue (images 8..15) puis ouïe, toucher, bras"
    sens = lambda z, n0, L: torch.stack([z[:, n0 + j * L:n0 + (j + 1) * L] for j in range(3)], 2).flatten(2)[:, :, None]      # (B, L, 1, 3d) : ouïe | toucher | bras
    Zr, Sr, Zi, Si, Zl, Sl = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, n, 50):
            tok, cmd = to_tok0({kk: x[i:i + 50] for kk, x in b.items()}, st, v, P_, dev); B = len(tok); ci, ti = ci0.expand(B, -1), ti0.expand(B, -1)
            z = F.layer_norm(tgt(tok, ia.expand(B, -1)).float(), (d,)); Zr.append(z[:, :nv].reshape(B, T, npf, d).half().cpu()); Sr.append(sens(z, nv, T).half().cpu())
            ctx = m.context(_gather(tok, ci), ci)
            for c_, ZZ, SS in ((cmd, Zi, Si), (cmd.roll(1, 0), Zl, Sl)):                                             # SES gestes | ceux du film voisin
                pz = m.pred(ctx, ti, c_, ci).float(); ZZ.append(pz[:, :hT * npf].reshape(B, hT, npf, d).half().cpu()); SS.append(sens(pz, hT * npf, hT).half().cpu())
    Zr, Sr, Zi, Si, Zl, Sl = (torch.cat(x) for x in (Zr, Sr, Zi, Si, Zl, Sl)); ntr = int(0.8 * n); nte = n - ntr; Yt, Mt = Y[ntr:], M[ntr:]; f2 = lambda x: x.flatten(0, 1)
    log(f"latents prêts ({time.time() - t0:.0f}s) : {n} films à un objet, lecteurs appris sur {ntr}, tout est noté sur {nte} films jamais vus par les lecteurs")
    te = [(f2(Zr[ntr:]), f2(Sr[ntr:])), (f2(Zi[ntr:]), f2(Si[ntr:])), (f2(Zl[ntr:]), f2(Sl[ntr:]))]
    Pr, Pi_v, Pl_v = lire(f2(Zr[:ntr]), f2(Sr[:ntr]), f2(Y[:ntr]), f2(M[:ntr]), te, a.steps, dev)                       # lecteur appris sur le VRAI
    Pi_i, Pl_i = lire(f2(Zi[:ntr]), f2(Si[:ntr]), f2(Y[:ntr, hT:]), f2(M[:ntr, hT:]), te[1:], a.steps, dev)              # lecteur appris sur l'IMAGINÉ (ses gestes)
    Pr = Pr.view(nte, T, 4); Pi_v, Pl_v, Pi_i, Pl_i = (x.view(nte, hT, 4) for x in (Pi_v, Pl_v, Pi_i, Pl_i))
    VAR = (("PLAFOND : lu dans le VRAI                    ", Pr[:, hT:]), ("IMAGINÉ SES gestes   (lecteur du vrai)       ", Pi_v), ("IMAGINÉ gestes AUTRE (lecteur du vrai)       ", Pl_v),
           ("IMAGINÉ SES gestes   (lecteur de l'imaginé)  ", Pi_i), ("IMAGINÉ gestes AUTRE (lecteur de l'imaginé)  ", Pl_i))
    log(f"lecteurs prêts ({time.time() - t0:.0f}s)")

    def mes(j, P, h):
        """chose j, lecture P (nte, hT, 4), horizon h (1..hT) -> déplacement réel (px), projeté sur la vraie direction, cos, |déplacement lu|, erreur finale ; ok = dans l'image aux deux bouts."""
        sl = slice(2 * j, 2 * j + 2); s0 = Yt[:, hT - 1, sl]; dt = (Yt[:, hT - 1 + h, sl] - s0) * H; dp = (P[:, h - 1, sl] - s0) * H; amp = dt.norm(dim=-1)
        return amp, (dp * dt).sum(-1) / amp.clamp(min=1e-6), F.cosine_similarity(dp, dt, dim=-1), dp.norm(dim=-1), (P[:, h - 1, sl] - Yt[:, hT - 1 + h, sl]).norm(dim=-1) * H, Mt[:, hT - 1, j] & Mt[:, hT - 1 + h, j]

    for j, x in enumerate(names):
        log(f"\n===== {x.upper()} — de l'image {hT - 1} (dernière vécue) à l'image {T - 1} (imaginée, {hT} images plus loin) | px, image de {H} px")
        amp, _, _, _, _, ok = mes(j, Pr[:, hT:], hT)
        cats = (("NON TOUCHÉ (bouge de < 0.3 px)", ok & (amp < 0.3)), ("poussé un peu (1 à 3 px)", ok & (amp >= 1) & (amp < 3)), ("poussé fort (> 3 px)", ok & (amp >= 3))) if x == "objet" else (("bouge peu (< 2 px)", ok & (amp < 2)), ("bouge (2 à 6 px)", ok & (amp >= 2) & (amp < 6)), ("bouge beaucoup (> 6 px)", ok & (amp >= 6)))
        for nm, sel in cats:
            ns = int(sel.sum())
            if ns < 5: log(f"  {nm} : {ns} films, trop peu"); continue
            log(f"  {nm} : {ns} films | déplacement RÉEL moyen {float(amp[sel].mean()):.2f} px | RECOPIER (plancher) : déplacement 0.00, erreur finale {float(amp[sel].mean()):.2f}")
            for vn, P in VAR:
                _, pr_, cs, dn, er, _ = mes(j, P, hT)
                log(f"     {vn} : déplacement dans la vraie direction {float(pr_[sel].mean()):+5.2f} px, direction (cos) {float(cs[sel].mean()):+.2f}, déplacement lu (toutes directions) {float(dn[sel].mean()):5.2f} px, erreur finale {float(er[sel].mean()):5.2f} px")
        log(f"  PAR HORIZON, films où la chose a bougé de > 1 px à cet horizon : nombre | réel | plafond | imaginé SES gestes (lecteur de l'imaginé) | gestes AUTRE — déplacement dans la vraie direction, px")
        for h in range(1, hT + 1):
            amp_h, pr_p, _, _, _, ok_h = mes(j, Pr[:, hT:], h); sel = ok_h & (amp_h > 1)
            if int(sel.sum()) < 5: log(f"     h={h} : trop peu"); continue
            log(f"     h={h} : {int(sel.sum()):4d} | {float(amp_h[sel].mean()):5.2f} | {float(pr_p[sel].mean()):+5.2f} | {float(mes(j, Pi_i, h)[1][sel].mean()):+5.2f} | {float(mes(j, Pl_i, h)[1][sel].mean()):+5.2f}")

    # ---------- GIF : les films où l'objet est le plus poussé pendant la partie imaginée
    amp, _, _, _, _, ok = mes(0, Pr[:, hT:], hT); show = [int(x) for x in torch.argsort(-(amp * ok.float()))[:a.show]]
    S = a.scale; W = H * S; cols = min(3, len(show)); rows = (len(show) + cols - 1) // cols; frames = []; COL = {"objet": ((60, 255, 60), (255, 230, 40)), "main": ((60, 160, 255), (255, 60, 60))}
    def cross(dr, x_, y_, c, r=6): dr.line([x_ - r, y_, x_ + r, y_], fill=c, width=2); dr.line([x_, y_ - r, x_, y_ + r], fill=c, width=2)
    def ring(dr, x_, y_, c, r=5): dr.ellipse([x_ - r, y_ - r, x_ + r, y_ + r], outline=c, width=2)
    for t in range(T):
        im = Image.new("RGB", (cols * (W + 6), rows * (W + 22) + 16), (20, 20, 20)); dr = ImageDraw.Draw(im); vu = t < hT
        dr.text((4, 2), (f"image {t} : il la VIT (ronds = lus dans ses vrais latents)" if vu else f"image {t} : il l'IMAGINE (ronds = lus dans ce qu'il imagine ; l'image affichée est la vraie, qu'il ne voit pas)") + " | croix = VRAI | objet vert / jaune, main bleu / rouge", fill=(230, 230, 230) if vu else (255, 200, 90))
        for kk, s_ in enumerate(show):
            x0, y0 = (kk % cols) * (W + 6), 16 + (kk // cols) * (W + 22); P = Pr[s_, t] if vu else Pi_i[s_, t - hT]
            im.paste(Image.fromarray((np.clip(X[ntr + s_, t], 0, 1) * 255).astype(np.uint8)).resize((W, W), Image.NEAREST), (x0, y0 + 16))
            dr.text((x0 + 2, y0 + 2), " | ".join(f"{x} {float((P[2 * j:2 * j + 2] - Yt[s_, t, 2 * j:2 * j + 2]).norm() * H):.1f}" if bool(Mt[s_, t, j]) else f"{x} hors image" for j, x in enumerate(names)) + " px", fill=(200, 200, 200))
            for j, x in enumerate(names):
                if not bool(Mt[s_, t, j]): continue
                yt, pt = Yt[s_, t, 2 * j:2 * j + 2] * W, P[2 * j:2 * j + 2] * W
                cross(dr, x0 + float(yt[0]), y0 + 16 + float(yt[1]), COL[x][0]); ring(dr, x0 + float(pt[0]), y0 + 16 + float(pt[1]), COL[x][1])
        frames.append(im)
    out = f"{a.out}.gif"; frames[0].save(out, save_all=True, append_images=frames[1:], duration=600, loop=0); log(f"\nGIF : {out} ({T} images, {len(show)} films où l'objet est le plus poussé pendant la partie imaginée)\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
