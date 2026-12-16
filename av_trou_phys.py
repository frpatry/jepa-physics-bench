"""
LA PHYSIQUE DE L'IMAGINATION DU FILM À TROU (15 déc. 2026, direction user : « physique d'abord, décision par l'imagination »).
On lui donne le début d'un film (images 0..t0, avec sa main et ses sens) et les VRAIS gestes de la suite, SANS image de fin : où met-elle l'objet h images plus tard ?
C'est sa devinette « imagine la suite avec tes gestes » (20 % de son entraînement), jamais mesurée sur l'OBJET. Aucun entraînement ici.
Mesure 1 (instrument : lecteur de position appris sur les VRAIES cases de l'œil) : position de l'objet lue dans les cases imaginées -> déplacement imaginé contre réel.
Mesure 2 (sans lecteur) : écart latent des cases imaginées à la vraie image d'arrivée, contre « recopier l'image de départ ».
Repères : recopier (plancher), gestes d'un AUTRE film (les gestes comptent-ils ?), lecteur sur la vraie arrivée (plafond), la MAIN (ce qu'elle sait déjà faire).
  python av_trou_phys.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_contour.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume_fin import cell_fit
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--lots", type=int, default=12); p.add_argument("--t0", type=int, default=3); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--seuils", type=str, default="", help="ex. 4,6,8 : groupes « objet poussé de plus de … px » à la place des groupes habituels (la finesse est-elle en cause ?)"); p.add_argument("--hs", type=str, default="4,8", help="horizons mesurés, en images (1 = une seule image plus tard ; seuils de poussée adaptés aux petits horizons)")
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval(); pred0 = wrap(baby.pred, d).to(dev).eval()   # pred0 = l'imagination d'origine du bébé (drapeau « inconnu » à 0 = prédicteur d'origine)
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); t0 = a.t0; HS = tuple(int(x) for x in a.hs.split(","))
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0)), "vary": a.vary}
    ti0 = np.where((fr > t0) & (fr <= t0 + 8))[0]; ci0 = np.where(fr <= t0)[0]; vis = lambda f: (md == 0) & (fr == f)
    MOD = {"imagination du film à trou": pred, "imagination d'origine du bébé": pred0}
    Z0 = []; ZF = {h: [] for h in HS}; ZP = {(m, g, h): [] for m in MOD for g in ("ses gestes", "gestes d'un autre") for h in HS}; PO, HA = [], []
    log(f"PHYSIQUE DE L'IMAGINATION (pas {pk['it']}) : début = images 0..{t0}, vrais gestes ensuite, pas d'image de fin ; monde {we} | {time.time() - t_:.0f}s")
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=333_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0])); PO.append(torch.from_numpy(w0["POS"][:, :, 0] * H).float()); HA.append(torch.from_numpy(w0["HAND"] * H).float())
        for i in range(0, 250, 50):
            tok, cmd = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); ci = torch.from_numpy(ci0).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,)); ctx = baby.context(_gather(tok, ci), ci)
                Z0.append(z[:, vis(t0)].half().cpu())
                for h in HS: ZF[h].append(z[:, vis(t0 + h)].half().cpu())
                for g, cm in (("ses gestes", cmd), ("gestes d'un autre", torch.roll(cmd, 1, 0))):
                    c3 = torch.cat([cm, torch.zeros_like(cm[..., :1])], -1); c3[:, :t0 + 1, :2] = cmd[:, :t0 + 1]   # les gestes du DÉBUT restent les siens ; seuls ceux de la suite viennent d'un autre film
                    for m, pm in MOD.items():
                        pr = pm(ctx, ti, c3, ci).float()
                        for h in HS: ZP[(m, g, h)].append(pr[:, vis(t0 + h)[ti0]].half().cpu())
        log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    Z0 = torch.cat(Z0); ZF = {h: torch.cat(x) for h, x in ZF.items()}; ZP = {k: torch.cat(x) for k, x in ZP.items()}; PO, HA = torch.cat(PO), torch.cat(HA); n_ = len(PO)
    ok = torch.isfinite(PO).all(-1).all(-1) & torch.isfinite(HA).all(-1).all(-1); tr = (torch.arange(n_) < n_ // 2) & ok; te = (torch.arange(n_) >= n_ // 2) & ok
    torch.set_grad_enabled(True)                                      # lecteurs (instruments) : VRAIES cases d'une image -> position de l'objet / de la main ; appris sur la moitié des films, aux images de départ et d'arrivée
    Zr = torch.cat([Z0[tr]] + [ZF[h][tr] for h in HS]); fo = cell_fit(Zr, torch.cat([PO[tr, t0]] + [PO[tr, t0 + h] for h in HS]), d, npf, dev); fh = cell_fit(Zr, torch.cat([HA[tr, t0]] + [HA[tr, t0 + h] for h in HS]), d, npf, dev)
    torch.set_grad_enabled(False)
    log(f"\nlecteurs sur les vraies cases ({int(te.sum())} films jamais vus par eux) : objet {float((fo(Z0[te]) - PO[te, t0]).norm(dim=-1).mean()):.2f} px, main {float((fh(Z0[te]) - HA[te, t0]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")
    def line(nm, q0, qf, Y0, Yf, m):                                  # q0, qf = positions lues au départ et à l'arrivée ; Y0, Yf = vraies ; -> déplacement lu contre réel
        dr = (Yf - Y0)[m]; di = (qf - q0)[m]; nr = dr.norm(dim=-1); cs = (F.cosine_similarity(di, dr, dim=-1))[nr > 0.5]
        return f"         {nm:>34s} : déplacement lu {float(di.norm(dim=-1).mean()):4.1f} px (réel {float(nr.mean()):4.1f}) | part du vrai déplacement {float((di * dr).sum() / (dr * dr).sum().clamp_min(1e-6)):+5.0%} | direction {float(cs.mean()) if len(cs) else float('nan'):+.2f} | erreur de position à l'arrivée {float((qf - Yf)[m].norm(dim=-1).mean()):4.1f} px"
    for h in HS:
        f = t0 + h; mvo = (PO[:, f] - PO[:, t0]).norm(dim=-1); mvh = (HA[:, f] - HA[:, t0]).norm(dim=-1); q0o, q0h = fo(Z0), fh(Z0)
        log(f"\n=== {h} IMAGES PLUS TARD (image {t0} -> image {f})")
        big = {1: 1.0, 2: 2.0}.get(h, 4.0); mid = 0.4 * big; fx = lambda x: f"{x:g}".replace(".", ",")   # à 1 ou 2 images un objet ne peut pas avoir fait 4 px : seuils plus petits
        GS = tuple((f"poussé de plus de {fx(float(x))} px", mvo > float(x)) for x in a.seuils.split(",")) + (("pas bougé (< 0,3 px)", mvo < 0.3),) if a.seuils else None
        for nm, Y, q0, fq, G in (("OBJET", PO, q0o, fo, GS or ((f"poussé de plus de {fx(big)} px", mvo > big), (f"poussé de {fx(mid)} à {fx(big)} px", (mvo >= mid) & (mvo <= big)), ("pas bougé (< 0,3 px)", mvo < 0.3))), ("MAIN (ce qu'elle sait déjà)", HA, q0h, fh, ((f"déplacée de plus de {fx(big)} px", mvh > big),))):
            for gn, gm in G:
                m = te & gm
                if int(m.sum()) < 10: log(f"   {nm}, {gn} : {int(m.sum())} films (trop peu)"); continue
                log(f"   {nm}, {gn} : {int(m.sum())} films"); log(line("vraie image d'arrivée (plafond)", q0, fq(ZF[h]), Y[:, t0], Y[:, f], m)); log(line("recopier le départ (plancher)", q0, q0, Y[:, t0], Y[:, f], m))
                for mo in MOD:
                    for g in ("ses gestes", "gestes d'un autre"): log(line(f"{'film à trou' if 'trou' in mo else 'origine'}, {g}", q0, fq(ZP[(mo, g, h)]), Y[:, t0], Y[:, f], m))
        log(f"   MESURE SANS LECTEUR : écart latent aux vraies cases de l'image d'arrivée (toutes les cases de l'image ; plus petit = mieux)")
        for gn, gm in ((f"objet poussé de plus de {fx(big)} px", mvo > big), ("objet pas bougé (< 0,3 px)", mvo < 0.3)):
            m = te & gm
            if int(m.sum()) < 10: continue
            zf = ZF[h][m].float(); er = lambda q: float((q[m].float() - zf).abs().mean()); chg = (Z0[m].float() - zf).abs().mean(-1); top = chg >= chg.quantile(0.9, dim=1, keepdim=True)   # les cases qui ont le plus changé (là où ça bouge)
            et = lambda q: float(((q[m].float() - zf).abs().mean(-1) * top).sum() / top.sum())
            log(f"      {gn} ({int(m.sum())} films) : recopier {er(Z0):.3f} | " + " | ".join(f"{'film à trou' if 'trou' in mo else 'origine'}, {g} {er(ZP[(mo, g, h)]):.3f}" for mo in MOD for g in ("ses gestes", "gestes d'un autre")))
            log(f"         dans les cases qui changent le plus (1 sur 10) : recopier {et(Z0):.3f} | " + " | ".join(f"{'film à trou' if 'trou' in mo else 'origine'}, {g} {et(ZP[(mo, g, h)]):.3f}" for mo in MOD for g in ("ses gestes", "gestes d'un autre")))
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
