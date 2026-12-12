"""
DIAGNOSTIC DU RÉSUMÉ DE SCÈNE (12 déc. 2026, questions du user) — rien n'est entraîné dans le bébé ni dans la tête ; seuls de petits lecteurs
(instruments) sont appris, sur une moitié des scènes, et notés sur l'autre.
  A  SAIT-IL OÙ EST L'OBJET APRÈS UN MOUVEMENT ? position lue sur le VRAI résumé (lecteur linéaire, lecteur fin) contre les cases de son œil
     (plafond) ; puis, pour les objets poussés, le déplacement lu entre départ et arrivée.
  B  SAIT-IL COMPARER DEUX MOUVEMENTS ? sur le résumé IMAGINÉ (lecteurs appris sur l'imaginé, permis par la règle « juge appris sur le jeu libre »)
     « l'objet va bouger » (AUC), direction du déplacement (cosinus), contre les gestes d'un autre et contre le vrai résumé d'arrivée ;
     et : l'imaginé avec SES gestes est-il plus près de la vraie arrivée que l'imaginé avec les gestes d'un autre ?
  python av_resume_diag.py --ckpt .../bebe5loc_0e_70k.pt --res .../resume3_loc70_20k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_judge import auc
from av_resume import Resume, ridge


def mlp_fit(X, Y, dev, steps=1500, cls=False):       # lecteur fin (instrument) : 2 couches
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); f = nn.Sequential(nn.Linear(X.size(1), 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, Y.size(1))).to(dev)
    Xd, Yd = ((X - mu) / sd).to(dev), Y.to(dev); opt = torch.optim.AdamW(f.parameters(), 1e-3, weight_decay=0.05)
    for i in range(steps):
        ix = torch.randint(0, len(Xd), (min(2048, len(Xd)),), device=dev); o = f(Xd[ix])
        loss = F.binary_cross_entropy_with_logits(o, Yd[ix]) if cls else F.smooth_l1_loss(o, Yd[ix]); opt.zero_grad(); loss.backward(); opt.step()
    f.eval()
    @torch.no_grad()
    def g(Q): return torch.cat([f(((Q[i:i + 4096] - mu) / sd).to(dev)).cpu() for i in range(0, len(Q), 4096)])
    return g


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--res", required=True); p.add_argument("--n_eval", type=int, default=4000)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4)).to(dev); m.load_state_dict(rk["m"]); m.eval(); ckZ, ckS = rk["ckZ"].to(dev), rk["ckS"].to(dev)
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; sc = float(wkw.get("obj_scale", 1.0))
    log(f"DIAGNOSTIC DU RÉSUMÉ : tête au pas {rk['it']}, œil au pas {ck['state']['it']}, {a.n_eval} scènes à un objet")
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}; avg = lambda x: torch.stack([x[:, i:i + n].mean(1) for i in range(nI)], 1)
    SA, SE, SS, CE, PO, HA, CM = [], [], [], [], [], [], []
    with torch.no_grad():
        for c0 in range(0, a.n_eval, 250):
            w0 = gen_world0(250, "0e", T, H, seed=777_000 + c0 // 250, nobj=(1, 1), **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); b = to_torch(to_np([w0]))
            PO.append(avg(torch.from_numpy(w0["POS"][:, :, 0] * H).float())); HA.append(avg(torch.from_numpy(w0["HAND"] * H).float()))
            for i in range(0, 250, 125):
                tok, cmd = to_tok0({k_: x[i:i + 125] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
                Z = za[:, :nv].view(B, T, npf, d); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)
                A = torch.stack([Z[:, j:j + n].mean(1) for j in range(nI)], 1) - ckZ; As = torch.stack([Zs[:, j:j + n].mean(1) for j in range(nI)], 1) - ckS
                SA.append(m.read(A.flatten(0, 1), As.flatten(0, 1)).view(B, nI, -1).cpu()); SE.append(m.read(A.flatten(0, 1), None).view(B, nI, -1).cpu())
                SS.append(As.cpu()); CE.append(A[:, [0, 3, 4, nI - 1]].flatten(2).half().cpu()); CM.append(cmd.cpu())      # cases de l'œil gardées à 4 instants (plafond)
    SA, SE, SS, CE, PO, HA, CM = (torch.cat(x) for x in (SA, SE, SS, CE, PO, HA, CM)); N = len(SA); tr = torch.arange(N) % 2 == 1; te = ~tr; cidx = {0: 0, 3: 1, 4: 2, nI - 1: 3}
    log(f"   latents et résumés prêts | {time.time() - t_:.0f}s")

    # ---------- A : où est l'objet (vrai résumé) ?
    ins = [0, 3, 4, nI - 1]; X = lambda S_, sel: torch.cat([S_[sel, i] for i in ins]); Yo = lambda sel: torch.cat([PO[sel, i] for i in ins]); XC = lambda sel: torch.cat([CE[sel, cidx[i]].float() for i in ins])
    er = lambda f_, Xq, Y: float((f_(Xq) - Y).norm(dim=-1).mean())
    f_lin = ridge(SA[tr].flatten(0, 1), PO[tr].flatten(0, 1)); f_mlp = mlp_fit(SA[tr].flatten(0, 1), PO[tr].flatten(0, 1), dev); f_eye = mlp_fit(SE[tr].flatten(0, 1), PO[tr].flatten(0, 1), dev)
    c_mlp = mlp_fit(XC(tr), Yo(tr), dev, steps=3000); f_hand = mlp_fit(SA[tr].flatten(0, 1), HA[tr].flatten(0, 1), dev)
    log("\n=== A  SAIT-IL OÙ EST L'OBJET ? (erreur en px, scènes jamais vues par les lecteurs)")
    log(f"   VRAI résumé : lecteur linéaire {er(f_lin, X(SA, te), Yo(te)):.2f} px | lecteur fin {er(f_mlp, X(SA, te), Yo(te)):.2f} px | lecteur fin, résumé yeux seuls {er(f_eye, X(SE, te), Yo(te)):.2f} px"
        f" || PLAFOND = lecteur fin sur les 64 cases de son œil {er(c_mlp, XC(te), Yo(te)):.2f} px | dire le milieu {float((Yo(te) - Yo(tr).mean(0)).norm(dim=-1).mean()):.2f} px")
    log("   APRÈS UN MOUVEMENT : déplacement de l'objet lu entre le départ et l'arrivée (% du vrai, cosinus)")
    for i0, k in ((4, nI - 1 - 4), (0, nI - 1)):
        dv = PO[:, i0 + k] - PO[:, i0]; dn = dv.norm(dim=-1)
        for lo, hi, nm in ((0.0, 0.5, "immobile"), (2.0, 4.0, "2–4 px"), (4.0, 8.0, "4–8 px"), (8.0, 99.0, "> 8 px")):
            sel = te & (dn >= lo) & (dn < hi)
            if int(sel.sum()) < 10: continue
            def rd(f_, Q0, Q1):
                de = f_(Q1) - f_(Q0); r = dv[sel]; rn = r.norm(dim=-1).clamp_min(1e-6)
                return (f"{float(de.norm(dim=-1).mean()):.2f} px" if lo == 0.0 else f"{float(((de * r).sum(-1) / rn).mean() / rn.mean()):4.0%} (cos {float(F.cosine_similarity(de, r, dim=-1).mean()):+.2f})")
            log(f"   {k:2d} gestes, {nm:>8s} | n={int(sel.sum()):4d} | vrai {float(dn[sel].mean()):5.2f} px | résumé, linéaire {rd(f_lin, SA[sel, i0], SA[sel, i0 + k])} | résumé, lecteur fin {rd(f_mlp, SA[sel, i0], SA[sel, i0 + k])}"
                f" | PLAFOND cases {rd(c_mlp, CE[sel, cidx[i0]].float(), CE[sel, cidx[i0 + k]].float())}")

    # ---------- B : comparer deux mouvements (résumé imaginé)
    log("\n=== B  SAIT-IL COMPARER DEUX MOUVEMENTS ? (lecteurs appris sur l'IMAGINÉ ; entrée = résumé de départ + résumé d'arrivée)")
    perm = torch.roll(torch.arange(N), 7); mc = m.to("cpu")
    with torch.no_grad():
        for i0, k in ((4, nI - 1 - 4), (0, nI - 1)):
            S0 = SA[:, i0]; own = mc.roll(S0, CM, i0, k, n)[0][-1]; oth = mc.roll(S0, CM[perm], i0, k, n)[0][-1]; liv = mc.roll(S0, CM, i0, k, n, S=SS)[1][-1]; tru = SA[:, i0 + k]
            dv = PO[:, i0 + k] - PO[:, i0]; dn = dv.norm(dim=-1); mv = (dn >= 2.0).float()[:, None]; pu = dn >= 2.0
            log(f"   --- {k} gestes ({float(mv.mean()):.0%} des scènes : objet déplacé ≥ 2 px)")
            for nm, E in (("VRAI résumé d'arrivée (plafond)", tru), ("IMAGINÉ, ses gestes", own), ("EN SENTANT", liv), ("IMAGINÉ, gestes d'un autre", oth), ("départ seul (plancher)", S0)):
                Xf = torch.cat([S0, E], -1)
                with torch.enable_grad(): fb = mlp_fit(Xf[tr], mv[tr], dev, cls=True); fd = mlp_fit(Xf[tr & pu], dv[tr & pu], dev)
                au = auc(fb(Xf[te])[:, 0].numpy(), mv[te, 0].numpy().astype(bool)); de = fd(Xf[te & pu]); r = dv[te & pu]; rn = r.norm(dim=-1)
                log(f"   {nm:>32s} | « l'objet va bouger » AUC {au:.2f} | direction du déplacement (objets poussés, n={int((te & pu).sum())}) cos {float(F.cosine_similarity(de, r, dim=-1).mean()):+.2f}, ampleur {float(((de * r).sum(-1) / rn).mean() / rn.mean()):4.0%}, erreur {float((de - r).norm(dim=-1).mean()):.2f} px (dire zéro {float(rn.mean()):.2f})")
            log("   C  LECTEUR FIN appris sur les VRAIS résumés, posé sur l'IMAGINÉ : déplacement de l'objet (arrivée − départ) et de la main")
            hv = HA[:, i0 + k] - HA[:, i0]
            def rd2(f_, E, real, sel, px=False):
                de = f_(E[sel]) - f_(S0[sel]); r = real[sel]; rn = r.norm(dim=-1).clamp_min(1e-6)
                return f"{float(de.norm(dim=-1).mean()):.2f} px" if px else f"{float(((de * r).sum(-1) / rn).mean() / rn.mean()):4.0%} (cos {float(F.cosine_similarity(de, r, dim=-1).mean()):+.2f})"
            row = lambda nm, f_, real, sel, px=False: log(f"   {nm:>22s} | n={int(sel.sum()):4d} | vrai {float(real[sel].norm(dim=-1).mean()):5.2f} px | VRAI résumé {rd2(f_, tru, real, sel, px)} | IMAGINÉ {rd2(f_, own, real, sel, px)} | EN SENTANT {rd2(f_, liv, real, sel, px)} | gestes d'un autre {rd2(f_, oth, real, sel, px)}")
            row("main", f_hand, hv, te & (hv.norm(dim=-1) >= 1.0))
            for lo, hi, nm in ((0.0, 0.5, "objet immobile"), (0.5, 2.0, "objet 0.5–2 px"), (2.0, 4.0, "objet 2–4 px"), (4.0, 8.0, "objet 4–8 px"), (8.0, 99.0, "objet > 8 px")):
                sel = te & (dn >= lo) & (dn < hi)
                if int(sel.sum()) >= 10: row(nm, f_mlp, dv, sel, px=(lo == 0.0))
            sel = te & pu & (hv.norm(dim=-1) < 3.0)
            if int(sel.sum()) >= 10: row("objet ≥ 2 px, main < 3 px", f_mlp, dv, sel)
            g = lambda Q: F.normalize(mc.g(Q), dim=-1); so, sx = (g(own) * g(tru)).sum(-1), (g(oth) * g(tru)).sum(-1); eo, ex = (own - tru).abs().mean(-1), (oth - tru).abs().mean(-1); hm = (HA[:, i0 + k] - HA[:, i0]).norm(dim=-1)
            for nm, sel in (("toutes les scènes", te), ("objet poussé ≥ 2 px", te & pu), ("objet poussé ≥ 2 px, main peu déplacée (< 3 px)", te & pu & (hm < 3.0)), ("objet immobile", te & (dn < 0.5))):
                if int(sel.sum()) < 10: continue
                log(f"   ses gestes plus près de la vraie arrivée que les gestes d'un autre — {nm} (n={int(sel.sum())}) : {float((so[sel] > sx[sel]).float().mean()):.0%} (contraste), {float((eo[sel] < ex[sel]).float().mean()):.0%} (écart direct) ; hasard 50 %")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
