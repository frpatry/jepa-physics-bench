"""
LES POUSSÉES SONT-ELLES NOYÉES À L'ENTRAÎNEMENT DU MODULE ? (8 déc. 2026 ; bébé et module GELÉS, rien n'est appris)
4 formes de sortie essayées sans effet (anchor 3, move 1, head 1, head 2) alors que des sondes montrent que le module sait qui bouge : hypothèse du user = l'objet poussé
ne pèse presque rien dans ce que la perte récompense. On refait EXACTEMENT les lots de l'entraînement (même monde, même tirage --contact, mêmes horizons) avec en plus
les masques du monde (instrument de mesure), et on range chaque case de chaque pas imaginé : MAIN, OBJET QUI BOUGE (≥ --mv px à ce pas), OBJET IMMOBILE, LE RESTE (fond…).
  1) part des CASES, part de la PERTE latente, et ce que le déplacement FAIT GAGNER sur chaque sorte (perte « recopier + horloge » − perte du module) ;
  2) part du GRADIENT : projection du gradient de chaque sorte sur le gradient total (somme = 100 %), pour tout le module et pour la seule tête de déplacement ;
  3) le tirage : part des fenêtres (séquence, instant, horizon) où un objet bouge, selon que la séquence contient un contact, et selon que le contact tombe DANS la fenêtre.
  python av_share_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag

CLS = ("MAIN", "OBJET QUI BOUGE", "OBJET IMMOBILE", "LE RESTE (fond…)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--nb", type=int, default=60, help="nombre de lots"); p.add_argument("--ng", type=int, default=30, help="lots avec gradient")
    p.add_argument("--bs", type=int, default=64); p.add_argument("--contact", type=float, default=0.75); p.add_argument("--kmax", type=int, default=12); p.add_argument("--long_pow", type=float, default=1.0)
    p.add_argument("--mv", type=float, default=0.5, help="un objet « bouge » à ce pas s'il avance d'au moins tant de px"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0))).to(dev); oi.load_state_dict(sd_["m"]); oi.eval()
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; sc = float(wkw.get("obj_scale", 1.0))      # le monde de l'entraînement du module (av_objimag.main)
    kp_ = np.arange(1, a.kmax + 1, dtype=float) ** a.long_pow; kp_ /= kp_.sum()
    names = [n for n, q in oi.named_parameters() if q.requires_grad]; pars = [q for _, q in oi.named_parameters() if q.requires_grad]
    off = np.cumsum([0] + [q.numel() for q in pars]); fsel = torch.zeros(int(off[-1]), dtype=torch.bool)
    for i, n in enumerate(names):
        if n.split(".")[0] in ("flow", "hd", "hdl", "mvg"): fsel[off[i]:off[i + 1]] = True
    log(f"LES POUSSÉES SONT-ELLES NOYÉES ? module {a.oi} (pas {sd_['it']}) | {a.nb} lots de {a.bs} tirés comme à l'entraînement (--contact {a.contact}, horizons 1..{a.kmax} ∝ k^{a.long_pow:g}) | objet « qui bouge » : ≥ {a.mv} px au pas")
    nc_ = len(CLS); N = np.zeros(nc_); E = np.zeros(nc_); E0 = np.zeros(nc_); G = torch.zeros(nc_, int(off[-1])); ng = 0
    W = {x: [] for x in ("hc", "tw", "pw", "k")}; RW = {True: [np.zeros(nc_), np.zeros(nc_)], False: [np.zeros(nc_), np.zeros(nc_)]}   # par « contact dans la fenêtre » : cases, perte
    for ib in range(a.nb):
        w0 = gen_world0(2 * a.bs, "0e", T, H, seed=77_000_000 + ib, masks=True, **{**wkw, "obj_scale": 1.0 if rng.random() < 0.5 else sc})
        hc = torch.from_numpy(np.abs(w0["TOUCH"]).sum((1, 2)) > 0); ic, in_ = torch.where(hc)[0], torch.where(~hc)[0]; nc = min(len(ic), int(round(a.contact * a.bs)))
        pick = torch.cat([ic[torch.randperm(len(ic))[:nc]], in_[torch.randperm(len(in_))[:a.bs - nc]]]).numpy(); B = len(pick)
        MK = w0["MASK"][pick]; K = MK.shape[2] - 1; fc = (MK.reshape(B, T, K + 1, nP, P_, nP, P_).mean((4, 6)) / 255).reshape(B, T, K + 1, npf).astype(np.float32)
        POS = np.nan_to_num(w0["POS"][pick][:, :, :K] * H, nan=0.0); TCH = np.abs(w0["TOUCH"][pick]).sum(-1) > 0                                       # (B, T, K, 2) px ; (B, T)
        b = to_torch(to_np([w0])); b = {k_: x[pick] for k_, x in b.items()}; del w0, MK
        k = int(rng.choice(a.kmax, p=kp_)) + 1; t = int(rng.integers(3, T - k))
        with torch.no_grad():
            tok, cmd = to_tok0(b, st, v, P_, dev); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,)); cmd = cmd.float()
            Z = za[:, :nv].view(B, T, npf, d); prop = tok[:, nv + 2 * T:, :4].float(); tch = tok[:, nv + T:nv + 2 * T, :8].float(); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d)
        sn = Zs[:, :, t] if oi.senses else None; tg = torch.stack([Z[:, t + j + 1] for j in range(k)], 1)                                             # cibles (B, k, npf, d)
        # ---- sorte de chaque case à chaque pas : d'après l'image de départ du pas ET l'image cible (une case que la chose quitte ou gagne compte pour elle)
        fa, fb = fc[:, t:t + k], fc[:, t + 1:t + k + 1]; f2 = np.maximum(fa, fb); stp = np.linalg.norm(POS[:, t + 1:t + k + 1] - POS[:, t:t + k], axis=-1)   # (B, k, K+1, npf) ; (B, k, K)
        hand = f2[:, :, K] >= 0.1; ob = f2[:, :, :K] >= 0.1; mvo = (ob & (stp >= a.mv)[..., None]).any(2); sto = ob.any(2)
        cls = np.where(hand, 0, np.where(mvo, 1, np.where(sto, 2, 3))); cl = torch.from_numpy(cls).to(dev)
        tw = TCH[:, t:t + k + 1].any(1); pw = (stp >= a.mv).any((1, 2)); W["hc"].append(hc.numpy()[pick]); W["tw"].append(tw); W["pw"].append(pw); W["k"].append(np.full(B, k))
        with torch.no_grad(): e0 = F.smooth_l1_loss(torch.stack(oi.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=True, sens=sn)[0], 1), tg, beta=0.1, reduction="none").mean(-1)
        with torch.set_grad_enabled(ib < a.ng):
            e = F.smooth_l1_loss(torch.stack(oi.roll(Z[:, t], cmd, prop, tch, t, k, sens=sn)[0], 1), tg, beta=0.1, reduction="none").mean(-1)       # (B, k, npf) : la perte latente de l'entraînement, case par case
            if ib < a.ng:
                for c in range(nc_):
                    g = torch.autograd.grad((e * (cl == c)).sum() / e.numel(), pars, retain_graph=True, allow_unused=True)
                    G[c] += torch.cat([(torch.zeros_like(q) if x is None else x).reshape(-1) for x, q in zip(g, pars)]).cpu()
                ng += 1
        e, e0 = e.detach().cpu().numpy(), e0.cpu().numpy()
        for c in range(nc_):
            s_ = cls == c; N[c] += s_.sum(); E[c] += e[s_].sum(); E0[c] += e0[s_].sum()
            for q in (True, False): r_ = s_ & (tw == q)[:, None, None]; RW[q][0][c] += r_.sum(); RW[q][1][c] += e[r_].sum()
        if (ib + 1) % 20 == 0: log(f"   lot {ib + 1}/{a.nb} : {time.time() - t_:.0f}s")
    W = {x: np.concatenate(y) for x, y in W.items()}

    log(f"\n=== 1) CE QUE LA PERTE VOIT ({int(N.sum())} cases × pas) | perte moyenne : recopier + horloge {E0.sum() / N.sum():.4f}, module {E.sum() / N.sum():.4f} ({E.sum() / E0.sum() - 1:+.1%})")
    log(f"   {'sorte de case':>20s} | part des cases | part de la perte | perte par case : recopier + horloge → module | part du GAIN total du module")
    gain = E0 - E
    for c in range(nc_):
        if N[c] == 0: log(f"   {CLS[c]:>20s} | aucune case"); continue
        log(f"   {CLS[c]:>20s} | {N[c] / N.sum():11.2%} | {E[c] / E.sum():13.2%} | {E0[c] / N[c]:.4f} → {E[c] / N[c]:.4f} ({E[c] / E0[c] - 1:+.0%}) | {gain[c] / gain.sum():+.1%}")
    log(f"   ce qu'il RESTE à gagner si l'objet qui bouge était imaginé aussi bien que la main ne l'est (même baisse relative) : "
        f"{(E[1] - E0[1] * E[0] / max(E0[0], 1e-9)) / E.sum():+.2%} de la perte totale")

    if ng:
        Gt = G.sum(0)
        log(f"\n=== 2) CE QUI TIRE L'ENTRAÎNEMENT ({ng} lots) : part du gradient total venant de chaque sorte (projection ; somme = 100 %) et taille de son gradient propre")
        log(f"   {'sorte de case':>20s} | tout le module : part, taille relative, sens commun avec le total | tête de déplacement seule : part, taille relative, sens commun")
        for c in range(nc_):
            o_ = []
            for sel in (slice(None), fsel):
                gc, gt = G[c][sel], Gt[sel]; o_.append(f"{float(gc @ gt) / max(float(gt @ gt), 1e-30):+7.1%}, {float(gc.norm()) / max(float(gt.norm()), 1e-30):5.2f}, cos {float(F.cosine_similarity(gc, gt, dim=0)):+.2f}")
            log(f"   {CLS[c]:>20s} | {o_[0]} | {o_[1]}")
        gm, go = G[0][fsel], G[1][fsel]
        log(f"   tête de déplacement : le gradient de l'OBJET QUI BOUGE va-t-il dans le sens de celui de la MAIN ? cos {float(F.cosine_similarity(gm, go, dim=0)):+.2f} "
            f"(≈ 0 ou négatif ⇒ ce que demande l'objet est étranger ou contraire à ce que demande la main, et la main pèse {float(gm.norm()) / max(float(go.norm()), 1e-30):.0f}× plus)")

    log(f"\n=== 3) LE TIRAGE ({len(W['hc'])} fenêtres) | séquences avec contact dans le lot : {W['hc'].mean():.0%} | contact DANS la fenêtre : {W['tw'].mean():.0%} | un objet bouge dans la fenêtre : {W['pw'].mean():.0%}")
    for nm, s_ in (("séquence AVEC contact", W["hc"]), ("séquence SANS contact", ~W["hc"]), ("contact DANS la fenêtre", W["tw"]), ("contact HORS fenêtre", ~W["tw"])):
        if s_.sum(): log(f"   {nm:>26s} | n={int(s_.sum()):5d} | un objet y bouge : {W['pw'][s_].mean():.0%}")
    for kk in sorted(set(W["k"])):
        s_ = W["k"] == kk; log(f"   horizon {kk:2d} | n={int(s_.sum()):5d} | contact dans la fenêtre {W['tw'][s_].mean():.0%} | un objet bouge {W['pw'][s_].mean():.0%}")
    for q, nm in ((True, "fenêtres AVEC contact dedans"), (False, "fenêtres SANS contact dedans")):
        n_, e_ = RW[q]
        if n_.sum(): log(f"   {nm} : OBJET QUI BOUGE = {n_[1] / n_.sum():.2%} des cases, {e_[1] / max(e_.sum(), 1e-9):.2%} de la perte | MAIN = {n_[0] / n_.sum():.2%} des cases, {e_[0] / max(e_.sum(), 1e-9):.2%} de la perte")
    log("\n   lecture : OBJET QUI BOUGE ≪ 1 % de la perte et du gradient, MAIN dominante ⇒ les poussées sont noyées : tirer les fenêtres dont le contact tombe DEDANS (ligne « AVEC contact dedans » = ce que ça donnerait) ;\n"
        "             OBJET QUI BOUGE pèse déjà plusieurs % et son gradient est contraire à celui de la main ⇒ pas noyé mais en conflit : le tirage ne suffira pas, c'est la tête partagée main/objet qu'il faut séparer ;\n"
        "             la perte par case de l'objet qui bouge ne baisse presque pas même en théorie (reste à gagner ≈ 0) ⇒ la perte latente ne récompense pas le bon déplacement : revoir la cible, pas le tirage.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
