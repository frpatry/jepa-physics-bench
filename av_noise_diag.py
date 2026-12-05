"""
LE PLAFOND VIENT-IL DES CIBLES ? (5 déc. 2026 ; bébé GELÉ, sans entraînement)
Hypothèse : l'imagination plafonne (~45–50 % de l'amplitude) parce que, dans les latents-CIBLES, une poussée change moins les cases de l'objet que le
simple tremblement d'un objet au repos. Toutes les pièces testées touchaient la perte de l'imagination, aucune les cibles.
Ici, sur des scènes du jeu d'entraînement à UN objet, avec les cibles telles que l'entraînement les voit (œil-cible, tous les sens, normalisées) et la
même horloge que la perte (changement moyen de chaque case sur les scènes), par taille de déplacement réel de l'objet (positions = instrument de mesure) :
  tremblement  : erreur de « recopier + horloge » sur les cases de l'objet quand il ne bouge PAS ;
  signal       : la même erreur quand il a bougé (ce que la perte peut gagner au mieux en le déplaçant) ;
  lisible ?    : AUC « a bougé / n'a pas bougé » d'après cette seule erreur (0.50 = la poussée est noyée dans le tremblement) ;
  plafond      : ses vrais latents du présent TRANSPORTÉS du vrai déplacement (+ horloge) ÷ recopier + horloge — ce qu'une imagination au déplacement
                 PARFAIT gagnerait, à comparer au rapport « module ÷ recopier + horloge » des examens (80k : 1.02 / 0.92 / 0.88 à 8 pas).
                 (transport simple, sans rotation : c'est une borne prudente du gain possible, pas le maximum.)
  python av_noise_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_transport_diag import shift
from av_judge import auc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=3000); p.add_argument("--seed", type=int, default=91)
    p.add_argument("--tk", type=str, default="7:1,7:4,7:8,3:12", help="couples présent:horizon"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; wkw.update(p_out=0.0, p_parent=0.0, kick=0.0)
    log(f"LE PLAFOND VIENT-IL DES CIBLES ? (bébé gelé, pas {ck['state']['it']}) : {a.n} scènes à UN objet du jeu d'entraînement | réglages du monde {wkw}")
    ZR, FO, FH, POS = [], [], [], []
    with torch.no_grad():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=a.seed * 1000 + c0 // 250, nobj=(1, 1), masks=True, **wkw); MK = w0["MASK"]; nc = len(MK)
            fc = (MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf)
            FO.append(fc[:, :, 0].astype(np.float32)); FH.append(fc[:, :, -1].astype(np.float32)); POS.append(w0["POS"][:, :, 0] * H); w = to_np([w0]); del w0, MK
            for i in range(0, nc, 32):
                b = to_torch(w, slice(i, i + 32)); B = len(b["X"]); tok, _ = to_tok0(b, st, v, P_, dev); N = tok.size(1)
                ZR.append(F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,))[:, :nv].view(B, T, npf, d).half().cpu())   # cibles de l'entraînement : tous les sens
    ZR = torch.cat(ZR).float(); FO, FH, POS = (torch.from_numpy(np.concatenate(x)) for x in (FO, FH, POS))
    log(f"   données : {time.time() - t_:.0f}s | cases de cœur d'objet par image {float((FO >= 0.5).float().sum(-1).mean()):.1f}")
    edges = (0.0, 0.5, 2.0, 4.0, 8.0, 99.0); names = ("immobile (< 0.5 px)", "0.5–2 px", "2–4 px", "4–8 px", "> 8 px")
    sl1 = lambda x, y: F.smooth_l1_loss(x, y, beta=0.1, reduction="none").mean(-1)                                  # même mesure que la perte de l'imagination
    for tk in a.tk.split(","):
        t0, k = (int(x) for x in tk.split(":")); Zt, Zk = ZR[:, t0], ZR[:, t0 + k]
        clock = (Zk - Zt).mean(0, keepdim=True)                                                                       # horloge = changement moyen de chaque case sur les scènes (comme la perte)
        D = (POS[:, t0 + k] - POS[:, t0]).float(); dn = D.norm(dim=-1); Dc = D / P_
        Z0 = Zt.view(-1, nP, nP, d).permute(0, 3, 1, 2); M0 = FO[:, t0].view(-1, 1, nP, nP)
        bgm = ((FO[:, t0] < 0.02) & (FH[:, t0] < 0.02)).float(); bgl = (Zt * bgm.unsqueeze(-1)).sum(1) / bgm.sum(1, keepdim=True).clamp_min(1)
        Mk = shift(M0, Dc); Zo = shift(Z0 * M0, Dc) / Mk.clamp_min(1e-3)
        base = torch.where(M0 > 0.02, bgl[:, :, None, None].expand(-1, -1, nP, nP), Z0)                             # fond recopié, cases quittées = fond moyen
        tr = (Mk * Zo + (1 - Mk) * base).permute(0, 2, 3, 1).reshape(-1, npf, d)
        ev = (((FO[:, t0] >= 0.1) | (FO[:, t0 + k] >= 0.1)) & (FH[:, t0] < 0.02) & (FH[:, t0 + k] < 0.02)).float(); ok = (ev.sum(1) > 0) & torch.isfinite(dn)
        per = lambda e: (e * ev).sum(1) / ev.sum(1).clamp_min(1)
        e_raw, e_c, e_t = per(sl1(Zt, Zk)), per(sl1(Zt + clock, Zk)), per(sl1(tr + clock, Zk))
        bg2 = ((FO[:, t0] < 0.02) & (FO[:, t0 + k] < 0.02) & (FH[:, t0] < 0.02) & (FH[:, t0 + k] < 0.02)).float()
        e_bg = float((sl1(Zt + clock, Zk) * bg2).sum() / bg2.sum().clamp_min(1))
        still = ok & (dn < edges[1]); fl = float(e_c[still].mean()) if int(still.sum()) else float("nan")
        log(f"\n   présent = image {t0}, horizon {k} pas — cases de l'objet (hors main) | fond pur, recopier + horloge : {e_bg:.4f}")
        log(f"   {'déplacement réel':>20s} |     n | recopier | recopier + horloge | ÷ tremblement | lisible (AUC) | transporté + horloge | PLAFOND : transporté ÷ recopier + horloge")
        for j, nm in enumerate(names):
            s_ = ok & (dn >= edges[j]) & (dn < edges[j + 1]); n_ = int(s_.sum())
            if n_ < 10: log(f"   {nm:>20s} | {n_:5d} |    —"); continue
            au = float("nan")
            if j > 0 and int(still.sum()) >= 10:
                sc = np.concatenate([e_c[s_].numpy(), e_c[still].numpy()]); au = auc(sc, np.concatenate([np.ones(n_, bool), np.zeros(int(still.sum()), bool)]))
            ec, et = float(e_c[s_].mean()), float(e_t[s_].mean())
            log(f"   {nm:>20s} | {n_:5d} | {float(e_raw[s_].mean()):8.4f} | {ec:18.4f} | {ec / fl:13.2f} | {au:13.2f} | {et:20.4f} | {et / ec:8.2f}  (mieux que recopier dans {float((e_t[s_] < e_c[s_]).float().mean()):.0%} des scènes)")
    log("\n   lecture : « ÷ tremblement » proche de 1 et AUC proche de 0.50 ⇒ la poussée est noyée dans le bruit des cibles (le plafond vient d'elles) ;\n"
        "             PLAFOND proche de 1 ⇒ même un déplacement parfait ne rapporte presque rien à la perte ; PLAFOND ≪ rapport du module ⇒ les cibles\n"
        "             permettent mieux et c'est l'imagination qui n'y arrive pas (hypothèse réfutée).")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
