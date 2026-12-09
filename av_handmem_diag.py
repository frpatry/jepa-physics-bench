"""
POURQUOI UN AUTRE TRAJET DE LA MAIN CHANGE-T-IL LES LATENTS DE L'OBJET ? (9 déc. 2026 ; bébé GELÉ, sans entraînement)
Constat (av_avg_diag) : objet immobile, main loin ; un AUTRE trajet de la main change les latents des cases de l'objet de 0.30 (autant qu'un
déplacement de 8 px de l'objet), et la moyenne sur plusieurs images n'y change rien. Position de la main à l'instant, ou mémoire du passé ?
Même scène rejouée, comparée au MÊME instant à la référence A (rien d'aléatoire dans son œil : même entrée = mêmes latents, écart 0) :
  B  passé DIFFÉRENT (images 1–7), puis la main rejoint A à l'image 8 et fait ensuite exactement les mêmes gestes -> ce que laisse la MÉMOIRE ;
  C  même passé que A jusqu'à l'image 8, puis un autre trajet                                                    -> ce que fait la POSITION seule ;
  D  autre trajet du début à la fin (le 0.30 d'hier).
Écart moyen par case (latents de l'œil-cible, normalisés) sur les cases de l'objet et sur des cases de fond, image par image ; pour C et D,
l'écart rangé selon la distance entre les deux mains à cet instant. En plus : les latents « tous les sens » et « vue seule » sont-ils les mêmes ?
  python av_handmem_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0, av_plan0
from av_phase0 import baby_from_cfg, to_tok0, H
from av_world0 import VIEW
from av_plan0 import Push0

T0 = 8; NM = ("B passé différent, même suite", "C même passé, autre suite", "D autre trajet partout")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=300); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; assert T == 16
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = av_plan0.T = T; del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; wk_ = cfg.get("wkw", {}); VM = av_plan0.VMAX
    mk = lambda ep: Push0(ep, task="objet", damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), obj_scale=wk_.get("obj_scale", 1.0), L=T)
    ZT, ZV, HD, OB, BG = [], [], [], [], []; ep = -1; skip = 0
    while len(ZT) < a.n:
        ep += 1; e0 = mk(ep); P0 = e0.P.copy(); far = e0.rc + e0.Rh + 0.12; ok_ = lambda h: float(np.linalg.norm(h - P0)) > far
        cs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]], np.float32); H0 = e0.place(cs[np.linalg.norm(cs - P0, axis=1).argmax()])
        def walk(seed, hp, n_):                                                # marche au hasard loin de l'objet -> gestes, positions
            r2 = np.random.default_rng(seed); cm, hs = [], []
            for _ in range(n_):
                for _try in range(20):
                    c = np.clip(r2.normal(0, 0.05, 2), -VM, VM).astype(np.float32)
                    if ok_(e0.place(hp + c)): break
                else: c = np.zeros(2, np.float32)
                cm.append(c); hp = e0.place(hp + c); hs.append(hp)
            return cm, hs
        cA, hA = walk(110_000 + 4 * ep, H0.copy(), T - 1)                      # hA[i] = main à l'image i+1
        cB, hB = walk(110_001 + 4 * ep, H0.copy(), T0 - 3); hp = hB[-1]; good = True   # B : autre passé (images 1..5), puis rejoint A à l'image 8 en 3 gestes
        for i in range(3):
            c = np.clip((hA[T0 - 1] - hp) / (3 - i), -VM, VM).astype(np.float32); hp = e0.place(hp + c); cB.append(c); good &= ok_(hp)
        if not good or float(np.linalg.norm(hp - hA[T0 - 1])) > 1e-5: skip += 1; continue
        cB = cB + cA[T0:]
        cC = cA[:T0] + walk(110_002 + 4 * ep, hA[T0 - 1].copy(), T - 1 - T0)[0]
        cD = walk(110_003 + 4 * ep, H0.copy(), T - 1)[0]
        zt, zv, hd, hand_any = [], [], [], np.zeros(npf, bool)
        for cm in (cA, cB, cC, cD):
            env = mk(ep); env.Hp = H0.copy(); env.PROP[0] = np.concatenate([env.Hp, np.zeros(2, np.float32)]) + env.rng.normal(0, 0.005, 4); env.record(0)
            for c in cm: env.step(c)
            assert float(np.linalg.norm(env.POS[T - 1] - env.POS[0])) < 1e-6, "l'objet a bougé"
            b = env.batch(0)
            with torch.no_grad():
                tok, _ = to_tok0(b, st, v, P_, dev); N = tok.size(1)
                zt.append(F.layer_norm(tgt(tok, torch.arange(N, device=dev)[None]).float(), (d,))[:, :nv].view(T, npf, d).cpu())
                zv.append(F.layer_norm(tgt(tok[:, :nv], torch.arange(nv, device=dev)[None]).float(), (d,)).view(T, npf, d).cpu())
            hd.append(env.HAND[:T].copy()); hand_any |= (np.abs(env.X[:T] - env.XN[:T]).max((0, 3)) > 0.02).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1)
        fo = (env.XN[0].max(-1) > 0.05).reshape(nP, P_, nP, P_).mean((1, 3)).reshape(-1)
        ZT.append(torch.stack(zt)); ZV.append(torch.stack(zv)); HD.append(np.stack(hd)); OB.append(fo >= 0.25); BG.append((fo == 0) & ~hand_any)
    ZT, ZV = torch.stack(ZT), torch.stack(ZV); HD = np.stack(HD) * H; OB = torch.from_numpy(np.stack(OB)).float(); BG = torch.from_numpy(np.stack(BG)).float(); n = a.n   # (n, 4, T, npf, d) ; (n, 4, T, 2) px
    log(f"MAIN : POSITION OU MÉMOIRE ? (bébé gelé, pas {ck['state']['it']}) : {n} scènes à objet immobile ({skip} écartées) | cases d'objet par scène {float(OB.sum(1).mean()):.1f}, de fond {float(BG.sum(1).mean()):.1f} | {time.time() - t_:.0f}s")
    log(f"   « tous les sens » contre « vue seule », mêmes scènes : écart moyen des latents de vue {float((ZT - ZV).abs().mean()):.4f} (0 = les sens n'entrent pas dans les cases de vue)")
    TS = (1, 4, 7, 8, 9, 10, 12, 15)
    for s_, Zc in (("tous les sens", ZT), ("vue seule", ZV)):
        log(f"\n=== lu « {s_} » — écart avec la référence A au MÊME instant")
        E = (Zc[:, 1:] - Zc[:, :1]).abs().mean(-1)                             # (n, 3, T, npf)
        eo = (E * OB[:, None, None]).sum(-1) / OB.sum(1)[:, None, None].clamp_min(1); eb = (E * BG[:, None, None]).sum(-1) / BG.sum(1)[:, None, None].clamp_min(1)   # (n, 3, T)
        dh = np.linalg.norm(HD[:, 1:] - HD[:, :1], axis=-1)                    # (n, 3, T) distance entre les deux mains, px
        log(f"   {'':>32s} | " + " ".join(f"{f'image {t}':>9s}" for t in TS))
        for c in range(3):
            log(f"   {NM[c]:>32s} | " + " ".join(f"{float(eo[:, c, t].mean()):9.3f}" for t in TS) + "   <- cases de l'OBJET")
            log(f"   {'':>32s} | " + " ".join(f"{float(eb[:, c, t].mean()):9.3f}" for t in TS) + "   <- cases de FOND")
            log(f"   {'distance entre les mains (px)':>32s} | " + " ".join(f"{float(dh[:, c, t].mean()):9.1f}" for t in TS))
        for c in (1, 2):                                                       # l'écart suit-il la distance entre les mains à cet instant ?
            x = dh[:, c, T0 + 1:].reshape(-1); y = eo[:, c, T0 + 1:].numpy().reshape(-1); row = []
            for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 99)):
                q = (x >= lo) & (x < hi); row.append(f"{lo}–{hi} px : {y[q].mean():.3f} ({int(q.sum())})" if q.sum() >= 20 else f"{lo}–{hi} px : —")
            log(f"   {NM[c][:1]}, images 9–15, écart sur l'objet selon la distance entre les mains : " + " | ".join(row) + f" | corrélation {np.corrcoef(x, y)[0, 1]:+.2f}")
    log("   lecture : B retombe à ~0 après l'image 8 ⇒ c'est la POSITION de la main à l'instant (prévisible d'après les gestes) ; B reste haut ⇒ c'est la MÉMOIRE du passé")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
