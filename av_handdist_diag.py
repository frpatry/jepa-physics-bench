"""
SON COÛT PRÉFÈRE-T-IL LA MAIN LOIN DU T ? (10 déc. 2026 ; bébé GELÉ, rien n'est appris, aucune imagination)
Au jeu (--goal_hand 2, vrai monde) la main s'écarte du T et ne revient pas : des plans qui ne bougent RIEN sont notés 0.25 × « rester ».
Ici le T NE BOUGE PAS (à 4 ou 8 px du but au bon angle, ou presque au but mais tourné de 45°). Scène actuelle : main à 4 px derrière lui.
Futurs : la main seule glisse en 8 images jusqu'à 0 (contact), 1, 2, 4 (= rester), 8 ou 12 px du T. Coût = celui du jeu (--goal_hand 2 : image-but
redessinée avec la main au même endroit, écart latent sur toutes les cases), lu à la FIN (gh_mode 1) et en MOYENNE sur les pas (gh_mode 2).
Si le coût ne dépendait que du T, toutes les colonnes vaudraient 1.00. Positions du monde = instruments.
  python av_handdist_diag.py --ckpt $D/bebe4_chg_0e_80k.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0, av_plan0
from av_phase0 import baby_from_cfg, to_tok0, VIEW, H
from av_plan0 import Push0

GAPS = (0, 1, 2, 4, 8, 12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=200); p.add_argument("--hh", type=int, default=8)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; av_phase0.T = T; av_plan0.T = T
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; wk_ = cfg.get("wkw", {}); Hh = a.hh; t = T - 1 - Hh
    LN = lambda u_: F.layer_norm(u_.float(), (d,)); R = {}
    log(f"MAIN LOIN / PRÈS DU T (le T ne bouge pas) : bébé pas {ck['state']['it']} | {a.n} épisodes Push-T | scène à l'image {t}, futur jusqu'à l'image {t + Hh}")
    for ep in range(a.n):
        env = Push0(ep, task="pusht", damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), L=T, obj_scale=1.0)
        r2 = np.random.default_rng(90_000 + ep); sg = r2.choice([-1.0, 1.0]); base = env.rc + env.Rh + 0.5 / H
        for dd, aa in ((4, 0), (8, 0), (1.5, 45)):
            for _ in range(50):
                u = r2.normal(size=2); u /= np.linalg.norm(u) + 1e-9; P0 = env.g + dd / H * u; HS = [P0 + (base + g_ / H) * u for g_ in GAPS]
                pts = np.stack([P0] + HS); ok = bool(np.all(pts > env.Rh) and np.all(pts < 1 - env.Rh))
                if ok: break
            else: continue
            A0 = env.g_ang + sg * math.radians(aa); P0 = P0.astype(np.float32); H0 = HS[3].astype(np.float32); B = len(GAPS)
            env.t = t; env.POS[:], env.HAND[:], env.ANG[:] = P0, H0, A0; env.P, env.Hp, env.ang = P0.copy(), H0.copy(), A0; env.PROP[:] = np.concatenate([H0, np.zeros(2, np.float32)])
            env.X[:] = env.frame(P0, H0, A0); b1 = env.batch(0)
            X = np.repeat(env.X[None], B, 0).copy(); Xg = X.copy()
            for k, Hf in enumerate(HS):
                for j in range(1, Hh + 1): hj = H0 + j / Hh * (Hf - H0); X[k, t + j] = env.frame(P0, hj, A0); Xg[k, t + j] = env.frame(env.g, hj, env.g_ang)
            def enc(X_):
                bg = {k: x.expand(B, *x.shape[1:]).clone() for k, x in b1.items()}; bg["X"] = torch.from_numpy((X_ * 255).round().astype(np.uint8))
                tok, _ = to_tok0(bg, st, v, P_, dev); return LN(tgt(tok[:, :nv], torch.arange(nv, device=dev)[None].expand(B, -1))).view(B, T, npf, d)
            with torch.no_grad():
                e = ((enc(X) - enc(Xg)) ** 2).sum(-1)[:, t + 1:]                       # (B, Hh, cases)
                tc = torch.from_numpy((env.frame(P0, H0, A0, hand=False).max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15)
                                      | (env.frame(env.g, H0, env.g_ang, hand=False).max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15)).to(dev)
                R.setdefault((dd, aa), []).append(np.stack([e[:, -1].mean(-1).cpu().numpy(), e.mean((1, 2)).cpu().numpy(), e[:, -1][:, tc].mean(-1).cpu().numpy(), e[:, -1][:, ~tc].mean(-1).cpu().numpy()]))
    for (dd, aa), r in R.items():
        r = np.array(r); log(f"\n=== T à {dd} px du but, {'bon angle' if aa == 0 else f'tourné de {aa}°'} (n={len(r)}) — coût quand la main finit à X px du T / coût quand elle reste à 4 px [part des situations où c'est PRÉFÉRÉ à rester] | {time.time() - t_:.0f}s")
        log("   " + " " * 34 + " | " + " | ".join(f"{('contact' if g_ == 0 else f'{g_} px'):>13s}" for g_ in GAPS))
        for i, nm in enumerate(("fin du plan (gh_mode 1)", "moyenne des pas (gh_mode 2)", "fin, cases du T et du but seules", "fin, autres cases seules")):
            c = r[:, i]; log(f"   {nm:>34s} | " + " | ".join(f"{np.mean(c[:, k]) / np.mean(c[:, 3]):5.2f} [{np.mean(c[:, k] < c[:, 3]):4.0%}]" for k in range(len(GAPS))))
        log(f"   coût absolu moyen (fin du plan), main à 4 px : {np.mean(r[:, 0, 3]):.3f}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
