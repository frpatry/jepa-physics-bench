"""
FAIRE LA MOYENNE DE PLUSIEURS IMAGES REND-ELLE UNE POUSSÉE VISIBLE DANS SES LATENTS ? (9 déc. 2026, idée user ; bébé GELÉ, sans entraînement)
Constat (av_floor_diag) : horloge retirée, un objet AU REPOS tremble encore de ~0.15 dans ses latents ; une poussée de 1–2 px n'ajoute que ~0.03.
Idée : viser la MOYENNE de n images (latents) plutôt qu'une seule ; et sur un long trajet l'objet s'arrête (frottement) -> moyenne sans flou.
Ici, même scène (un objet qui ne bouge jamais, main qui se promène LOIN de lui, vue et sentie), rejouée avec l'objet posé à +0, 1, 2, 4, 8 px :
  AVANT = moyenne des n images juste avant l'image 8 (objet en p) ; APRÈS = moyenne des n images à partir de 8 (objet en p + δ) ; horloge retirée
  (changement moyen de la case sur toutes les scènes à δ = 0).
  - tremblement = écart AVANT/APRÈS à δ = 0 (rien n'a bougé) ; poussée = le même écart à δ > 0 ; « visible » = part des scènes où il dépasse le
    tremblement de la même scène (50 % = invisible, 100 % = toujours visible) ;
  - au MÊME instant (horloge et tremblement dans le temps annulés) : ce que la position δ change, contre ce qu'un AUTRE trajet de la main change.
Réserve : « après » vient d'une scène où l'objet a toujours été en p + δ (pas d'une vraie poussée) ; n = 8 prend les 8 premières images (peu de passé).
  python av_avg_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0, av_plan0
from av_phase0 import baby_from_cfg, to_tok0, H
from av_world0 import VIEW
from av_plan0 import Push0

DS = (0, 1, 2, 4, 8); NS = (1, 2, 4, 8); T0 = 8


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=300); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; assert T == 16
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = av_plan0.T = T; del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; wk_ = cfg.get("wkw", {})
    mk = lambda ep: Push0(ep, task="objet", damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), obj_scale=wk_.get("obj_scale", 1.0), L=T)
    VAR = [(dl, 0) for dl in DS] + [(0, 1)]                                    # (déplacement px, trajet de la main) ; le dernier = même objet, AUTRE trajet de main
    Z = {"tous": [], "vue": []}; FO = []; ep = -1; skip = 0
    while len(FO) < a.n:
        ep += 1; e0 = mk(ep); rng = np.random.default_rng(80_000 + ep); rc = e0.rc; P0 = e0.P.copy()
        for _ in range(60):                                                    # direction : l'objet reste dans le champ à +8 px
            an = rng.uniform(0, 2 * np.pi); u = np.array([np.cos(an), np.sin(an)], np.float32); Pm = P0 + DS[-1] / H * u
            if np.all((Pm > rc + 0.02) & (Pm < 1 - rc - 0.02)): break
        else: skip += 1; continue
        PL = [(P0 + dl / H * u).astype(np.float32) for dl in DS]; far = rc + e0.Rh + 0.12; dmin = lambda h: min(float(np.linalg.norm(h - q)) for q in PL)
        cs = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]], np.float32); H0 = [e0.place(c) for c in cs]; H0 = H0[int(np.argmax([dmin(h) for h in H0]))]
        if dmin(H0) <= far: skip += 1; continue
        CM = []                                                                # deux marches au hasard de la main, toujours loin de toutes les positions de l'objet
        for w in range(2):
            r2 = np.random.default_rng(90_000 + 2 * ep + w); hp = H0.copy(); cm = []
            for _ in range(T - 1):
                for _try in range(20):
                    c = np.clip(r2.normal(0, 0.05, 2), -av_plan0.VMAX, av_plan0.VMAX).astype(np.float32)
                    if dmin(e0.place(hp + c)) > far: break
                else: c = np.zeros(2, np.float32)
                cm.append(c); hp = e0.place(hp + c)
            CM.append(cm)
        zt, zv, fo = [], [], []
        for dl, w in VAR:
            env = mk(ep); env.P = PL[DS.index(dl)].copy(); env.P0 = env.P.copy(); env.Hp = H0.copy()
            env.PROP[0] = np.concatenate([env.Hp, np.zeros(2, np.float32)]) + env.rng.normal(0, 0.005, 4); env.record(0)   # le bras SENT la main là où elle est vue
            for c in CM[w]: env.step(c)
            assert float(np.linalg.norm(env.POS[T - 1] - env.POS[0])) < 1e-6, "l'objet a bougé"
            b = env.batch(0)
            with torch.no_grad():
                tok, _ = to_tok0(b, st, v, P_, dev); N = tok.size(1)
                zt.append(F.layer_norm(tgt(tok, torch.arange(N, device=dev)[None]).float(), (d,))[:, :nv].view(T, npf, d).half().cpu())
                zv.append(F.layer_norm(tgt(tok[:, :nv], torch.arange(nv, device=dev)[None]).float(), (d,)).view(T, npf, d).half().cpu())
            fo.append((env.XN[0].max(-1) > 0.05).reshape(nP, P_, nP, P_).mean((1, 3)).reshape(-1))
        Z["tous"].append(torch.stack(zt)); Z["vue"].append(torch.stack(zv)); FO.append(np.stack(fo))
    FO = torch.from_numpy(np.stack(FO)).float(); n = a.n                       # (n, 6, npf) part d'objet par case
    log(f"MOYENNER LES IMAGES (bébé gelé, pas {ck['state']['it']}) : {n} scènes à objet immobile ({skip} écartées), main qui se promène loin | cases d'objet (≥ 25 %) par scène {float((FO[:, 0] >= 0.25).float().sum(1).mean()):.1f} | {time.time() - t_:.0f}s")
    win = lambda Zc, i, lo, hi: Zc[:, i, lo:hi].float().mean(1)                # moyenne des images lo..hi-1 de la variante i -> (n, npf, d)
    mm = lambda E, M: (E.abs().mean(-1) * M).sum(1) / M.sum(1).clamp_min(1)    # écart moyen par scène sur les cases M -> (n,)
    for s_ in ("tous", "vue"):
        Zc = torch.stack(Z[s_])                                                # (n, 6, T, npf, d)
        log(f"\n=== lu « {'tous les sens (comme à l entraînement du module)' if s_ == 'tous' else 'vue seule (comme le planificateur)'} »")
        log("  1) AVANT (n images, objet en p) contre APRÈS (n images, objet en p + δ), horloge retirée, sur les cases de l'objet")
        log(f"     {'n images':>8s} | {'tremblement (δ=0)':>17s} | " + " | ".join(f"{f'δ = {dl} px : écart, visible':>26s}" for dl in DS[1:]))
        for nn in NS:
            A = win(Zc, 0, T0 - nn, T0); E0 = win(Zc, 0, T0, T0 + nn) - A; ck_ = E0.mean(0, keepdim=True); row = []; M0 = (FO[:, 0] >= 0.25).float()
            for j, dl in enumerate(DS[1:], 1):
                M = ((FO[:, 0] >= 0.25) | (FO[:, j] >= 0.25)).float(); sg = mm(win(Zc, j, T0, T0 + nn) - A - ck_, M); nz = mm(E0 - ck_, M)
                row.append(f"{float(sg.mean()):13.3f}, {float((sg > nz).float().mean()):10.0%}")
            log(f"     {nn:8d} | {float(mm(E0 - ck_, M0).mean()):17.3f} | " + " | ".join(row))
        log("  2) au MÊME instant (images 8..8+n) : ce que change la position de l'objet, contre ce que change un AUTRE trajet de la main (objet au même endroit)")
        log(f"     {'n images':>8s} | {'autre trajet de main':>20s} | " + " | ".join(f"{f'δ = {dl} px : écart, visible':>26s}" for dl in DS[1:]))
        for nn in NS:
            lo = T0 if nn < 8 else 8; B0 = win(Zc, 0, lo, lo + nn); nzE = win(Zc, 5, lo, lo + nn) - B0; row = []; M0 = (FO[:, 0] >= 0.25).float()
            for j, dl in enumerate(DS[1:], 1):
                M = ((FO[:, 0] >= 0.25) | (FO[:, j] >= 0.25)).float(); sg = mm(win(Zc, j, lo, lo + nn) - B0, M); nz = mm(nzE, M)
                row.append(f"{float(sg.mean()):13.3f}, {float((sg > nz).float().mean()):10.0%}")
            log(f"     {nn:8d} | {float(mm(nzE, M0).mean()):20.3f} | " + " | ".join(row))
        # 3) le tremblement est-il du hasard d'une image à l'autre ? changements successifs (horloge retirée) de la même case d'objet
        D = Zc[:, 0, 1:].float() - Zc[:, 0, :-1].float(); D = D - D.mean(0, keepdim=True); M0 = (FO[:, 0] >= 0.25)       # (n, T-1, npf, d)
        c1 = F.cosine_similarity(D[:, 5:13], D[:, 6:14], dim=-1); c2 = F.cosine_similarity(D[:, 5:12], D[:, 7:14], dim=-1); Mx = M0[:, None, :]
        r1 = float(c1[Mx.expand_as(c1)].mean()); r2 = float(c2[Mx.expand_as(c2)].mean())
        e1 = float(mm(D[:, 7], M0.float()).mean()); e4 = float(mm((Zc[:, 0, 11].float() - Zc[:, 0, 7].float()) - (Zc[:, 0, 11].float() - Zc[:, 0, 7].float()).mean(0, keepdim=True), M0.float()).mean())
        log(f"  3) tremblement d'une image à la suivante {e1:.3f}, à 4 images d'écart {e4:.3f} | cosinus entre deux changements successifs {r1:+.2f}, à 2 d'écart {r2:+.2f}")
        log("     lecture : cosinus ≈ −0.5 et écart qui ne grandit pas = agitation au hasard autour d'un point fixe (la moyenne l'efface) ; cosinus ≈ 0 et écart qui grandit = dérive (la moyenne n'aide pas)")
    log(f"\ntotal {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
