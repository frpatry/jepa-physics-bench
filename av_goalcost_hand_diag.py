"""
AVEC SA MAIN DANS L'IMAGE, SON COÛT PRÉFÈRE-T-IL ENCORE POUSSER VERS LE BUT ? (10 déc. 2026 ; bébé et module GELÉS, rien n'est appris, aucune imagination)
av_goalcost_diag : sur des images SANS main, son coût est bon (position d'abord, angle pour finir). Mais au jeu, même avec le vrai monde (--real_wm), il bouge
10–20 gestes puis reste figé, main collée au T ou posée sur la zone-but. Hypothèse : la MAIN dans la scène fausse le coût (le but est donné sans main).
Ici on rejoue le calcul du jeu (--real_wm --thing_cost) sur des situations fabriquées : scène actuelle = T à 8 ou 12 px du but (bon angle ou tourné de 45°), main
juste derrière lui ; puis 8 images d'un futur possible (déplacement régulier), vues par son œil, notées par SON coût (cases sous sa main future : monde supposé
inchangé, comme au jeu) :
  rien            rien ne bouge                          vers le but     le T avance de 3 px vers le but, la main suit
  au but          le T arrive au but, bon angle          tourne          le T fait la moitié de la rotation voulue, sur place
  s'éloigne       le T recule de 3 px (main passée devant)   main recule / main loin / main sur le but   la main seule bouge, le T reste
Lu : coût de chaque futur rapporté à « rien », et part des situations où il est préféré à « rien ». Positions du monde = instruments.
  python av_goalcost_hand_diag.py --ckpt $D/bebe4_chg_0e_80k.pt --oi $D/oi80_chgfl_g0.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0, av_plan0
from av_phase0 import baby_from_cfg, to_tok0, VIEW, H
from av_plan0 import Push0
from av_objimag import ObjImag

FUT = ("rien", "vers le but", "au but", "tourne", "s'éloigne", "main recule", "main loin", "main sur le but")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=200); p.add_argument("--hh", type=int, default=8)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; av_phase0.T = T; av_plan0.T = T
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); del m
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; wk_ = cfg.get("wkw", {}); Hh = a.hh; t = T - 1 - Hh
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    om = ObjImag(d, nP, T, **{k_: int(c_.get(k_, 0)) for k_ in ("gate", "audio", "senses", "anchor", "blur", "move", "head", "self_hand")}).to(dev); om.load_state_dict(sd_["m"]); om.eval()
    cxy = (torch.stack(torch.meshgrid(torch.arange(nP), torch.arange(nP), indexing="ij"), -1).reshape(npf, 2).flip(-1).float().to(dev) + 0.5) / nP
    LN = lambda u_: F.layer_norm(u_.float(), (d,)); NAMES = ("le jeu (--thing_cost 1)", "main sans poids (2)", "cases à changer (brut)", "BUT AVEC MAIN, toutes cases", "BUT AVEC MAIN, à changer", "BUT AVEC MAIN, choses"); OO = []
    log(f"AVEC SA MAIN DANS L'IMAGE : bébé pas {ck['state']['it']} | module {a.oi.split('/')[-1]} | {a.n} épisodes Push-T | scène actuelle à l'image {t}, futur lu à l'image {t + Hh}")
    R = {}
    for ep in range(a.n):
        env = Push0(ep, task="pusht", damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), L=T, obj_scale=1.0)
        r2 = np.random.default_rng(80_000 + ep); sg = r2.choice([-1.0, 1.0]); gap = env.rc + env.Rh + 1.0 / H; d3 = 3.0 / H
        for dd, aa in ((8, 0), (8, 45), (12, 0), (12, 45)):
            for _ in range(50):
                u = r2.normal(size=2); u /= np.linalg.norm(u) + 1e-9; pe = np.array([-u[1], u[0]]); P0 = env.g + dd / H * u; H0 = P0 + gap * u; Hf = H0 + 10.0 / H * pe
                pts = np.stack([P0, P0 + d3 * u, H0, H0 + d3 * u, Hf]); ok = bool(np.all(pts > env.Rh) and np.all(pts < 1 - env.Rh))
                if ok and all(np.linalg.norm(env.place(x) - x) < 1e-6 for x in (H0, H0 + d3 * u, Hf, env.g)): break
            else: continue
            A0 = env.g_ang + sg * math.radians(aa); P0 = P0.astype(np.float32); H0 = H0.astype(np.float32)
            fut = [(P0, A0, H0), (P0 - d3 * u, A0, H0 - d3 * u), (env.g, env.g_ang, env.g + gap * u), (P0, env.g_ang + sg * math.radians(aa / 2), H0),
                   (P0 + d3 * u, A0, P0 + d3 * u - gap * u), (P0, A0, H0 + d3 * u), (P0, A0, Hf), (P0, A0, env.g)]
            env.t = t; env.POS[:], env.HAND[:], env.ANG[:] = P0, H0, A0; env.P, env.Hp, env.ang = P0.copy(), H0.copy(), A0; env.PROP[:] = np.concatenate([H0, np.zeros(2, np.float32)])
            cur = env.frame(P0, H0, A0); env.X[:] = cur; env.XN[:] = env.frame(P0, H0, A0, hand=False); b1 = env.batch(0); B = len(fut)
            X = np.repeat(env.X[None], B + 1, 0).copy(); X[0, t + 1:] = env.frame(env.g, H0, env.g_ang, hand=False)                     # 0 = l'image-but (sans main), comme au jeu
            for k, (Pf, Af, Hf_) in enumerate(fut):
                for j in range(1, Hh + 1): w = j / Hh; X[k + 1, t + j] = env.frame(P0 + w * (Pf - P0), H0 + w * (Hf_ - H0), A0 + w * (Af - A0))
            bg = {k: x.expand(B + 1, *x.shape[1:]).clone() for k, x in b1.items()}; bg["X"] = torch.from_numpy((X * 255).round().astype(np.uint8))
            with torch.no_grad():
                tok, _ = to_tok0(bg, st, v, P_, dev); ix = torch.arange(nv, device=dev)[None]
                zg = LN(tgt(tok[:1, :nv], ix)).view(T, npf, d)[t + Hh][None]                                                                # but à t+Hh
                zt = LN(tgt(tok[1:2, :(t + 1) * npf], ix[:, :(t + 1) * npf]))[:, -npf:]                                                     # scène actuelle (images ≤ t)
                zi = LN(tgt(tok[1:, :nv], ix.expand(B, -1))).view(B, T, npf, d)[:, t + Hh]                                                  # futurs vus par son œil
                e_ = ((zi - zg) ** 2).sum(-1); pr_ = tok[:1, nv + 2 * T + t, :4].float(); zn_ = zt - om.clock[t] + om.clock[t + Hh]
                o_g, o_n, o_i = om.things(zg, pr_), om.things(zn_, pr_), om.things(zi, pr_.expand(B, -1)); e0 = ((zn_ - zg) ** 2).sum(-1)
                hp = torch.from_numpy(np.stack([x[2] for x in fut]).astype(np.float32)).to(dev).clamp(env.Rh, 1 - env.Rh)
                box = lambda hp_, mg: (cxy[None] - hp_[:, None]).abs().amax(-1) < 0.5 / nP + 0.85 * env.Rh + mg / nP
                h0 = torch.from_numpy(H0).to(dev)[None]; gm = torch.from_numpy(np.abs(X[0, -1] - env.XN[t]).max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15).to(dev)
                def tc(mg, wmode):                                             # coût « choses » ; mg = marge (cases) autour de la main sentie ; wmode 0 = le jeu, 1 = la main ne pèse jamais (poids du but et du T seulement), 2 = poids égaux sur les cases à changer
                    hid = box(hp, mg); now = box(h0, mg).expand(B, -1); ee = torch.where(hid, e0.expand(B, -1), e_)
                    if wmode == 0: w_ = torch.where(hid, torch.maximum(o_g, o_n).expand(B, -1), torch.maximum(o_g.expand(B, -1), o_i))
                    elif wmode == 1: w_ = torch.maximum(o_g.expand(B, -1), torch.where(hid | now, torch.zeros_like(o_i), torch.where(hid, o_n.expand(B, -1), o_i)))
                    else: w_ = gm[None].expand(B, -1).float()
                    if wmode == 3: w_ = torch.where(hid | now, torch.zeros_like(w_), w_)   # (non utilisé)
                    return (w_ * ee).sum(-1) / w_.sum(-1).clamp_min(1e-3)
                Xg = np.repeat(env.X[None], B, 0).copy()                           # BUT AVEC MA MAIN LÀ OÙ ELLE SERA : le T au but + la main qui suit le même trajet que dans le futur noté
                for k, (Pf, Af, Hf_) in enumerate(fut):
                    for j in range(1, Hh + 1): Xg[k, t + j] = env.frame(env.g, H0 + j / Hh * (Hf_ - H0), env.g_ang)
                bg2 = {k: x.expand(B, *x.shape[1:]).clone() for k, x in b1.items()}; bg2["X"] = torch.from_numpy((Xg * 255).round().astype(np.uint8)); tk2, _ = to_tok0(bg2, st, v, P_, dev)
                zgk = LN(tgt(tk2[:, :nv], ix.expand(B, -1))).view(B, T, npf, d)[:, t + Hh]; ek = ((zi - zgk) ** 2).sum(-1); wk = torch.maximum(om.things(zgk, pr_.expand(B, -1)), o_i)
                cs = (tc(0, 0), tc(0, 1), e_[:, gm].mean(-1), ek.mean(-1), ek[:, gm].mean(-1), (wk * ek).sum(-1) / wk.sum(-1).clamp_min(1e-6))
                hc = box(h0, 0)[0]; tcell = torch.from_numpy(env.XN[t].max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.15).to(dev)
                OO.append((float(o_n[0][hc].mean()), float(o_n[0][tcell & ~hc].mean()) if (tcell & ~hc).any() else float("nan"), float(o_n[0][~tcell & ~hc].mean())))
            R.setdefault((dd, aa), []).append(torch.stack(cs).cpu().numpy())                                                                 # (3, B)
    for (dd, aa), r in R.items():
        r = np.array(r); log(f"\n=== T à {dd} px du but, {'bon angle' if aa == 0 else f'tourné de {aa}°'}, main juste derrière (n={len(r)}) — coût du futur / coût de « rien » (moyenne) [part des situations où ce futur est PRÉFÉRÉ à « rien »] | {time.time() - t_:.0f}s")
        log("   " + " " * 27 + " | " + " | ".join(f"{x:>16s}" for x in FUT[1:]))
        for i, nm in enumerate(NAMES):
            c = r[:, i]; log(f"   {nm:>27s} | " + " | ".join("—".center(16) if (k == 3 and aa == 0) else f"{np.mean(c[:, k]) / np.mean(c[:, 0]):5.2f} [{np.mean(c[:, k] < c[:, 0]):4.0%}]   " for k in range(1, len(FUT))))
        for i in (0, 3, 4, 5): c = r[:, i]; log(f"   meilleur futur selon « {NAMES[i]} » : " + " · ".join(f"{FUT[k]} {np.mean(c.argmin(1) == k):.0%}" for k in range(len(FUT))))
        c = r[:, 0]; log(f"   (le jeu) : " + " · ".join(f"{FUT[k]} {np.mean(c.argmin(1) == k):.0%}" for k in range(len(FUT))) + f" || « vers le but » préféré à « main sur le but » : {np.mean(c[:, 1] < c[:, 7]):.0%}, à « main loin » : {np.mean(c[:, 1] < c[:, 6]):.0%}")
    x = np.nanmean(np.array(OO), 0); log(f"\n« CHOSE » vue par le module dans la scène actuelle : cases de sa main {x[0]:.4f} | cases du T {x[1]:.4f} | fond {x[2]:.4f}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
