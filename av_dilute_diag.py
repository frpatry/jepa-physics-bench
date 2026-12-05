"""
LA MOYENNE PAR GROUPE RÉTRÉCIT-ELLE LES DÉPLACEMENTS ? (5 déc. 2026 ; bébé GELÉ, sans entraînement)
av_prudent_diag : tout ce qui bouge est imaginé à ~40 % du vrai, à chaque pas, la MAIN comprise (pourtant fixée par le geste). Suspect : le module propose un
déplacement par case, puis le MOYENNE PAR GROUPE (A = softmax de la ressemblance entre cases) ; une main ou un objet de 1–2 cases parmi 64 peut être moyenné
avec du fond immobile. Ici, un pas depuis la vraie image (comme le 1er pas de l'imagination), aux instants 7 à 14, mêmes scènes que l'examen :
  déplacement proposé AVANT la moyenne par groupe et APRÈS, sur les cases de la main et de l'objet (rapport projeté sur le vrai déplacement du pas) ;
  où va le poids du groupe d'une case de main / d'objet : sur elle-même, sur les autres cases de la même chose, sur l'autre chose, sur le fond.
  python av_dilute_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); m.eval(); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; oi = m.oi
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"LA MOYENNE PAR GROUPE RÉTRÉCIT-ELLE ? (bébé gelé, pas {ck['state']['it']}) : {a.n} scènes à un objet | netteté du groupe exp(ps) = {float(oi.ps.exp()):.2f} | imagination v2 : {bool(oi.v2)}")
    K = ("hr", "hf", "ht", "hv", "or", "of", "ot", "ov", "bgr", "bgf", "hA", "oA", "chk"); R = {x: [] for x in K}
    wavg = lambda f, W: (f * W.unsqueeze(-1)).sum(1) / W.sum(1, keepdim=True).clamp_min(1e-6)
    with torch.no_grad():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
            fc = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf).astype(np.float32))
            FO, FH = fc[:, :, 0], fc[:, :, -1]; POS = torch.from_numpy(w0["POS"][:, :, 0] * H).float(); HND = torch.from_numpy(w0["HAND"] * H).float(); b = to_torch(to_np([w0])); del w0, MK
            for i in range(0, nc, 125):
                sl = slice(i, i + 125); tok, cmd = to_tok0({k_: x[sl] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
                za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,)); cmd = cmd.float()
                Z = za[:, :nv].view(B, T, npf, d); prop = tok[:, nv + 2 * T:, :4].float(); tch = tok[:, nv + T:nv + 2 * T, :8].float(); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d)
                for t in range(7, T - 1):
                    Zt = Z[:, t]; g = cmd[:, t + 1]; x = oi.inp(Zt) + oi.pos + oi.cond(torch.cat([g, g, prop[:, t], tch[:, t]], -1)).unsqueeze(1) + oi.kemb(torch.ones(B, dtype=torch.long, device=dev)).unsqueeze(1)
                    if oi.senses: x = x + oi.sens_in(Zs[:, :, t].flatten(1)).unsqueeze(1)
                    r = oi.flow(oi.tr(x)); u = F.normalize(oi.proj(Zt), dim=-1); A = torch.softmax(oi.ps.exp() * (u @ u.transpose(1, 2)), -1); f = A @ r
                    if t == 7: R["chk"].append((f - oi.roll(Zt, cmd, prop, tch, t, 1, sens=Zs[:, :, t] if oi.senses else None)[1]).abs().amax().cpu().view(1))   # même calcul que le module ?
                    r, f, A = r.cpu() * P_, f.cpu() * P_, A.cpu(); Wh = FH[sl, t]; Wo = FO[sl, t] * (FH[sl, t] < 0.1).float(); Wb = ((FO[sl, t] < 0.02) & (FH[sl, t] < 0.02)).float()
                    R["hr"].append(wavg(r, Wh)); R["hf"].append(wavg(f, Wh)); R["ht"].append(HND[sl, t + 1] - HND[sl, t]); R["hv"].append(Wh.sum(1) > 0.05)
                    R["or"].append(wavg(r, Wo)); R["of"].append(wavg(f, Wo)); R["ot"].append(POS[sl, t + 1] - POS[sl, t]); R["ov"].append(Wo.sum(1) > 0.05)
                    R["bgr"].append(wavg(r, Wb).norm(dim=-1)); R["bgf"].append((r.norm(dim=-1) * Wb).sum(1) / Wb.sum(1).clamp_min(1))
                    eye = torch.eye(npf)[None]
                    for nm, W, Wx in (("hA", Wh, Wo), ("oA", Wo, Wh)):          # poids du groupe d'une case de la chose : sur elle-même | autres cases de la même chose | l'autre chose | fond pur | reste (bords)
                        wn = W / W.sum(1, keepdim=True).clamp_min(1e-6); row = torch.einsum("bi,bij->bj", wn, A); self_ = torch.einsum("bi,bii->b", wn, A)
                        same = (torch.einsum("bi,bij,bj->b", wn, A * (1 - eye), W)); R[nm].append(torch.stack([self_, same, (row * Wx).sum(1), (row * Wb).sum(1)], 1))
    R = {x: torch.cat(y) for x, y in R.items()}; proj = lambda x, D: (x * D).sum(-1) / (D * D).sum(-1).clamp_min(1e-6); mean = lambda x: float(x.mean()) if len(x) else float("nan")
    log(f"   données : {time.time() - t_:.0f}s | contrôle : écart max entre mon calcul et celui du module {float(R['chk'].max()):.1e} case (doit être ≈ 0)")
    log(f"   fond pur : déplacement proposé par case (norme moyenne, avant la moyenne par groupe) {mean(R['bgf']):.2f} px | déplacement moyen du fond (vecteur) {mean(R['bgr']):.2f} px")
    for nm, kr, kf, kt, kv, kA in (("MAIN", "hr", "hf", "ht", "hv", "hA"), ("OBJET", "or", "of", "ot", "ov", "oA")):
        dn = R[kt].norm(dim=-1); ok = R[kv] & torch.isfinite(dn); log(f"\n{nm} — un pas depuis la vraie image")
        for lab, s_ in (("ne bouge pas (< 0.1 px)", ok & (dn < 0.1)), ("bouge de 0.5–1 px", ok & (dn >= 0.5) & (dn < 1)), ("bouge de 1–2 px", ok & (dn >= 1) & (dn < 2)), ("bouge de ≥ 2 px", ok & (dn >= 2))):
            n_ = int(s_.sum())
            if n_ < 10: log(f"   {lab:>24s} | n={n_:5d} | trop peu"); continue
            if lab.startswith("ne bouge"): log(f"   {lab:>24s} | n={n_:5d} | proposé AVANT la moyenne par groupe {mean(R[kr][s_].norm(dim=-1)):.2f} px | APRÈS {mean(R[kf][s_].norm(dim=-1)):.2f} px"); continue
            xr, xf = proj(R[kr][s_], R[kt][s_]), proj(R[kf][s_], R[kt][s_])
            log(f"   {lab:>24s} | n={n_:5d} | vrai {mean(dn[s_]):.2f} px | AVANT la moyenne par groupe : rapport {mean(xr):+.2f} (médiane {float(xr.median()):+.2f}) | APRÈS : {mean(xf):+.2f} (médiane {float(xf.median()):+.2f})")
        A_ = R[kA][ok]; log(f"   où va le poids du groupe d'une case de {nm.lower()} : elle-même {mean(A_[:, 0]):.0%} | autres cases de la même chose {mean(A_[:, 1]):.0%} | l'autre chose {mean(A_[:, 2]):.0%} | fond pur {mean(A_[:, 3]):.0%} | reste (bords) {1 - mean(A_.sum(1)):.0%}")
    log("\n   lecture : AVANT ≈ 1 et APRÈS ≈ 0.4 ⇒ c'est la moyenne par groupe qui rétrécit (construction) ; AVANT déjà ≈ 0.4 ⇒ le suspect est innocent.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
