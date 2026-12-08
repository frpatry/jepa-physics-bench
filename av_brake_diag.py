"""
LA PART DE « CHOSE » FREINE-T-ELLE L'OBJET ? (6 déc. 2026 ; bébé et module GELÉS, sans entraînement)
av_prudent_diag --oi sur le module propre (flou libre + fond ancré) : la MAIN est imaginée à ~0.87 du vrai, l'OBJET poussé à ~0.21, à chaque pas.
Suspect : avec l'ancrage, le déplacement d'une case = (sa part de « chose », relative à la plus nette de l'image avec --anchor 2) × (moyenne de son groupe).
Si l'objet est moins « chose » que la main, il est freiné par construction. Ici, un pas depuis la vraie image (instants 7 à 14, scènes de l'examen), sur les
cases de la main et de l'objet, rapport projeté sur le vrai déplacement du pas, à chaque étage du calcul :
  proposé par case (brut) -> borné (tanh) -> moyenne du groupe (pondérée par « chose ») -> × part de « chose » = déplacement final ;
  et la part de « chose » elle-même (absolue, et relative à la plus nette de l'image).
  python av_brake_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0))).to(dev); oi.load_state_dict(sd_["m"]); oi.eval()
    assert oi.anchor, "ce contrôle n'a de sens que pour un module à fond ancré (--anchor 1 ou 2)"
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"LA PART DE « CHOSE » FREINE-T-ELLE L'OBJET ? module {a.oi} (pas {sd_['it']}, fond ancré : {oi.anchor}, flou libre : {oi.blur}) | {a.n} scènes à un objet | pas borné à {oi.vmax} case = {oi.vmax * P_:.0f} px")
    K = ("chk", "obg", "omx") + tuple(f"{c}{x}" for c in "ho" for x in ("r", "b", "g", "f", "t", "v", "o", "q")); R = {x: [] for x in K}
    wavg = lambda f, W: (f * W.unsqueeze(-1)).sum(1) / W.sum(1, keepdim=True).clamp_min(1e-6); wav1 = lambda f, W: (f * W).sum(1) / W.sum(1).clamp_min(1e-6)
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
                    hf = oi.tr(x); rr = oi.flow(hf); u = F.normalize(oi.proj(Zt), dim=-1); A = torch.softmax(oi.ps.exp() * (u @ u.transpose(1, 2)), -1)
                    o = torch.sigmoid(oi.objh(hf)).squeeze(-1); ow = o.unsqueeze(-1); rb = oi.vmax * torch.tanh(rr / oi.vmax); grp = (A @ (ow * rb)) / (A @ ow).clamp_min(1e-3)
                    q = (o / o.amax(1, keepdim=True).clamp_min(1e-4)) if oi.anchor >= 2 else o; q = q ** 3 / (q ** 3 + 1e-3) if oi.anchor >= 3 else q; f = q.unsqueeze(-1) * grp
                    if t == 7: R["chk"].append((f - oi.roll(Zt, cmd, prop, tch, t, 1, sens=Zs[:, :, t] if oi.senses else None)[1]).abs().amax().cpu().view(1))   # même calcul que le module ?
                    rr, rb, grp, f, o, q = rr.cpu() * P_, rb.cpu() * P_, grp.cpu() * P_, f.cpu() * P_, o.cpu(), q.cpu()
                    Wh = FH[sl, t]; Wo = FO[sl, t] * (FH[sl, t] < 0.1).float(); Wb = ((FO[sl, t] < 0.02) & (FH[sl, t] < 0.02)).float()
                    R["obg"].append(wav1(o, Wb)); R["omx"].append(o.amax(1))
                    for c, W, D in (("h", Wh, HND[sl, t + 1] - HND[sl, t]), ("o", Wo, POS[sl, t + 1] - POS[sl, t])):
                        for x_, val in (("r", rr), ("b", rb), ("g", grp), ("f", f)): R[c + x_].append(wavg(val, W))
                        R[c + "t"].append(D); R[c + "v"].append(W.sum(1) > 0.05); R[c + "o"].append(wav1(o, W)); R[c + "q"].append(wav1(q, W))
    R = {x: torch.cat(y) for x, y in R.items()}; proj = lambda x, D: (x * D).sum(-1) / (D * D).sum(-1).clamp_min(1e-6); mean = lambda x: float(x.mean()) if len(x) else float("nan")
    log(f"   données : {time.time() - t_:.0f}s | contrôle : écart max entre mon calcul et celui du module {float(R['chk'].max()):.1e} case (doit être ≈ 0)")
    log(f"   part de « chose » : la plus nette de l'image {mean(R['omx']):.3f} | fond pur {mean(R['obg']):.3f}")
    for nm, c in (("MAIN", "h"), ("OBJET", "o")):
        dn = R[c + "t"].norm(dim=-1); ok = R[c + "v"] & torch.isfinite(dn); log(f"\n{nm} — un pas depuis la vraie image | part de « chose » sur ses cases : {mean(R[c + 'o'][ok]):.3f} absolue, {mean(R[c + 'q'][ok]):.2f} du facteur appliqué")
        for lab, s_ in (("ne bouge pas (< 0.1 px)", ok & (dn < 0.1)), ("bouge de 0.5–1 px", ok & (dn >= 0.5) & (dn < 1)), ("bouge de 1–2 px", ok & (dn >= 1) & (dn < 2)), ("bouge de ≥ 2 px", ok & (dn >= 2))):
            n_ = int(s_.sum())
            if n_ < 10: log(f"   {lab:>24s} | n={n_:5d} | trop peu"); continue
            if lab.startswith("ne bouge"):
                log(f"   {lab:>24s} | n={n_:5d} | proposé brut {mean(R[c + 'r'][s_].norm(dim=-1)):.2f} px | moyenne du groupe {mean(R[c + 'g'][s_].norm(dim=-1)):.2f} px | final {mean(R[c + 'f'][s_].norm(dim=-1)):.2f} px | facteur « chose » {mean(R[c + 'q'][s_]):.2f}"); continue
            D = R[c + "t"][s_]; pr_ = {x_: proj(R[c + x_][s_], D) for x_ in "rbgf"}
            log(f"   {lab:>24s} | n={n_:5d} | vrai {mean(dn[s_]):.2f} px | rapport au vrai — proposé brut {mean(pr_['r']):+.2f} (médiane {float(pr_['r'].median()):+.2f}) | borné {mean(pr_['b']):+.2f} | moyenne du groupe {mean(pr_['g']):+.2f} (médiane {float(pr_['g'].median()):+.2f}) "
                f"| × facteur « chose » {mean(R[c + 'q'][s_]):.2f} (médiane {float(R[c + 'q'][s_].median()):.2f}) = FINAL {mean(pr_['f']):+.2f} (médiane {float(pr_['f'].median()):+.2f})")
    log("\n   lecture : sur l'objet, « moyenne du groupe » ≈ 1 et FINAL ≈ 0.2 ⇒ c'est le facteur « chose » qui freine (construction, correction simple) ;\n"
        "             « moyenne du groupe » déjà ≈ 0.2 ⇒ le suspect est innocent, le module ne propose pas la poussée ; « proposé brut » ≈ 1 mais groupe ≈ 0.2 ⇒ c'est la moyenne du groupe.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
