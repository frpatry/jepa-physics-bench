"""
DÉPART DEPUIS LA SONDE (7 déc. 2026 ; CONTRÔLE, pas un candidat : la sonde est ajustée avec les positions du monde, le module qui en sort ne sert qu'à mesurer)
av_head_diag : « bouge » (sonde) × SA proposition amène l'objet poussé à ~100 % de son amplitude et laisse l'immobile à 0.04 px. Question : si l'on PART de cette
solution, la perte dans les latents la GARDE-t-elle (alors la solution existe et c'est le chemin d'apprentissage qui manque) ou la défait-elle (alors la perte
elle-même préfère la solution paresseuse, et aucune forme de tête n'y changera rien) ?
Ici : une sonde logistique PAR CASE sur [ce que le module calcule sur la case, ses sens imaginés] -> « ce qui est sur cette case bouge à ce pas » (cases de l'objet :
l'objet bouge ; cases de la main : la main bouge ; cases de fond : non), écrite dans le chemin direct du « bouge » (hdl) d'un module --head 2 (le « bouge » remplace le frein).
  python av_head_init.py --ckpt $D/bebe4_chg_0e_80k.pt --oi $D/oi80_rel_g0.pt --out $D/oi80_headprobe.pt
  puis : python av_objimag.py ... --init $D/oi80_headprobe.pt --anchor 2 --head 2
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=2000)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    from sklearn.metrics import roc_auc_score
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]; assert int(c_.get("anchor", 0)) >= 2
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=2).to(dev)
    r_ = oi.load_state_dict(sd_["m"], strict=False); oi.eval(); log(f"DÉPART DEPUIS LA SONDE | module {a.oi} (pas {sd_['it']}) | neuf : {sorted({k.split('.')[0] for k in r_.missing_keys})}")
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    X, Yl, Kd, Sd = [], [], [], []; g_ = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
            fc = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf).astype(np.float32))
            FO, FH = fc[:, :, 0], fc[:, :, -1]; POS = torch.from_numpy(w0["POS"][:, :, 0] * H).float(); HND = torch.from_numpy(w0["HAND"] * H).float(); b = to_torch(to_np([w0])); del w0, MK
            for i in range(0, nc, 125):
                sl = slice(i, i + 125); tok, cmd = to_tok0({k_: x[sl] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
                za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,)); cmd = cmd.float()
                Z = za[:, :nv].view(B, T, npf, d); prop = tok[:, nv + 2 * T:, :4].float(); tch = tok[:, nv + T:nv + 2 * T, :8].float(); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d)
                for t in range(3, T - 1):
                    Zt = Z[:, t]; g = cmd[:, t + 1]; cd = torch.cat([g, g, prop[:, t], tch[:, t]], -1)
                    x = oi.inp(Zt) + oi.pos + oi.cond(cd).unsqueeze(1) + oi.kemb(torch.ones(B, dtype=torch.long, device=dev)).unsqueeze(1)
                    if oi.senses: x = x + oi.sens_in(Zs[:, :, t].flatten(1)).unsqueeze(1)
                    hf = oi.tr(x); mi = hf
                    if oi.senses:
                        aw = torch.softmax(hf @ oi.sens_q.t() / math.sqrt(hf.size(-1)), 1); pool = torch.einsum("bns,bnh->bsh", aw, hf); hm = hf.mean(1)
                        sn = torch.cat([oi.sens_out[j](torch.cat([pool[:, j], hm], -1)) for j in range(3)], -1); mi = torch.cat([hf, sn.unsqueeze(1).expand(-1, npf, -1)], -1)
                    fo, fh = FO[sl, t], FH[sl, t]; om = (POS[sl, t + 1] - POS[sl, t]).norm(dim=-1) > 0.25; hm_ = (HND[sl, t + 1] - HND[sl, t]).norm(dim=-1) > 0.25
                    kind = torch.full((B, npf), -1); kind[(fo < 0.02) & (fh < 0.02) & (torch.rand(B, npf, generator=g_) < 0.1)] = 0; kind[(fo >= 0.5) & (fh < 0.1)] = 1; kind[fh >= 0.5] = 2   # 0 fond (1 case sur 10), 1 objet, 2 main
                    lab = torch.where(kind == 1, om[:, None].expand(-1, npf), torch.where(kind == 2, hm_[:, None].expand(-1, npf), torch.zeros(B, npf, dtype=torch.bool))); sel = kind >= 0
                    X.append(mi[sel.to(dev)].half()); Yl.append(lab[sel]); Kd.append(kind[sel]); Sd.append((torch.arange(c0 + i, c0 + i + B)[:, None].expand(-1, npf))[sel])
    X = torch.cat(X).float(); Y = torch.cat(Yl).float().to(dev); Kd = torch.cat(Kd); Sd = torch.cat(Sd); tr = (Sd % 2 == 0).to(dev); te = ~tr
    log(f"   données : {time.time() - t_:.0f}s | {len(X)} cases (fond {int((Kd == 0).sum())}, objet {int((Kd == 1).sum())}, main {int((Kd == 2).sum())}) | bouge : objet {float(Y[(Kd == 1).to(dev)].mean()):.0%}, main {float(Y[(Kd == 2).to(dev)].mean()):.0%}")
    mu, sg = X[tr].mean(0), X[tr].std(0).clamp_min(1e-4); Xn = (X - mu) / sg; w = torch.zeros(X.size(1), device=dev, requires_grad=True); b0 = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w, b0], 0.02)
    for it in range(600):
        loss = F.binary_cross_entropy_with_logits(Xn[tr] @ w + b0, Y[tr]) + 1e-3 * (w * w).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lg = (Xn @ w + b0); pr = torch.sigmoid(lg).cpu().numpy(); yy = Y.cpu().numpy(); tn = te.cpu().numpy(); kd = Kd.numpy()
        for nm, k_ in (("fond", 0), ("objet", 1), ("main", 2)):
            s_ = tn & (kd == k_); au = roc_auc_score(yy[s_], pr[s_]) if 0 < yy[s_].sum() < s_.sum() else float("nan")
            log(f"   scènes jamais vues par la sonde | cases {nm:>5s} : « bouge » dit {pr[s_].mean():.2f} en moyenne (quand ça bouge {pr[s_ & (yy > 0.5)].mean() if (s_ & (yy > 0.5)).any() else float('nan'):.2f}, sinon {pr[s_ & (yy < 0.5)].mean():.2f}) | AUC {au:.2f}")
        oi.hdl.weight.copy_((w / sg)[None]); oi.hdl.bias.copy_(b0 - (w * mu / sg).sum())
    torch.save(dict(m=oi.state_dict(), cfg={**c_, "head": 2}, it=sd_["it"], base=a.ckpt), a.out); log(f"écrit : {a.out} | total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
