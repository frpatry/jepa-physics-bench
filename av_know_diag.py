"""
LE MODULE SAIT-IL QUE L'OBJET VA BOUGER À CE PAS ? (6 déc. 2026 ; bébé et module GELÉS ; seules de petites sondes linéaires sont ajustées, instruments de mesure)
Trois constructions (fond ancré relatif, facteur qui sature, 2e nombre « ça bouge maintenant ») laissent l'objet poussé à ~30 % de son amplitude, et sans frein
l'objet jamais touché part de 3.5 px : le module ne semble pas savoir, au moment de décider, si la main pousse l'objet. Ici, un pas depuis la vraie image
(instants 7 à 14, scènes de l'examen), on cherche « l'objet bouge-t-il à ce pas ? » (AUC) et « de combien ? » (R², part de l'amplitude) dans :
  son œil            : vrais latents sur les cases de l'objet et de la main (+ geste, main sentie, toucher) — ce qu'on lui DONNE ;
  geste + toucher    : les 16 nombres de condition seuls (repère : ce qu'on sait sans regarder la scène) ;
  le module, objet   : ce qu'il calcule sur les cases de l'objet (là où il décide le déplacement) ;
  le module, tout    : objet + main + moyenne de l'image ;
  ses sens imaginés  : ouïe, toucher, bras imaginés pour ce pas ;
  SA proposition     : le déplacement qu'il propose pour le groupe de l'objet (sans sonde : sa norme pour « bouge-t-il », lui-même pour « de combien »).
Sondes apprises sur la moitié des scènes, lues sur l'autre. « Près » = main à moins de 10 px du centre de l'objet (là où la question est difficile).
  python av_know_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=2000); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    from sklearn.linear_model import LogisticRegression, Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0))).to(dev); oi.load_state_dict(sd_["m"]); oi.eval()
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"LE MODULE SAIT-IL QUE L'OBJET VA BOUGER À CE PAS ? module {a.oi} (pas {sd_['it']}, fond ancré : {oi.anchor}) | {a.n} scènes à un objet, un pas depuis la vraie image, instants 7 à {T - 2}")
    K = ("eye", "cd", "mo", "ma", "sn", "pr", "y", "ok", "near", "sid"); R = {x: [] for x in K}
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
                    Zt = Z[:, t]; g = cmd[:, t + 1]; cd = torch.cat([g, g, prop[:, t], tch[:, t]], -1)
                    x = oi.inp(Zt) + oi.pos + oi.cond(cd).unsqueeze(1) + oi.kemb(torch.ones(B, dtype=torch.long, device=dev)).unsqueeze(1)
                    if oi.senses: x = x + oi.sens_in(Zs[:, :, t].flatten(1)).unsqueeze(1)
                    hf = oi.tr(x); rr = oi.flow(hf); u = F.normalize(oi.proj(Zt), dim=-1); A = torch.softmax(oi.ps.exp() * (u @ u.transpose(1, 2)), -1)
                    if oi.anchor: ow = torch.sigmoid(oi.objh(hf)); rb = oi.vmax * torch.tanh(rr / oi.vmax); grp = (A @ (ow * rb)) / (A @ ow).clamp_min(1e-3)
                    else: grp = A @ rr
                    if oi.senses:
                        aw = torch.softmax(hf @ oi.sens_q.t() / math.sqrt(hf.size(-1)), 1); pool = torch.einsum("bns,bnh->bsh", aw, hf); hm = hf.mean(1)
                        sn = torch.cat([oi.sens_out[j](torch.cat([pool[:, j], hm], -1)) for j in range(3)], -1)
                    else: sn = hf.new_zeros(B, 1)
                    Wh = FH[sl, t].to(dev); Wo = (FO[sl, t] * (FH[sl, t] < 0.1).float()).to(dev)
                    R["eye"].append(torch.cat([wavg(Zt, Wo), wavg(Zt, Wh), cd], -1).cpu()); R["cd"].append(cd.cpu()); R["mo"].append(wavg(hf, Wo).cpu()); R["ma"].append(torch.cat([wavg(hf, Wo), wavg(hf, Wh), hf.mean(1)], -1).cpu())
                    R["sn"].append(sn.cpu()); R["pr"].append((wavg(grp, Wo) * P_).cpu()); R["y"].append(POS[sl, t + 1] - POS[sl, t]); R["ok"].append((Wo.sum(1) > 0.05).cpu())
                    R["near"].append((HND[sl, t] - POS[sl, t]).norm(dim=-1) < 10); R["sid"].append(torch.arange(c0 + i, c0 + i + B))
    R = {x: torch.cat(y) for x, y in R.items()}; ok = (R["ok"] & torch.isfinite(R["y"]).all(-1)).numpy(); Y = R["y"].numpy()[ok]; dn = np.linalg.norm(Y, axis=-1); mv = dn > 0.25; near = R["near"].numpy()[ok]; sid = R["sid"].numpy()[ok]
    tr = sid % 2 == 0; te = ~tr
    log(f"   données : {time.time() - t_:.0f}s | {ok.sum()} couples (scène, instant) où l'objet est visible | il bouge (> 0.25 px) dans {mv.mean():.0%} des cas ; main près dans {near.mean():.0%} ; parmi « près », il bouge dans {mv[near].mean():.0%}")
    def auc(s_, m_): return roc_auc_score(mv[te][m_], s_[m_]) if 0 < mv[te][m_].sum() < m_.sum() else float("nan")
    def r2(pr_, m_): return 1 - ((pr_[m_] - Y[te][m_]) ** 2).sum() / ((Y[te][m_] - Y[tr].mean(0)) ** 2).sum()
    def amp(pr_, m_): yy = Y[te][m_]; return float(((pr_[m_] * yy).sum(-1) / (yy * yy).sum(-1)).mean())
    al = np.ones(te.sum(), bool); nr = near[te]; big = mv[te] & (dn[te] >= 1.0); still = ~mv[te] & nr
    log(f"\n   {'source':>22s} | bouge-t-il ? AUC : tous, main près | de combien ? R² : tous, main près | part de l'amplitude quand il bouge de ≥ 1 px | déplacement dit quand il ne bouge pas (main près)")
    for nm, key in (("son œil (donné)", "eye"), ("geste + toucher seuls", "cd"), ("le module, objet", "mo"), ("le module, tout", "ma"), ("ses sens imaginés", "sn")):
        X = R[key].numpy()[ok]
        if X.shape[1] < 2: continue
        sc_ = StandardScaler().fit(X[tr]); Xa, Xb = sc_.transform(X[tr]), sc_.transform(X[te])
        ps_ = LogisticRegression(C=0.05, max_iter=400).fit(Xa, mv[tr]).predict_proba(Xb)[:, 1]; pr_ = Ridge(alpha=30.0).fit(Xa, Y[tr]).predict(Xb)
        log(f"   {nm:>22s} | {auc(ps_, al):.2f}, {auc(ps_, nr):.2f} | {r2(pr_, al):+.2f}, {r2(pr_, nr):+.2f} | {amp(pr_, big):+.2f} | {float(np.linalg.norm(pr_[still], axis=-1).mean()):.2f} px")
    P = R["pr"].numpy()[ok][te]; pn = np.linalg.norm(P, axis=-1)
    log(f"   {'SA proposition (groupe)':>22s} | {auc(pn, al):.2f}, {auc(pn, nr):.2f} | {r2(P, al):+.2f}, {r2(P, nr):+.2f} | {amp(P, big):+.2f} | {float(pn[still].mean()):.2f} px   (sans sonde, avant le frein « chose »)")
    log("\n   lecture : « son œil » lit bien (AUC et R² hauts près de la main) mais « le module » ou « SA proposition » non ⇒ l'information lui est donnée et il la perd ou ne l'utilise pas (perte / calcul) ;\n"
        "             « son œil » lui-même lit mal près de la main ⇒ le contact n'est pas visible assez finement dans ce qu'on lui donne (entrée à revoir) ;\n"
        "             « le module » lit bien mais « SA proposition » non ⇒ il sait, et c'est la sortie (déplacement) qui n'en tire rien.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
