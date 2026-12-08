"""
LA TÊTE DE DÉPLACEMENT : RECOPIE-T-ELLE LE GESTE ? ET QUEL PLAFOND AVEC CE QU'IL SAIT DÉJÀ ? (7 déc. 2026 ; bébé et module GELÉS ; seules de petites sondes
linéaires sont ajustées, instruments de mesure)
av_know_diag : le module sait si l'objet va bouger (AUC 0.97) et à peu près de combien (R² +0.5), mais SA proposition de déplacement ne s'en sert pas (AUC 0.69).
  CONTRÔLE 1 (un pas depuis la vraie image) : sa proposition, lue sur la main, l'objet poussé, l'objet immobile et le fond, comparée au VRAI pas de la main et au
     vrai pas de l'objet. Si elle vaut « le pas de la main » partout, la tête ne fait que recopier le geste et seul le frein « chose » choisit qui bouge.
  CONTRÔLE 2 (imagination pas à pas enchaînée, comme l'examen) : on remplace le pas de l'objet par ce que des sondes linéaires lisent dans le module À CHAQUE PAS
     (sur ce qu'il vient d'imaginer) : « de combien » (sonde → déplacement), et « bouge » (sonde → 0..1) × SA proposition sans le frein « chose ».
     Sondes apprises sur la moitié des scènes (un pas depuis la vraie image), imagination mesurée sur l'AUTRE moitié. Repères : tel quel, vrai déplacement.
     Où est l'objet à chaque pas (pour lire le module sur ses cases) : masque du monde = instrument de mesure.
  python av_head_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag

VAR = (("tel quel", None), ("sonde « de combien »", "amt"), ("sonde « bouge » × SA proposition", "gate"), ("vrai déplacement", "true"))
BINS = (("jamais touché (immobile)", 0.0, 0.3), ("déplacé de 0.5–2 px", 0.5, 2.0), ("déplacé de 2–4 px", 2.0, 4.0), ("déplacé de 4–8 px", 4.0, 8.0), ("déplacé de > 8 px", 8.0, 1e9))
wavg = lambda f, W: (f * W.unsqueeze(-1)).sum(1) / W.sum(1, keepdim=True).clamp_min(1e-6)


def sens_of(oi, hf):
    aw = torch.softmax(hf @ oi.sens_q.t() / math.sqrt(hf.size(-1)), 1); pool = torch.einsum("bns,bnh->bsh", aw, hf); hm = hf.mean(1)
    return torch.cat([oi.sens_out[j](torch.cat([pool[:, j], hm], -1)) for j in range(3)], -1)


def feat(oi, hf, Wo, Wh):
    x = [wavg(hf, Wo), wavg(hf, Wh), hf.mean(1)]
    if oi.senses: x.append(sens_of(oi, hf))
    return torch.cat(x, -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=2000)
    p.add_argument("--tk", type=str, default="7:1,7:4,7:8,3:12"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    from sklearn.linear_model import LogisticRegression, Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0))).to(dev); oi.load_state_dict(sd_["m"]); oi.eval()
    assert oi.anchor, "ce contrôle n'a de sens que pour un module à fond ancré (--anchor 1, 2 ou 3)"
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; TK = [tuple(int(x) for x in y.split(":")) for y in a.tk.split(",")]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"LA TÊTE DE DÉPLACEMENT : RECOPIE-T-ELLE LE GESTE ? QUEL PLAFOND ? module {a.oi} (pas {sd_['it']}, fond ancré : {oi.anchor}) | {a.n} scènes à un objet")

    def chunks():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
            fc = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf).astype(np.float32))
            FO, FH = fc[:, :, 0], fc[:, :, -1]; POS = torch.from_numpy(w0["POS"][:, :, 0] * H).float(); HND = torch.from_numpy(w0["HAND"] * H).float(); b = to_torch(to_np([w0])); del w0, MK
            for i in range(0, nc, 125):
                sl = slice(i, i + 125); tok, cmd = to_tok0({k_: x[sl] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
                za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,)); cmd = cmd.float()
                yield dict(B=B, sid=torch.arange(c0 + i, c0 + i + B), FO=FO[sl], FH=FH[sl], POS=POS[sl], HND=HND[sl], cmd=cmd, Z=za[:, :nv].view(B, T, npf, d), prop=tok[:, nv + 2 * T:, :4].float(),
                           tch=tok[:, nv + T:nv + 2 * T, :8].float(), Zs=za[:, nv:nv + 3 * T].view(B, 3, T, d))

    # ---------- un pas depuis la vraie image : sa proposition (contrôle 1) et de quoi ajuster les sondes (contrôle 2)
    K = ("x", "po", "ph", "pb", "rb", "y", "h", "ok", "near", "sid"); R = {x: [] for x in K}
    with torch.no_grad():
        for c in chunks():
            B = c["B"]
            for t in range(3, T - 1):
                Zt = c["Z"][:, t]; g = c["cmd"][:, t + 1]; cd = torch.cat([g, g, c["prop"][:, t], c["tch"][:, t]], -1)
                x = oi.inp(Zt) + oi.pos + oi.cond(cd).unsqueeze(1) + oi.kemb(torch.ones(B, dtype=torch.long, device=dev)).unsqueeze(1)
                if oi.senses: x = x + oi.sens_in(c["Zs"][:, :, t].flatten(1)).unsqueeze(1)
                hf = oi.tr(x); rr = oi.flow(hf); u = F.normalize(oi.proj(Zt), dim=-1); A = torch.softmax(oi.ps.exp() * (u @ u.transpose(1, 2)), -1)
                ow = torch.sigmoid(oi.objh(hf)); rb = oi.vmax * torch.tanh(rr / oi.vmax); grp = (A @ (ow * rb)) / (A @ ow).clamp_min(1e-3)
                fo, fh = c["FO"][:, t], c["FH"][:, t]; Wh = fh.to(dev); Wo = (fo * (fh < 0.1).float()).to(dev); Wb = ((fo < 0.02) & (fh < 0.02)).float().to(dev)
                R["x"].append(feat(oi, hf, Wo, Wh).cpu()); R["po"].append((wavg(grp, Wo) * P_).cpu()); R["ph"].append((wavg(grp, Wh) * P_).cpu()); R["pb"].append((wavg(grp, Wb) * P_).cpu()); R["rb"].append((wavg(rb, Wb) * P_).cpu())
                R["y"].append(c["POS"][:, t + 1] - c["POS"][:, t]); R["h"].append(c["HND"][:, t + 1] - c["HND"][:, t]); R["ok"].append((Wo.sum(1) > 0.05).cpu())
                R["near"].append((c["HND"][:, t] - c["POS"][:, t]).norm(dim=-1) < 10); R["sid"].append(c["sid"])
    R = {x: torch.cat(y) for x, y in R.items()}; ok = (R["ok"] & torch.isfinite(R["y"]).all(-1) & torch.isfinite(R["h"]).all(-1)).numpy()
    Y = R["y"].numpy()[ok]; Hs = R["h"].numpy()[ok]; PO, PH, PB, RB = (R[x].numpy()[ok] for x in ("po", "ph", "pb", "rb")); dn = np.linalg.norm(Y, axis=-1); near = R["near"].numpy()[ok]; sid = R["sid"].numpy()[ok]
    nrm = lambda x: np.linalg.norm(x, axis=-1); cosm = lambda x, y: float(((x * y).sum(-1) / (nrm(x) * nrm(y) + 1e-6)).mean())
    push = dn >= 1.0; st_n = (dn < 0.1) & near; st_f = (dn < 0.1) & ~near; hm_ = nrm(Hs) > 0.2
    log(f"   données : {time.time() - t_:.0f}s | {ok.sum()} couples (scène, instant), instants 3 à {T - 2} | objet poussé (≥ 1 px) : {push.mean():.0%} ; immobile main près : {st_n.mean():.0%} ; immobile main loin : {st_f.mean():.0%}")
    log(f"\n=== CONTRÔLE 1 : sa proposition (moyenne du groupe, AVANT le frein « chose »), en px par pas | vrai pas de la main : {nrm(Hs).mean():.2f} px")
    log(f"   {'où':>30s} |    n | proposition | vrai pas de l'objet | vrai pas de la main | direction : avec la main, avec l'objet")
    for nm, s_, X in (("sur la MAIN", hm_, PH), ("objet POUSSÉ (≥ 1 px)", push & hm_, PO), ("objet IMMOBILE, main près", st_n & hm_, PO), ("objet IMMOBILE, main loin", st_f & hm_, PO), ("FOND (moyenne du groupe)", hm_, PB), ("FOND (brut, avant groupe)", hm_, RB)):
        if s_.sum() < 10: log(f"   {nm:>30s} | {int(s_.sum()):4d} | trop peu"); continue
        co = f"{cosm(X[s_], Y[s_]):+.2f}" if "POUSSÉ" in nm else "  —  "
        log(f"   {nm:>30s} | {int(s_.sum()):4d} | {nrm(X[s_]).mean():7.2f} px | {dn[s_].mean():7.2f} px | {nrm(Hs[s_]).mean():7.2f} px | {cosm(X[s_], Hs[s_]):+.2f}, {co}")
    Xl = np.stack([Hs.reshape(-1), Y.reshape(-1)], 1); co_, *_ = np.linalg.lstsq(Xl, PO.reshape(-1), rcond=None); tot = (PO ** 2).sum()
    eh = 1 - ((PO - Hs * (PO * Hs).sum() / (Hs * Hs).sum()) ** 2).sum() / tot; ey = 1 - ((PO - Y * (PO * Y).sum() / max((Y * Y).sum(), 1e-9)) ** 2).sum() / tot; eb = 1 - ((PO.reshape(-1) - Xl @ co_) ** 2).sum() / tot
    log(f"   sa proposition sur l'objet ≈ {co_[0]:+.2f} × pas de la main {co_[1]:+.2f} × vrai pas de l'objet | part expliquée : par la main seule {eh:.0%}, par l'objet seul {ey:.0%}, par les deux {eb:.0%}")
    log("   lecture : proposition ≈ pas de la main partout (objet immobile et fond compris), direction avec la main ≈ +1 ⇒ la tête recopie le geste, elle ne décide pas qui bouge ;\n"
        "             proposition nette sur l'objet poussé et faible sur l'immobile ⇒ la tête décide déjà, le manque est ailleurs (frein, moyenne du groupe).")

    # ---------- sondes (moitié des scènes), puis imagination enchaînée sur l'autre moitié
    X = R["x"].numpy()[ok]; tr = sid % 2 == 0; te = ~tr; mv = dn > 0.25; sc_ = StandardScaler().fit(X[tr]); Xa, Xb = sc_.transform(X[tr]), sc_.transform(X[te])
    lg = LogisticRegression(C=0.05, max_iter=400).fit(Xa, mv[tr]); rg = Ridge(alpha=30.0).fit(Xa, Y[tr]); ps_ = lg.predict_proba(Xb)[:, 1]; pr_ = rg.predict(Xb); big = push[te]
    log(f"\n=== CONTRÔLE 2 : sondes lues sur le module (objet + main + image + sens imaginés, {X.shape[1]} nombres), scènes jamais vues par les sondes : bouge-t-il ? AUC {roc_auc_score(mv[te], ps_):.2f} | "
        f"de combien ? R² {1 - ((pr_ - Y[te]) ** 2).sum() / ((Y[te] - Y[tr].mean(0)) ** 2).sum():+.2f} | part de l'amplitude (≥ 1 px) {float(((pr_[big] * Y[te][big]).sum(-1) / (Y[te][big] ** 2).sum(-1)).mean()):+.2f} | sondes : {time.time() - t_:.0f}s")
    tt = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev); mu, sg = tt(sc_.mean_), tt(sc_.scale_); wl, bl = tt(lg.coef_[0]), float(lg.intercept_[0]); wr, br = tt(rg.coef_), tt(rg.intercept_)
    cap = []; hk = oi.tr.register_forward_hook(lambda m_, i_, o_: cap.append(o_))
    Rr = {(tk, vn): {x: [] for x in ("di", "em", "hi")} for tk in TK for vn, _ in VAR}; G = {tk: {x: [] for x in ("dt", "ht", "es", "ec", "ok")} for tk in TK}
    avg = lambda x, M: (x * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp_min(1) if x.dim() == 3 else (x * M).sum(1) / M.sum(1).clamp_min(1)
    with torch.no_grad():
        for c in chunks():
            B = c["B"]; FO, FH, POS, HND, Z = c["FO"], c["FH"], c["POS"], c["HND"], c["Z"]; odd = c["sid"] % 2 == 1
            for tk in TK:
                t, k = tk; fo, fh = FO[:, t], FH[:, t]; core = ((fo >= 0.5) & (fh < 0.1)).float(); hc = (fh >= 0.5).float(); og = ((fo >= 0.25) & (fh < 0.1)).to(dev).unsqueeze(-1)
                step = (POS[:, t + 1:t + k + 1] - POS[:, t:t + k]).to(dev); WO = (FO[:, t:t + k] * (FH[:, t:t + k] < 0.1).float()).to(dev); WH = FH[:, t:t + k].to(dev)
                ev = (((fo >= 0.1) | (FO[:, t + k] >= 0.1)) & (fh < 0.02) & (FH[:, t + k] < 0.02)).float(); sn = c["Zs"][:, :, t] if oi.senses else None
                err = lambda q: avg((q - Z[:, t + k]).abs().mean(-1).cpu(), ev)
                oi.dp_hook = None; p0 = oi.roll(Z[:, t], c["cmd"], c["prop"], c["tch"], t, k, zero_flow=True, sens=sn)[0][-1]
                G[tk]["dt"].append(POS[:, t + k] - POS[:, t]); G[tk]["ht"].append(HND[:, t + k] - HND[:, t]); G[tk]["es"].append(err(p0)); G[tk]["ec"].append(err(Z[:, t])); G[tk]["ok"].append((core.sum(1) > 0) & (ev.sum(1) > 0) & odd)
                for vn, mode in VAR:
                    def hook(j, dP, qf, grp, mode=mode):
                        if mode == "true": return torch.where(og, (step[:, j - 1] / P_)[:, None].expand_as(dP), dP)
                        xs = (feat(oi, cap[-1], WO[:, j - 1], WH[:, j - 1]) - mu) / sg                       # ce que le module calcule À CE PAS, sur ce qu'il vient d'imaginer
                        if mode == "amt": return torch.where(og, ((xs @ wr.t() + br) / P_)[:, None].expand_as(dP), dP)
                        return torch.where(og, torch.sigmoid(xs @ wl + bl)[:, None, None] * grp, dP)
                    oi.dp_hook = hook if mode else None; cap.clear()
                    pl, f, _, _ = oi.roll(Z[:, t], c["cmd"], c["prop"], c["tch"], t, k, sens=sn); f = f.cpu() * P_; r = Rr[(tk, vn)]
                    r["di"].append(avg(f, core)); r["hi"].append(avg(f, hc)); r["em"].append(err(pl[-1]))
                oi.dp_hook = None
    hk.remove(); log(f"   imagination : {time.time() - t_:.0f}s")
    for tk in TK:
        t, k = tk; g = {x: torch.cat(y) for x, y in G[tk].items()}; dnn = g["dt"].norm(dim=-1); hn = g["ht"].norm(dim=-1)
        log(f"\n=== image {t} -> {t + k} ({k} pas enchaînés) | main : vrai {float(hn[g['ok']].mean()):.2f} px")
        for vn, _ in VAR:
            r = {x: torch.cat(y) for x, y in Rr[(tk, vn)].items()}
            log(f"   --- {vn}")
            for nm, lo, hi in BINS:
                s_ = g["ok"] & (dnn >= lo) & (dnn < hi); n_ = int(s_.sum())
                if n_ < 10: log(f"      {nm:>26s} | n={n_:4d} | trop peu"); continue
                di, dt = r["di"][s_], g["dt"][s_]; es, em = float(g["es"][s_].mean()), float(r["em"][s_].mean())
                if lo == 0.0: log(f"      {nm:>26s} | n={n_:4d} | vrai {float(dnn[s_].mean()):5.2f} px | imaginé {float(di.norm(dim=-1).mean()):5.2f} px | erreur latente : recopier + horloge {es:.3f} | CETTE VARIANTE {em:.3f} ({em / es - 1:+.0%})"); continue
                log(f"      {nm:>26s} | n={n_:4d} | vrai {float(dnn[s_].mean()):5.2f} px | imaginé {float(di.norm(dim=-1).mean()):5.2f} px = {float(di.norm(dim=-1).mean()) / float(dnn[s_].mean()):.0%} | cos {float(F.cosine_similarity(di, dt, dim=-1).mean()):+.2f} "
                    f"| erreur de déplacement {float((di - dt).norm(dim=-1).mean()):5.2f} | erreur latente : recopier + horloge {es:.3f} | CETTE VARIANTE {em:.3f} ({em / es - 1:+.0%})")
    log("\n   lecture : une sonde amène l'objet poussé à ≥ 50 % de son amplitude, garde la direction (≥ 0.80), laisse l'immobile sous 0.5 px ET baisse l'erreur latente ⇒ ce qu'il sait suffit :\n"
        "             une tête de déplacement qui s'en sert (« bouge » × direction, lisant les sens imaginés) vaut un essai court ;\n"
        "             les sondes restent près de « tel quel » ⇒ ce qu'il sait en imaginant ne suffit pas (le savoir se perd après le 1er pas, ou « de combien » est trop flou) : revoir l'entrée avant la tête.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
