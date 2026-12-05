"""
POURQUOI L'IMAGINATION NE FAIT-ELLE QUE LA MOITIÉ DU DÉPLACEMENT ? (5 déc. 2026 ; bébé GELÉ, sans entraînement)
av_noise_diag : pour les poussées ≥ 2 px le signal est net dans les cibles ; c'est l'imagination qui n'en reproduit que ~45 %. Trois explications à séparer,
sur les MÊMES scènes que l'examen de l'entraînement (instruments : positions, masques et contacts du monde ; rapport = déplacement imaginé projeté sur le vrai ÷ vrai) :
 (1) MOITIÉ PARTOUT ou TOUT OU RIEN ?  répartition du rapport scène par scène (pas la moyenne) ;
 (2) PERDU À CHAQUE PAS ou EN ENCHAÎNANT ?  enchaîné (il repart de son image imaginée) contre pas à pas depuis la VRAIE image de chaque instant (somme des pas) ;
 (3) EST-CE LA MAIN QUI N'ARRIVE PAS ?  la main imaginée (même comparaison), l'objet selon que le contact existe au départ ou arrive plus tard, et selon que
     la main imaginée s'approche de l'objet autant que la vraie.
 (0) contrôle de l'instrument : l'examen moyenne le déplacement sur les cases « cœur d'objet » ; une scène sans case de cœur y compte pour 0.
  python av_prudent_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=3000); p.add_argument("--tk", type=str, default="7:8,3:12"); p.add_argument("--oi", type=str, default="", help="module d'imagination entraîné à part (av_objimag.py --out), à la place de celui du bébé")
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); m.eval(); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; oi = m.oi
    if a.oi:
        from av_objimag import ObjImag
        sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]; oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0))).to(dev)
        oi.load_state_dict(sd_["m"]); oi.eval(); print(f"module d'imagination : {a.oi} (pas {sd_['it']}, fond ancré : {oi.anchor}, flou libre : {oi.blur})", flush=True)
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0))
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"POURQUOI LA MOITIÉ DU DÉPLACEMENT ? (bébé gelé, pas {ck['state']['it']}) : {a.n} scènes à un objet, celles de l'examen (tailles 1 et {sc})")
    tks = [tuple(int(x) for x in s_.split(":")) for s_ in a.tk.split(",")]
    R = {tk: {x: [] for x in ("POS", "HND", "TCH", "dc", "hc", "ds", "hs", "dcore", "ncore", "vo", "vh")} for tk in tks}
    wavg = lambda f, W: (f * W.unsqueeze(-1)).sum(1) / W.sum(1, keepdim=True).clamp_min(1e-6)
    with torch.no_grad():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
            fc = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf).astype(np.float32))
            FO, FH = fc[:, :, 0], fc[:, :, -1]; POS = torch.from_numpy(w0["POS"][:, :, 0] * H).float(); HND = torch.from_numpy(w0["HAND"] * H).float(); TCH = torch.from_numpy(np.abs(w0["TOUCH"]).sum(-1) > 0)
            b = to_torch(to_np([w0])); del w0, MK
            for i in range(0, nc, 125):
                sl = slice(i, i + 125); tok, cmd = to_tok0({k_: x[sl] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
                za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
                Z = za[:, :nv].view(B, T, npf, d); prop = tok[:, nv + 2 * T:, :4]; tch = tok[:, nv + T:nv + 2 * T, :8]; Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d); sn = lambda t: Zs[:, :, t] if oi.senses else None
                for t, k in tks:
                    Wo = FO[sl] * (FH[sl] < 0.1).float(); Wh = FH[sl]; r = R[(t, k)]
                    FJ = [oi.roll(Z[:, t], cmd, prop, tch, t, j, sens=sn(t))[1].cpu() * P_ for j in range(1, k + 1)]            # enchaîné : déplacement cumulé des grains après j pas
                    S1 = [oi.roll(Z[:, t + j], cmd, prop, tch, t + j, 1, sens=sn(t + j))[1].cpu() * P_ for j in range(k)]       # pas à pas : un pas depuis la VRAIE image t+j
                    r["dc"].append(torch.stack([wavg(f, Wo[:, t]) for f in FJ], 1)); r["hc"].append(torch.stack([wavg(f, Wh[:, t]) for f in FJ], 1))
                    r["ds"].append(torch.stack([wavg(S1[j], Wo[:, t + j]) for j in range(k)], 1)); r["hs"].append(torch.stack([wavg(S1[j], Wh[:, t + j]) for j in range(k)], 1))
                    core = ((FO[sl, t] >= 0.5) & (FH[sl, t] < 0.1)).float(); r["dcore"].append((FJ[-1] * core.unsqueeze(-1)).sum(1) / core.sum(1, keepdim=True).clamp_min(1)); r["ncore"].append(core.sum(1))
                    r["vo"].append(torch.stack([Wo[:, t + j].sum(1) > 0.05 for j in range(k)], 1)); r["vh"].append(torch.stack([Wh[:, t + j].sum(1) > 0.05 for j in range(k)], 1))
                    r["POS"].append(POS[sl, t:t + k + 1]); r["HND"].append(HND[sl, t:t + k + 1]); r["TCH"].append(TCH[sl, t:t + k + 1])
    log(f"   données : {time.time() - t_:.0f}s")
    proj = lambda x, D: (x * D).sum(-1) / (D * D).sum(-1).clamp_min(1e-6)
    qs = lambda x: " ".join(f"{float(torch.quantile(x, q)):+5.2f}" for q in (0.1, 0.25, 0.5, 0.75, 0.9)) if len(x) else "—"
    mean = lambda x: float(x.mean()) if len(x) else float("nan")
    BINS = (("0.5–2 px", 0.5, 2), ("2–4 px", 2, 4), ("4–8 px", 4, 8), ("> 8 px", 8, 99))
    for t, k in tks:
        r = {x: torch.cat(y) for x, y in R[(t, k)].items()}; POS, HND, TCH = r["POS"], r["HND"], r["TCH"]
        D = POS[:, k] - POS[:, 0]; dn = D.norm(dim=-1); ok = torch.isfinite(dn) & r["vo"][:, 0]; dc, ds = r["dc"][:, -1], r["ds"].sum(1)
        log(f"\n================ présent = image {t}, horizon {k} pas ================")
        log("(0) CONTRÔLE DE L'INSTRUMENT — l'examen : moyenne du déplacement sur les cases de cœur ; ici : moyenne pondérée par la part d'objet de chaque case")
        for nm, lo, hi in BINS:
            s_ = ok & (dn >= lo) & (dn < hi)
            if int(s_.sum()) < 10: continue
            log(f"   {nm:>9s} | n={int(s_.sum()):4d} | vrai {mean(dn[s_]):5.2f} px | façon examen : imaginé {mean(r['dcore'][s_].norm(dim=-1)):5.2f} px = {mean(r['dcore'][s_].norm(dim=-1)) / mean(dn[s_]):.0%} "
                f"(scènes SANS case de cœur, comptées 0 : {mean((r['ncore'][s_] == 0).float()):.0%}) | pondéré : {mean(dc[s_].norm(dim=-1)):5.2f} px = {mean(dc[s_].norm(dim=-1)) / mean(dn[s_]):.0%} | "
                f"avec case de cœur seulement : {mean(r['dcore'][s_ & (r['ncore'] > 0)].norm(dim=-1)) / max(1e-6, mean(dn[s_ & (r['ncore'] > 0)])):.0%}")
        st_ = ok & (dn < 0.3); log(f"   objet jamais déplacé | n={int(st_.sum()):4d} | dérive enchaînée {mean(dc[st_].norm(dim=-1)):.2f} px | somme des pas à pas {mean(ds[st_].norm(dim=-1)):.2f} px")
        log("\n(1) MOITIÉ PARTOUT ou TOUT OU RIEN ? — rapport imaginé ÷ vrai (projeté sur la vraie direction), scène par scène, enchaîné")
        log(f"   {'':>9s} |    n | moyenne | 10 %   25 %  médiane 75 %  90 % des scènes | presque rien (< 0.2) | entre deux | presque tout (> 0.7)")
        for nm, lo, hi in BINS:
            s_ = ok & (dn >= lo) & (dn < hi); x = proj(dc[s_], D[s_])
            if len(x) < 10: continue
            log(f"   {nm:>9s} | {len(x):4d} | {mean(x):+7.2f} | {qs(x)}        | {mean((x < 0.2).float()):20.0%} | {mean(((x >= 0.2) & (x <= 0.7)).float()):10.0%} | {mean((x > 0.7).float()):.0%}")
        log("\n(2) PERDU À CHAQUE PAS ou EN ENCHAÎNANT ? — objet : enchaîné | somme des pas à pas depuis la vraie image | un pas isolé, quand l'objet bouge vraiment de ≥ 0.5 px dans ce pas")
        dstep = POS[:, 1:] - POS[:, :-1]; mv1 = (dstep.norm(dim=-1) >= 0.5) & r["vo"] & ok[:, None]; x1 = proj(r["ds"], dstep)[mv1]
        for nm, lo, hi in BINS:
            s_ = ok & (dn >= lo) & (dn < hi)
            if int(s_.sum()) < 10: continue
            log(f"   {nm:>9s} | enchaîné {mean(proj(dc[s_], D[s_])):+.2f} (médiane {float(proj(dc[s_], D[s_]).median()):+.2f}) | pas à pas {mean(proj(ds[s_], D[s_])):+.2f} (médiane {float(proj(ds[s_], D[s_]).median()):+.2f})")
        log(f"   un pas isolé (n={len(x1)}, vrai {mean(dstep.norm(dim=-1)[mv1]):.2f} px) : rapport moyen {mean(x1):+.2f} | 10 % 25 % médiane 75 % 90 % : {qs(x1)} | presque rien {mean((x1 < 0.2).float()):.0%}, presque tout {mean((x1 > 0.7).float()):.0%}")
        first = mv1 & ~torch.cat([torch.zeros(len(mv1), 1, dtype=torch.bool), (dstep.norm(dim=-1) >= 0.5)[:, :-1]], 1); nxt = mv1 & ~first
        log(f"   un pas isolé — 1er pas où l'objet se met à bouger : {mean(proj(r['ds'], dstep)[first]):+.2f} (n={int(first.sum())}) | pas suivants (il bougeait déjà) : {mean(proj(r['ds'], dstep)[nxt]):+.2f} (n={int(nxt.sum())})")
        log("\n(3) EST-CE LA MAIN QUI N'ARRIVE PAS ?")
        Dh = HND[:, k] - HND[:, 0]; hn = Dh.norm(dim=-1); sh = (hn >= 2) & r["vh"][:, 0]; hstep = HND[:, 1:] - HND[:, :-1]; mh1 = (hstep.norm(dim=-1) >= 0.5) & r["vh"]; xh = proj(r["hs"], hstep)[mh1]
        log(f"   MAIN (déplacée de ≥ 2 px, n={int(sh.sum())}, vrai {mean(hn[sh]):.2f} px) : enchaîné {mean(proj(r['hc'][:, -1][sh], Dh[sh])):+.2f} (médiane {float(proj(r['hc'][:, -1][sh], Dh[sh]).median()):+.2f}) | "
            f"pas à pas {mean(proj(r['hs'].sum(1)[sh], Dh[sh])):+.2f} | un pas isolé (n={len(xh)}) {mean(xh):+.2f}, 10 % 25 % médiane 75 % 90 % : {qs(xh)}")
        log("   main enchaînée, rapport cumulé après j pas : " + "  ".join(f"j={j + 1} {mean(proj(r['hc'][:, j][sh], (HND[:, j + 1] - HND[:, 0])[sh])[(HND[:, j + 1] - HND[:, 0])[sh].norm(dim=-1) >= 1]):+.2f}" for j in range(k)))
        push = ok & (dn >= 2); tc = TCH[:, :k + 1].float(); fc_ = torch.where(tc.any(1), tc.argmax(1), torch.full((len(tc),), 99))
        log(f"   OBJET poussé de ≥ 2 px (n={int(push.sum())}) selon le moment du 1er contact senti :")
        for nm, lo, hi in (("déjà au contact au départ", 0, 0), ("contact aux pas 1–3", 1, 3), (f"contact aux pas 4–{k}", 4, k), ("aucun contact senti", 99, 99)):
            s_ = push & (fc_ >= lo) & (fc_ <= hi)
            if int(s_.sum()) < 10: log(f"      {nm:>26s} | n={int(s_.sum()):4d} | trop peu"); continue
            x = proj(dc[s_], D[s_]); log(f"      {nm:>26s} | n={int(s_.sum()):4d} | vrai {mean(dn[s_]):5.2f} px | enchaîné {mean(x):+.2f} (médiane {float(x.median()):+.2f}, presque rien {mean((x < 0.2).float()):.0%}, presque tout {mean((x > 0.7).float()):.0%}) | pas à pas {mean(proj(ds[s_], D[s_])):+.2f}")
        hi_ = HND[:, :1] + r["hc"]; oi_ = POS[:, :1] + r["dc"]; d_im = (hi_ - oi_).norm(dim=-1).amin(1); d_re = (HND[:, 1:] - POS[:, 1:]).norm(dim=-1).amin(1); d0 = (HND[:, 0] - POS[:, 0]).norm(dim=-1)
        far = push & (d0 > d_re + 2)                                             # scènes où la vraie main a dû S'APPROCHER de l'objet pour le pousser
        log(f"   poussées où la main devait d'abord s'approcher (n={int(far.sum())}) : distance main–objet au départ {mean(d0[far]):.1f} px | au plus près, VRAIE {mean(d_re[far]):.1f} px | au plus près, IMAGINÉE {mean(d_im[far]):.1f} px")
        for nm, s_ in (("main imaginée arrivée aussi près (à 1.5 px près)", far & (d_im <= d_re + 1.5)), ("main imaginée restée plus loin", far & (d_im > d_re + 1.5))):
            if int(s_.sum()) < 10: log(f"      {nm:>48s} | n={int(s_.sum()):4d} | trop peu"); continue
            x = proj(dc[s_], D[s_]); log(f"      {nm:>48s} | n={int(s_.sum()):4d} | objet : enchaîné {mean(x):+.2f} (médiane {float(x.median()):+.2f}) | pas à pas {mean(proj(ds[s_], D[s_])):+.2f}")
    log("\n   lecture : (1) médiane ≈ moyenne ≈ 0.5 et peu d'extrêmes ⇒ il rétrécit chaque poussée (prudence) ; deux paquets ⇒ il ne sait pas SI ça touche ;\n"
        "             (2) pas à pas ≈ 1 et enchaîné ≈ 0.5 ⇒ un pas isolé est bon, c'est l'enchaînement qui perd ; pas isolé déjà ≈ 0.5 ⇒ perdu à chaque pas ;\n"
        "             (3) main ≪ 1, ou objet bien poussé seulement quand la main imaginée arrive ⇒ corriger la main d'abord.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
