"""
LE DÉPLACEMENT DE L'OBJET EST-IL DANS SES AUTRES SENS ? (16 déc. 2026, idée user : la main s'apprend par le bras et les sensations, l'objet surtout par la vue).
Sur de VRAIS films (aucune imagination, aucun entraînement du bébé) : retrouve-t-on le déplacement de l'objet entre l'image t0 et l'image t0+h SANS la vue,
à partir du toucher (peau à 4 côtés : choc, appui), du bras et du son ? Instruments seulement (petits lecteurs appris sur la moitié des films, jugés sur l'autre).
  1. formule physique (repère) : somme des pas de la main pendant qu'elle sent un appui ;
  2. petit lecteur sur les signaux bruts : toucher + bras ; puis + son ; puis toucher seul, bras seul, son seul ;
  3. petit lecteur sur les LATENTS de l'œil, sens seulement (ouïe, toucher, bras encodés SANS aucune case d'image) ;
  repères : lecteur sur la vue (vraies cases de l'image d'arrivée, plafond) ; dire « n'a pas bougé » (plancher).
  python av_sens_obj.py --ckpt .../bebe5loc_0e_70k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume_fin import cell_fit
from av_trou_train import wrap


def fit(X, Y, tr, dev, steps=4000):                                  # petit lecteur (instrument) : X -> Y, appris sur les films « tr »
    X = X.float().flatten(1); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xn = ((X - mu) / sd).to(dev); Yd = Y.to(dev); it = torch.nonzero(tr)[:, 0].to(dev)
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    for i in range(steps):
        ix = it[torch.randint(0, len(it), (512,), device=dev)]; loss = F.smooth_l1_loss(net(Xn[ix]), Yd[ix]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(Xn).cpu()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--lots", type=int, default=32); p.add_argument("--t0", type=int, default=3); p.add_argument("--hs", type=str, default="4,8"); p.add_argument("--vary", type=float, default=0.5); p.add_argument("--pred", type=str, default="", help="une imagination (.pt) : le même lecteur est passé sur les sens qu'elle IMAGINE avec les vrais gestes (images t0+1..t0+8)")
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); t0 = a.t0; HS = tuple(int(x) for x in a.hs.split(","))
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0)), "vary": a.vary}
    MOD = {}
    if a.pred: pk = torch.load(a.pred, map_location=dev, weights_only=False); pm = wrap(baby.pred, d).to(dev); pm.load_state_dict(pk["pred"]); pm.eval(); MOD = {"imagination entraînée": pm, "imagination d'origine": wrap(baby.pred, d).to(dev).eval()}
    ti0 = np.where((fr > t0) & (fr <= t0 + 8))[0]; ci0 = np.where(fr <= t0)[0]; sn = md[ti0] != 0; ZF = []; ZI = {(m_, g_): [] for m_ in MOD for g_ in ("ses gestes", "gestes d'un autre")}   # sens des images t0+1..t0+8 : vrais (ZF), imaginés (ZI)
    hm = max(HS); si0 = np.where(md != 0)[0]                         # tous les jetons des SENS (aucune case d'image)
    TC, PR, AU, HA, PO, ZS = [], [], [], [], [], []; ZV = {h: [] for h in (0,) + HS}
    log(f"LE DÉPLACEMENT DE L'OBJET DANS SES AUTRES SENS : vrais films, de l'image {t0} à l'image {t0}+h, monde {we} | {time.time() - t_:.0f}s")
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        TC.append(torch.from_numpy(w0["TOUCH"]).float()); PR.append(torch.from_numpy(w0["PROP"]).float()); AU.append(torch.from_numpy(w0["A"]).float().flatten(2)); HA.append(torch.from_numpy(w0["HAND"] * H).float()); PO.append(torch.from_numpy(w0["POS"][:, :, 0] * H).float())
        for i in range(0, 250, 50):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                tok, cmd = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); si = torch.from_numpy(si0).to(dev).expand(B, -1)
                zs = F.layer_norm(tgt(_gather(tok, si), si).float(), (d,)); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,))
                ZF.append(z[:, ti0[sn]].half().cpu())
                if MOD:
                    ci = torch.from_numpy(ci0).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1); ctx = baby.context(_gather(tok, ci), ci)
                    for g_, cm in (("ses gestes", cmd), ("gestes d'un autre", torch.roll(cmd, 1, 0))):
                        c3 = torch.cat([cm, torch.zeros_like(cm[..., :1])], -1); c3[:, :t0 + 1, :2] = cmd[:, :t0 + 1]
                        for m_, pq in MOD.items(): ZI[(m_, g_)].append(pq(ctx, ti, c3, ci).float()[:, torch.from_numpy(sn).to(dev)].half().cpu())
            ZS.append(zs.half().cpu())
            for h in ZV: ZV[h].append(z[:, (md == 0) & (fr == t0 + h)].half().cpu())
        if (c0 + 1) % 8 == 0: log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    TC, PR, AU, HA, PO, ZS = (torch.cat(x) for x in (TC, PR, AU, HA, PO, ZS)); ZV = {h: torch.cat(x) for h, x in ZV.items()}; n_ = len(PO)
    ok = torch.isfinite(PO).all(-1).all(-1) & torch.isfinite(HA).all(-1).all(-1); tr = (torch.arange(n_) < n_ // 2) & ok; te = (torch.arange(n_) >= n_ // 2) & ok
    log(f"{n_} films ; toucher {tuple(TC.shape[1:])}, bras {tuple(PR.shape[1:])}, son {tuple(AU.shape[1:])} par film ; lecteurs appris sur {int(tr.sum())} films, jugés sur {int(te.sum())} | {time.time() - t_:.0f}s")
    fo = cell_fit(torch.cat([ZV[h][tr] for h in ZV]), torch.cat([PO[tr, t0 + h] for h in ZV]), d, npf, dev)   # la vue (plafond) : vraies cases d'une image -> position de l'objet
    def line(nm, di, dr, m):
        nr = dr[m].norm(dim=-1); cs = F.cosine_similarity(di[m], dr[m], dim=-1)[nr > 0.5]
        return f"      {nm:>78s} : déplacement lu {float(di[m].norm(dim=-1).mean()):4.1f} px (réel {float(nr.mean()):4.1f}) | part du vrai déplacement {float((di[m] * dr[m]).sum() / (dr[m] ** 2).sum().clamp_min(1e-6)):+5.0%} | direction {float(cs.mean()) if len(cs) else float('nan'):+.2f} | erreur {float((di[m] - dr[m]).norm(dim=-1).mean()):4.1f} px"
    for h in HS:
        f = t0 + h; g = slice(t0, f + 1); dr = PO[:, f] - PO[:, t0]; mv = dr.norm(dim=-1); app = (TC[:, t0 + 1:f + 1, 1::2].sum(-1) > 0).float()        # appui senti à chaque image
        form = ((HA[:, t0 + 1:f + 1] - HA[:, t0:f]) * app[..., None]).sum(1)                                                                     # somme des pas de la main pendant l'appui
        sg = torch.from_numpy((fr[si0] >= t0) & (fr[si0] <= f)); zsh = ZS[:, sg]; zmd = md[si0][sg.numpy()]
        R = {"plancher : dire « n'a pas bougé »": torch.zeros_like(dr), "plafond : la VUE (cases de l'image de départ et d'arrivée)": fo(ZV[h]) - fo(ZV[0]),
             "formule : pas de la main pendant l'appui (position vraie de la main)": form,
             "signaux bruts : toucher + bras": fit(torch.cat([TC[:, g].flatten(1), PR[:, g].flatten(1)], 1), dr, tr, dev), "signaux bruts : toucher + bras + son": fit(torch.cat([TC[:, g].flatten(1), PR[:, g].flatten(1), AU[:, g].flatten(1)], 1), dr, tr, dev),
             "signaux bruts : toucher seul": fit(TC[:, g], dr, tr, dev), "signaux bruts : bras seul": fit(PR[:, g], dr, tr, dev), "signaux bruts : son seul": fit(AU[:, g], dr, tr, dev),
             "latents de l'œil, SENS seulement (aucune case d'image)": fit(zsh, dr, tr, dev), "latents de l'œil : toucher + bras": fit(zsh[:, torch.from_numpy(zmd >= 2)], dr, tr, dev), "latents de l'œil : son seul": fit(zsh[:, torch.from_numpy(zmd == 1)], dr, tr, dev)}
        log(f"\n=== {h} IMAGES PLUS TARD (image {t0} -> image {f}) | {time.time() - t_:.0f}s")
        for gn, gm in (("objet poussé de plus de 4 px", mv > 4), ("objet poussé de 1,5 à 4 px", (mv >= 1.5) & (mv <= 4)), ("objet pas bougé (< 0,3 px)", mv < 0.3)):
            m = te & gm; log(f"   {gn} : {int(m.sum())} films")
            if int(m.sum()) < 10: continue
            for nm, di in R.items(): log(line(nm, di, dr, m))
    if MOD:                                                           # ---- le même lecteur sur les sens IMAGINÉS (vrais gestes, pas d'image de fin, pas de but) ----
        ZF = torch.cat(ZF); ZI = {k: torch.cat(x) for k, x in ZI.items()}; fs = fr[ti0][sn]; ms = md[ti0][sn]
        log(f"\n\n##### LES SENS QU'IL IMAGINE (imagination du pas {pk['it']}) : début = images 0..{t0}, vrais gestes ensuite ; on lit le déplacement de l'objet dans les sens imaginés des images {t0}+1..{t0}+h (aucune case d'image lue)")
        for h in HS:
            f = t0 + h; dr = PO[:, f] - PO[:, t0]; mv = dr.norm(dim=-1); sh = torch.from_numpy(fs <= f); tb = torch.from_numpy((fs <= f) & (ms >= 2))
            def both(Ztr, Zap):                                      # lecteur appris sur Ztr (films « tr »), appliqué à Zap : mêmes poids, entrées normalisées sur Ztr
                X = Ztr.float().flatten(1); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xn = ((X - mu) / sd).to(dev); Yd = dr.to(dev); it = torch.nonzero(tr)[:, 0].to(dev)
                net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
                for i in range(4000):
                    ix = it[torch.randint(0, len(it), (512,), device=dev)]; loss = F.smooth_l1_loss(net(Xn[ix]), Yd[ix]); opt.zero_grad(); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad(): return [net(((Q.float().flatten(1) - mu) / sd).to(dev)).cpu() for Q in Zap]
            R = {"plancher : dire « n'a pas bougé »": torch.zeros_like(dr)}; keys = list(ZI)
            outs = both(ZF[:, sh], [ZF[:, sh]] + [ZI[k][:, sh] for k in keys]); R["VRAIS sens (latents des images suivantes), lecteur du vrai"] = outs[0]
            R["VRAIS toucher + bras seulement, lecteur du vrai"] = both(ZF[:, tb], [ZF[:, tb]])[0]
            for k, o in zip(keys, outs[1:]): R[f"{k[0]}, {k[1]} : sens IMAGINÉS, lecteur du VRAI"] = o
            for k in keys: R[f"{k[0]}, {k[1]} : sens IMAGINÉS, lecteur appris sur l'imaginé"] = both(ZI[k][:, sh], [ZI[k][:, sh]])[0]
            log(f"\n=== {h} IMAGES PLUS TARD (image {t0} -> image {f}) | {time.time() - t_:.0f}s")
            for gn, gm in (("objet poussé de plus de 4 px", mv > 4), ("objet poussé de 1,5 à 4 px", (mv >= 1.5) & (mv <= 4)), ("objet pas bougé (< 0,3 px)", mv < 0.3)):
                m = te & gm; log(f"   {gn} : {int(m.sum())} films")
                if int(m.sum()) < 10: continue
                for nm, di in R.items(): log(line(nm, di, dr, m))
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
