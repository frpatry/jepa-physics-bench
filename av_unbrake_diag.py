"""
LEVER LE FREIN À LA MAIN : L'ENTRAÎNEMENT Y GAGNERAIT-IL ? (6 déc. 2026 ; bébé et module GELÉS, sans entraînement)
av_brake_diag : avec le fond ancré (--anchor 2), le module propose le bon déplacement de l'objet poussé mais le multiplie par sa part de « chose » (×0.23).
--anchor 3 (tout débloquer) a cassé la main et fait dériver l'image. Avant de construire « un nombre pour chose, un autre pour bouge maintenant », on vérifie
que la perte le récompenserait. Ici, imagination pas à pas enchaînée, mêmes scènes que l'examen, quatre variantes (positions du monde = instrument de mesure) :
  tel quel        : le module comme il est ;
  frein levé (poussé) : sur les grains de l'objet, AUX PAS où il bouge vraiment, le pas = la moyenne de son groupe, sans le facteur « chose » ;
  frein levé (toujours) : pareil à tous les pas (ce que coûterait un frein levé sans savoir s'il y a contact) ;
  vrai déplacement : les grains de l'objet avancent du VRAI déplacement de chaque pas (plafond de ce que le transport peut rapporter).
Pour chacune : déplacement imaginé de l'objet (part du vrai, direction) et erreur dans les latents sur ses cases (même mesure que l'examen).
  python av_unbrake_diag.py --ckpt /content/drive/MyDrive/jepa_runs/bebe4_chg_0e_80k.pt --oi /content/drive/MyDrive/jepa_runs/oi80_rel_g0.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_objimag import ObjImag

VAR = (("tel quel", None), ("frein levé (poussé)", "push"), ("frein levé (toujours)", "always"), ("vrai déplacement", "true"))
BINS = (("jamais touché (immobile)", 0.0, 0.3), ("déplacé de 0.5–2 px", 0.5, 2.0), ("déplacé de 2–4 px", 2.0, 4.0), ("déplacé de 4–8 px", 4.0, 8.0), ("déplacé de > 8 px", 8.0, 1e9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--oi", required=True); p.add_argument("--n", type=int, default=2000)
    p.add_argument("--tk", type=str, default="7:1,7:4,7:8,3:12"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    m = baby_from_cfg(cfg, dev); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; del m
    sd_ = torch.load(a.oi, map_location=dev, weights_only=False); c_ = sd_["cfg"]
    oi = ObjImag(d, H // cfg["P"], T, senses=int(c_.get("senses", 0)), anchor=int(c_.get("anchor", 0)), blur=int(c_.get("blur", 0)), move=int(c_.get("move", 0)), head=int(c_.get("head", 0))).to(dev); oi.load_state_dict(sd_["m"]); oi.eval()
    assert oi.anchor, "ce contrôle n'a de sens que pour un module à fond ancré (--anchor 1, 2 ou 3)"
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; TK = [tuple(int(x) for x in y.split(":")) for y in a.tk.split(",")]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}; sc = float(wkw.get("obj_scale", 1.0)); we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}
    log(f"LEVER LE FREIN À LA MAIN : L'ENTRAÎNEMENT Y GAGNERAIT-IL ? module {a.oi} (pas {sd_['it']}, fond ancré : {oi.anchor}, flou libre : {oi.blur}) | {a.n} scènes à un objet")
    R = {(tk, vn): {x: [] for x in ("di", "em", "hi")} for tk in TK for vn, _ in VAR}; G = {tk: {x: [] for x in ("dt", "ht", "es", "ec", "ok")} for tk in TK}
    avg = lambda x, M: (x * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp_min(1) if x.dim() == 3 else (x * M).sum(1) / M.sum(1).clamp_min(1)
    with torch.no_grad():
        for c0 in range(0, a.n, 250):
            w0 = gen_world0(min(250, a.n - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
            fc = torch.from_numpy((MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf).astype(np.float32))
            FO, FH = fc[:, :, 0], fc[:, :, -1]; POS = torch.from_numpy(w0["POS"][:, :, 0] * H).float(); HND = torch.from_numpy(w0["HAND"] * H).float(); b = to_torch(to_np([w0])); del w0, MK
            for i in range(0, nc, 125):
                sl = slice(i, i + 125); tok, cmd = to_tok0({k_: x[sl] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
                za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,)); cmd = cmd.float()
                Z = za[:, :nv].view(B, T, npf, d); prop = tok[:, nv + 2 * T:, :4].float(); tch = tok[:, nv + T:nv + 2 * T, :8].float(); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d)
                for tk in TK:
                    t, k = tk; fo, fh = FO[sl, t], FH[sl, t]; core = ((fo >= 0.5) & (fh < 0.1)).float(); hc = (fh >= 0.5).float()
                    og = ((fo >= 0.25) & (fh < 0.1)).to(dev).unsqueeze(-1)                                         # grains de l'objet (cases où il est à l'image t ; un grain garde son numéro)
                    step = (POS[sl, t + 1:t + k + 1] - POS[sl, t:t + k]).to(dev)                                   # vrai déplacement de l'objet à chaque pas (px)
                    ev = (((fo >= 0.1) | (FO[sl, t + k] >= 0.1)) & (fh < 0.02) & (FH[sl, t + k] < 0.02)).float(); sn = Zs[:, :, t] if oi.senses else None
                    err = lambda q: avg((q - Z[:, t + k]).abs().mean(-1).cpu(), ev)
                    oi.dp_hook = None; ps_ = oi.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=True, sens=sn)[0][-1]
                    G[tk]["dt"].append(POS[sl, t + k] - POS[sl, t]); G[tk]["ht"].append(HND[sl, t + k] - HND[sl, t]); G[tk]["es"].append(err(ps_)); G[tk]["ec"].append(err(Z[:, t])); G[tk]["ok"].append((core.sum(1) > 0) & (ev.sum(1) > 0))
                    for vn, mode in VAR:
                        def hook(j, dP, qf, grp, mode=mode):
                            if mode == "push": return torch.where(og & (step[:, j - 1].norm(dim=-1) > 0.1)[:, None, None], grp, dP)
                            if mode == "always": return torch.where(og, grp, dP)
                            return torch.where(og, (step[:, j - 1] / P_)[:, None].expand_as(dP), dP)
                        oi.dp_hook = hook if mode else None
                        pl, f, _, _ = oi.roll(Z[:, t], cmd, prop, tch, t, k, sens=sn); f = f.cpu() * P_; r = R[(tk, vn)]
                        r["di"].append(avg(f, core)); r["hi"].append(avg(f, hc)); r["em"].append(err(pl[-1]))
                    oi.dp_hook = None
    log(f"   données et imagination : {time.time() - t_:.0f}s")
    for tk in TK:
        t, k = tk; g = {x: torch.cat(y) for x, y in G[tk].items()}; dn = g["dt"].norm(dim=-1); hn = g["ht"].norm(dim=-1)
        log(f"\n=== image {t} -> {t + k} ({k} pas enchaînés) | main : vrai {float(hn.mean()):.2f} px")
        for vn, _ in VAR:
            r = {x: torch.cat(y) for x, y in R[(tk, vn)].items()}
            log(f"   --- {vn} | main imaginée {float(r['hi'].norm(dim=-1).mean()):.2f} px, cos {float(F.cosine_similarity(r['hi'], g['ht'], dim=-1)[hn > 0.5].mean()):+.2f}")
            for nm, lo, hi in BINS:
                s_ = g["ok"] & (dn >= lo) & (dn < hi); n_ = int(s_.sum())
                if n_ < 10: log(f"      {nm:>26s} | n={n_:4d} | trop peu"); continue
                di, dt = r["di"][s_], g["dt"][s_]; es, em = float(g["es"][s_].mean()), float(r["em"][s_].mean())
                if lo == 0.0: log(f"      {nm:>26s} | n={n_:4d} | vrai {float(dn[s_].mean()):5.2f} px | imaginé {float(di.norm(dim=-1).mean()):5.2f} px | erreur latente : recopier + horloge {es:.3f} | CETTE VARIANTE {em:.3f} ({em / es - 1:+.0%})"); continue
                log(f"      {nm:>26s} | n={n_:4d} | vrai {float(dn[s_].mean()):5.2f} px | imaginé {float(di.norm(dim=-1).mean()):5.2f} px = {float(di.norm(dim=-1).mean()) / float(dn[s_].mean()):.0%} | cos {float(F.cosine_similarity(di, dt, dim=-1).mean()):+.2f} "
                    f"| erreur de déplacement {float((di - dt).norm(dim=-1).mean()):5.2f} | erreur latente : recopier {float(g['ec'][s_].mean()):.3f} | recopier + horloge {es:.3f} | CETTE VARIANTE {em:.3f} ({em / es - 1:+.0%})")
    log("\n   lecture : « frein levé (poussé) » monte l'amplitude ET baisse l'erreur latente ⇒ un signal « ça bouge maintenant » serait récompensé (construction à deux nombres) ;\n"
        "             l'amplitude monte mais l'erreur latente ne baisse pas (ou « vrai déplacement » ne fait pas mieux que « tel quel ») ⇒ la perte ne paie pas le déplacement : le verrou est dans les cibles ;\n"
        "             « frein levé (toujours) » : ce que coûte, sur l'objet immobile, de lever le frein sans savoir s'il y a contact.")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
