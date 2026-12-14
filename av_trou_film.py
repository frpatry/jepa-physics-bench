"""
DANS LE FILM QU'IL REMPLIT, L'OBJET VA-T-IL DU DÉPART AU BUT ? (15 déc. 2026, demande user : les gestes entre la première et la dernière image doivent venir
d'une imagination qui COMPREND ce qu'on lui demande). Point de départ chiffré, aucun entraînement.
Film à trou, variante B comme au jeu : image 0 sans sa main + ses sens de l'image 0, dernière image (e) = le but sans main, gestes inconnus. On lui demande
les CASES des images du milieu (⚠ jamais entraîné : en film à trou il n'apprenait que ouïe, toucher, bras ; les cases seulement dans « la suite avec tes gestes »).
Instruments : lecteurs de position (objet, main) appris sur les VRAIES cases. Repères : vraies cases (plafond), recopier le départ, sans image du but, but d'un autre film.
  python av_trou_film.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_contour.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume_fin import cell_fit
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--lots", type=int, default=8); p.add_argument("--e", type=int, default=15); p.add_argument("--vary", type=float, default=0.5)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); e = a.e; FS = [f for f in (3, 7, 11, e - 1) if 0 < f < e]
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0)), "vary": a.vary}
    vis = lambda f: (md == 0) & (fr == f); ti0 = np.where((md == 0) & (fr > 0) & (fr < e))[0]; CAS = {"avec l'image du but": "but", "SANS image du but": "sans", "but d'un AUTRE film": "autre"}
    ZT = {f: [] for f in [0] + FS + [e]}; ZP = {(c, f): [] for c in CAS for f in FS}; Z0N = []; PO, HA = [], []
    log(f"L'OBJET DANS LE FILM REMPLI (imagination du pas {pk['it']}) : variante B, but à l'image {e}, cases demandées aux images {FS} | {time.time() - t_:.0f}s")
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=444_500 + c0, nobj=(1, 1), nohand=True, **we); b = to_torch(to_np([w0])); PO.append(torch.from_numpy(w0["POS"][:, :, 0] * H).float()); HA.append(torch.from_numpy(w0["HAND"] * H).float())
        for i in range(0, 250, 50):
            bb = {k_: x[i:i + 50] for k_, x in b.items()}; tok, cmd = to_tok0(bb, st, v, P_, dev); tokn, _ = to_tok0({**bb, "X": bb["XNH"]}, st, v, P_, dev); B = len(tok); allN = torch.arange(N, device=dev).expand(B, -1)
            tm = tok.clone()
            for f_ in (0, e): tm[:, vis(f_)] = tokn[:, vis(f_)]       # image 0 et image du but montrées SANS sa main (comme à l'entraînement B et au jeu)
            ti = torch.from_numpy(ti0).to(dev).expand(B, -1); c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = F.layer_norm(tgt(tok, allN).float(), (d,)); zn = F.layer_norm(tgt(tm, allN).float(), (d,)); Z0N.append(zn[:, vis(0)].half().cpu())
                for f in ZT: ZT[f].append(z[:, vis(f)].half().cpu())
                for c, k in CAS.items():
                    tk = tm.clone()
                    if k == "autre": tk[:, vis(e)] = torch.roll(tm[:, vis(e)], 1, 0)
                    cm = (fr <= 0) | (vis(e) if k != "sans" else False); ci = torch.from_numpy(np.where(cm)[0]).to(dev).expand(B, -1)
                    pr = pred(baby.context(_gather(tk, ci), ci), ti, c3, ci).float()
                    for f in FS: ZP[(c, f)].append(pr[:, vis(f)[ti0]].half().cpu())
        log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    ZT = {f: torch.cat(x) for f, x in ZT.items()}; ZP = {k: torch.cat(x) for k, x in ZP.items()}; Z0N = torch.cat(Z0N); PO, HA = torch.cat(PO), torch.cat(HA); n_ = len(PO)
    ok = torch.isfinite(PO).all(-1).all(-1) & torch.isfinite(HA).all(-1).all(-1); tr = (torch.arange(n_) < n_ // 2) & ok; te = (torch.arange(n_) >= n_ // 2) & ok
    torch.set_grad_enabled(True); Zr = torch.cat([ZT[f][tr] for f in ZT]); fo = cell_fit(Zr, torch.cat([PO[tr, f] for f in ZT]), d, npf, dev); fh = cell_fit(Zr, torch.cat([HA[tr, f] for f in ZT]), d, npf, dev); torch.set_grad_enabled(False)
    log(f"\nlecteurs sur les vraies cases ({int(te.sum())} films jamais vus par eux) : objet {float((fo(ZT[FS[1]][te]) - PO[te, FS[1]]).norm(dim=-1).mean()):.2f} px, main {float((fh(ZT[FS[1]][te]) - HA[te, FS[1]]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")
    tot = PO[:, e] - PO[:, 0]; mv = tot.norm(dim=-1)
    for gn, gm in (("OBJET POUSSÉ de plus de 4 px entre le départ et le but", mv > 4), ("objet poussé de 1,5 à 4 px", (mv >= 1.5) & (mv <= 4)), ("objet PAS BOUGÉ (< 0,3 px) : départ = but", mv < 0.3)):
        m = te & gm
        if int(m.sum()) < 10: log(f"\n=== {gn} : {int(m.sum())} films (trop peu)"); continue
        log(f"\n=== {gn} : {int(m.sum())} films (déplacement réel total {float(mv[m].mean()):.1f} px) — où est l'objet à chaque image du milieu ? part du chemin départ -> but | erreur de position ; puis la main")
        part = lambda q: float(((q - PO[:, 0])[m] * tot[m]).sum() / (tot[m] * tot[m]).sum().clamp_min(1e-6)); er = lambda q, Y: float((q - Y)[m].norm(dim=-1).mean())
        for f in FS:
            s = f"   image {f:2d} : vrai objet {part(PO[:, f]):+5.0%} du chemin | lu dans les vraies cases {part(fo(ZT[f])):+5.0%} (err {er(fo(ZT[f]), PO[:, f]):.1f} px) | recopier le départ err {er(PO[:, 0], PO[:, f]):.1f} px"
            for c in CAS: q = fo(ZP[(c, f)]); s += f" | {c} : {part(q):+5.0%} (err {er(q, PO[:, f]):.1f} px)"
            log(s)
        for f in FS:
            s = f"   image {f:2d} : MAIN lue dans les cases remplies, écart à la vraie main : vraies cases {er(fh(ZT[f]), HA[:, f]):.1f} px"
            for c in CAS: s += f" | {c} {er(fh(ZP[(c, f)]), HA[:, f]):.1f} px"
            log(s + f" | (dire la main de départ : {er(HA[:, 0], HA[:, f]):.1f} px)")
        f = FS[-1]; zf = ZT[f][m].float(); le = lambda q: float((q[m].float() - zf).abs().mean())
        log(f"   sans lecteur, image {f} : écart latent aux vraies cases — recopier l'image de départ (sans main) {le(Z0N):.3f} | " + " | ".join(f"{c} {le(ZP[(c, f)]):.3f}" for c in CAS))
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
