"""
FILM À TROU — l'image de fin SANS main guide-t-elle vraiment son bras ? (13 déc. 2026) — mesure seulement, contrôle que j'avais oublié.
Au jeu (av_trou_play) : avec ou sans l'image du but, il fait la même chose (va à l'objet et pousse). Donc, sur des films vécus où l'objet a bougé (variante A,
début = images 0..3, fin = image 15 sans main), on remplit son bras de trois façons : avec la VRAIE image de fin, SANS image de fin, avec l'image de fin d'un AUTRE film.
  côté de la poussée : au moment où la main remplie est le plus près de l'objet, est-elle du côté opposé au déplacement de l'objet (+1 = pile derrière, −1 = devant) ?
  python av_trou_diag.py --ckpt .../bebe5loc_0e_70k.pt --pred /kaggle/working/trou_sens2.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H, gen_world0
from av_world0 import VIEW
from av_resume import ridge
from av_trou_train import wrap
from av_trou_sens import lecteur_nl


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--lots", type=int, default=8); p.add_argument("--var", default="A", help="A : début = images 0..3 avec sa main ; B : début = 1 image SANS sa main + ses sens"); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; bras = int(cfg.get("bras", 0))
    if bras:                                                         # 31 déc. 2026 : bébé au BRAS -> films de mesure du monde du bras (un objet), XNH = image sans son bras ni sa main, lecteur non linéaire de la main
        av_phase0.BRAS = True
        if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); arm = nv + 2 * T + np.arange(T); t0, e = (3 if a.var == "A" else 0), T - 1; V0 = torch.from_numpy(np.where((md == 0) & (fr == 0))[0]).to(dev)
    VE = torch.from_numpy(np.where((md == 0) & (fr == e))[0]).to(dev)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    Xa, Ya, POS, HD, OB = [], [], {"VRAIE image de fin (sans main)": [], "SANS image de fin": [], "image de fin d'un AUTRE film": []}, [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=666_000 + c0, nobj=(1, 1), nohand=True, **we); b = to_torch(to_np([w0])); test = c0 >= 2
        for i in range(0, 250, 50):
            bb = {k_: x[i:i + 50] for k_, x in b.items()}; tok, cmd = to_tok0(bb, st, v, P_, dev); B = len(tok)
            if not test:
                z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,)); Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy((w0["HAND"][i:i + 50] * H).reshape(-1, 2)).float()); continue
            tokn, _ = to_tok0({**bb, "X": bb["XNH"]}, st, v, P_, dev); c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
            ti = torch.from_numpy(arm[t0 + 1:e + 1]).to(dev).expand(B, -1)
            for nm in POS:
                end = nm != "SANS image de fin"; tm = tok.clone()
                if a.var == "B": tm[:, V0] = tokn[:, V0]
                if end: tm[:, VE] = (tokn.roll(1, 0) if "AUTRE" in nm else tokn)[:, VE]
                ci = torch.from_numpy(np.where((fr <= t0) | (((md == 0) & (fr == e)) if end else False))[0]).to(dev).expand(B, -1)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tm, ci), ci), ti, c3, ci)
                POS[nm].append(pr.float().cpu())
        if test: HD.append(w0["HAND"] * H); OB.append(w0["POS"][:, :, 0] * H)
        log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = lecteur_nl(Xa[:cut], Ya[:cut], dev) if bras else ridge(Xa, Ya); log(f"   lecteur de la main (instrument) sur de vrais latents jamais vus : {(fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean():.2f} px"); HD, OB = np.concatenate(HD), np.concatenate(OB); nrm = lambda q: np.linalg.norm(q, axis=-1)
    dob = OB[:, e] - OB[:, t0]; mv = nrm(dob) > 2; du = dob / (nrm(dob)[:, None] + 1e-9); hd = HD[:, t0 + 1:]; ob = OB[:, t0 + 1:]
    def side(q):                                                     # main la plus proche de l'objet : de quel côté ? (+1 = derrière, là d'où il faut pousser)
        k = nrm(q - ob).argmin(1); r_ = np.arange(len(q)); rel = ob[r_, k] - q[r_, k]; return ((rel / (nrm(rel)[:, None] + 1e-9)) * du).sum(-1)
    log(f"\n=== L'IMAGE DE FIN SANS MAIN GUIDE-T-ELLE SON BRAS ? (variante {a.var} ; {int(mv.sum())} films jamais vus où l'objet a bougé de plus de 2 px ; imagination du pas {pk['it']})")
    log(f"   {'ce qu il a vraiment fait':>34s} : côté de la poussée {side(hd)[mv].mean():+.2f} (+1 = pile derrière l'objet)")
    Q = {}
    for nm in POS:
        q = torch.cat(POS[nm]); Q[nm] = fh(q.flatten(0, 1)).numpy().reshape(len(q), -1, 2); x = Q[nm]
        dp = x[:, -1] - HD[:, t0]; log(f"   {nm:>34s} : côté de la poussée {side(x)[mv].mean():+.2f} | erreur sur la main {nrm(x - hd)[mv].mean():.2f} px | avancée de la main dans le sens où l'objet est parti : {(dp * du).sum(-1)[mv].mean():+.1f} px (vraie {((HD[:, e] - HD[:, t0]) * du).sum(-1)[mv].mean():+.1f})")
    k0 = list(POS); log(f"   écart entre le bras rempli AVEC la vraie image et SANS image : {nrm(Q[k0[0]] - Q[k0[1]])[mv].mean():.2f} px ; avec la vraie image et celle d'un AUTRE film : {nrm(Q[k0[0]] - Q[k0[2]])[mv].mean():.2f} px")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
