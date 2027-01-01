"""
LE CÔTÉ SUR SES VRAIS FILMS (1er janv. 2027, accord user) — mesure seule, aucun entraînement. Le bulletin du côté jugeait des films à UN objet (8–10 % de poussées où la main
n'est pas déjà derrière). Ses films d'entraînement ont 4–5 objets et en contiennent ~20 % : pourquoi n'a-t-il pas appris le côté ? Ici : films à 4–5 objets jamais vus, chaque
objet déplacé de plus de 2 px est rangé selon QUI l'a poussé (son BRAS l'a touché / seulement un AUTRE OBJET) et selon que la main était DÉJÀ DERRIÈRE au début ou non.
Pour chaque groupe : vrai côté de la poussée, côté du bras rempli avec la vraie image de fin / SANS image / celle d'un AUTRE film, erreur de côté, et jusqu'où la main remplie
s'approche de cet objet. Mêmes définitions que le bulletin (av_trou_sens.py). Lecteur de la main = instrument.
  python av_bras_cote.py --ckpt .../bras2b_0e_135k.pt --pred .../trou_bras_c.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import VIEW
from av_trou_train import wrap
from av_trou_sens import lecteur_nl


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--lots", type=int, default=16, help="lots de 250 films de mesure"); p.add_argument("--lots_l", type=int, default=8, help="lots pour le lecteur")
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu"); a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0)); av_phase0.BRAS = True
    if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    VI = [torch.from_numpy(np.where((md == 0) & (fr == t))[0]).to(dev) for t in range(T)]; arm = nv + 2 * T + np.arange(T); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    gen = lambda seed: av_phase0.gen_world0(250, "0e", T, H, seed=seed, nohand=True, **we)                       # son jeu libre, 4–5 objets (comme à l'entraînement)
    Xa, Ya = [], []
    for c0 in range(a.lots_l):
        w0 = gen(556_000 + c0); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            with ac(): tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy((w0["HAND"][i:i + 50] * H).reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = lecteur_nl(Xa[:cut], Ya[:cut], dev)
    log(f"LE CÔTÉ SUR SES VRAIS FILMS (imagination du pas {pk.get('it', '?')}, films à 4–5 objets jamais vus) | lecteur de la main (instrument) : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")
    EV = []
    for c0 in range(a.lots): w0 = gen(446_000 + c0); EV.append((to_torch(to_np([w0])), w0["HAND"] * H, w0["POS"] * H, w0["PART"], w0["NOBJ"]))
    HD = np.concatenate([x[1] for x in EV]); OB = np.concatenate([x[2] for x in EV]); PT = np.concatenate([x[3] for x in EV]); NO = np.concatenate([x[4] for x in EV]); nrm = lambda q: np.linalg.norm(q, axis=-1); e = T - 1
    for nm, t0 in (("B (début = 1 image sans son bras + ses sens)", 0), ("A (début = images 0..3 avec son bras)", 3)):
        Q = {}
        for mode, mn in enumerate(("vraie image", "SANS image", "AUTRE film")):
            pos = []
            for b, _, _, _, _ in EV:
                for i in range(0, 250, 50):
                    bb = {k_: x[i:i + 50] for k_, x in b.items()}; tok, cmd = to_tok0(bb, st, v, P_, dev); tokn, _ = to_tok0({**bb, "X": bb["XNH"]}, st, v, P_, dev); B = len(tok); tm = tok.clone()
                    if t0 == 0: tm[:, VI[0]] = tokn[:, VI[0]]
                    if mode != 1: tm[:, VI[e]] = (tokn.roll(1, 0) if mode == 2 else tokn)[:, VI[e]]
                    ti0 = np.where((md != 0) & (fr > t0) & (fr <= e))[0]; ci = torch.from_numpy(np.where((fr <= t0) | (((md == 0) & (fr == e)) if mode != 1 else False))[0]).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
                    c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
                    with ac(): pr = pred(baby.context(_gather(tm, ci), ci), ti, c3, ci).float().cpu()
                    pos.append(fh(pr[:, torch.from_numpy(md[ti0] == 3)].flatten(0, 1)).view(B, -1, 2).numpy())
            Q[mn] = np.concatenate(pos)
        R = []                                                           # une ligne par (film, objet déplacé)
        for f in range(len(HD)):
            for k in range(int(NO[f])):
                dv = OB[f, e, k] - OB[f, t0, k]; L = float(nrm(dv))
                if L <= 2: continue
                du = dv / L; r0 = OB[f, t0, k] - HD[f, t0]; c0 = float((r0 / (nrm(r0) + 1e-9)) @ du); ob = OB[f, t0 + 1:, k]
                def side(q): j = int(nrm(q - ob).argmin()); rel = ob[j] - q[j]; return float((rel / (nrm(rel) + 1e-9)) @ du), float(nrm(q - ob).min())
                R.append(dict(bras=bool((PT[f, t0 + 1:, k] > 0).any()), der=c0 >= 0.5, L=L, vrai=side(HD[f, t0 + 1:]), rec=float(nrm(HD[f, t0] - ob).min()), herr={mn: float(nrm(Q[mn][f] - HD[f, t0 + 1:]).mean()) for mn in Q}, **{mn: side(Q[mn][f]) for mn in Q}))
        nb = sum(r["bras"] for r in R); log(f"\n=== variante {nm} : {len(HD)} films, {len(R)} objets déplacés de plus de 2 px — {nb} poussés par son BRAS ({nb / max(len(R), 1):.0%}), {len(R) - nb} seulement par un AUTRE OBJET | {time.time() - t_:.0f}s")
        for gn, S_ in (("BRAS, main DÉJÀ derrière au début", [r for r in R if r["bras"] and r["der"]]), ("BRAS, main PAS derrière au début", [r for r in R if r["bras"] and not r["der"]]), ("AUTRE OBJET seulement", [r for r in R if not r["bras"]])):
            if len(S_) < 5: log(f"   {gn} : trop peu ({len(S_)})"); continue
            m_ = lambda f_: float(np.mean([f_(r) for r in S_]))
            log(f"   {gn}, {len(S_)} objets (déplacés de {m_(lambda r: r['L']):.1f} px) : vrai côté {m_(lambda r: r['vrai'][0]):+.2f}, la vraie main passe à {m_(lambda r: r['vrai'][1]):.1f} px de l'objet (recopier {m_(lambda r: r['rec']):.1f})")
            for mn in Q: log(f"      {mn:>12s} : côté {m_(lambda r: r[mn][0]):+.2f}, erreur de côté {m_(lambda r: abs(r[mn][0] - r['vrai'][0])):.2f} | la main remplie passe à {m_(lambda r: r[mn][1]):.1f} px de l'objet | erreur sur la main {m_(lambda r: r['herr'][mn]):.2f} px")
    log(f"fini | {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
