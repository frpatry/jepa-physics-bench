"""
FILM À TROU — l'ŒIL GELÉ lit-il bien une image ISOLÉE, loin du début ? (13 déc. 2026, accord user) — mesure seulement.
Après l'entraînement œil gelé (av_trou_train.py) l'imagination plafonne (direction +0,58, ampleur 33 %). Hypothèse : c'est l'œil qui lit mal l'image de fin
quand elle est seule (il n'a jamais vu ça). On lit la position de la MAIN et de l'OBJET dans les 64 cases de la DERNIÈRE image, selon ce que l'œil a vu :
  1 œil-cible, film entier (repère haut)            2 œil du contexte, film entier
  3 œil du contexte, début (images 0..3, tous ses sens) + dernière image seule (= ce que reçoit l'imagination dans le film à trou)      4 dernière image toute seule
INSTRUMENT : lecteur à attention sur les cases (chaque case vote), appris avec les positions du monde sur d'autres films.
  python av_trou_oeil.py --ckpt .../bebe5loc_0e_70k.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume_fin import cell_fit


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--lots", type=int, default=8); p.add_argument("--t0", type=int, default=3); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); N = len(md); fin = (md == 0) & (fr == T - 1); allm = np.ones(N, bool)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    CON = {"2 œil du contexte, film entier": allm, "3 œil du contexte, début + dernière image seule (film à trou)": (fr <= a.t0) | fin, "4 œil du contexte, dernière image toute seule": fin}
    Z = {"1 œil-cible, film entier (repère haut)": [], **{k: [] for k in CON}}; Yh, Yo = [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=222_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0])); Yh.append(torch.from_numpy(w0["HAND"][:, T - 1] * H).float()); Yo.append(torch.from_numpy(w0["POS"][:, T - 1, 0] * H).float())
        for i in range(0, 250, 50):
            tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); B = len(tok)
            Z["1 œil-cible, film entier (repère haut)"].append(F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(B, -1)).float(), (d,))[:, fin].half().cpu())
            for nm, cm in CON.items():
                ix = np.where(cm)[0]; ci = torch.from_numpy(ix).to(dev).expand(B, -1); zc = F.layer_norm(baby.context(_gather(tok, ci), ci).float()[:, :len(ix)], (d,)); Z[nm].append(zc[:, fin[ix]].half().cpu())
        log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    Yh, Yo = torch.cat(Yh), torch.cat(Yo); n_ = len(Yh); tr = torch.arange(n_) < n_ * 3 // 4; te = ~tr; okh = torch.isfinite(Yh).all(-1); oko = torch.isfinite(Yo).all(-1)
    log(f"\n=== POSITION LUE DANS LES CASES DE LA DERNIÈRE IMAGE ({int(te.sum())} films jamais vus par le lecteur) — erreur en px : main | objet     (dire toujours la position moyenne : main {float((Yh[te & okh] - Yh[tr & okh].mean(0)).norm(dim=-1).mean()):.2f} | objet {float((Yo[te & oko] - Yo[tr & oko].mean(0)).norm(dim=-1).mean()):.2f})")
    torch.set_grad_enabled(True)
    for nm, zz in Z.items():
        zz = torch.cat(zz); fh = cell_fit(zz[tr & okh], Yh[tr & okh], d, npf, dev); fo = cell_fit(zz[tr & oko], Yo[tr & oko], d, npf, dev)
        log(f"   {nm:>66s} : {float((fh(zz[te & okh]) - Yh[te & okh]).norm(dim=-1).mean()):5.2f} | {float((fo(zz[te & oko]) - Yo[te & oko]).norm(dim=-1).mean()):5.2f}   | {time.time() - t_:.0f}s")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
