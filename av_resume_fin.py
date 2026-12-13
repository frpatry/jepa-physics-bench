"""
OÙ SE PERD LA PRÉCISION SUR L'OBJET ? (13 déc. 2026, accord user) — mesure seulement, rien n'est entraîné dans le bébé ni dans la tête.
Le même travail (dire où est l'objet) demandé à trois étages, avec des lecteurs appris sur le jeu libre AVEC les positions du monde (instruments) :
  1 les CASES DE L'ŒIL (64 cases, moyenne de la fenêtre)        lecteur à attention : chaque case vote pour un endroit
  2 le RÉSUMÉ                                                   lecteur fin (2 couches) ; et les cases REDITES par le résumé, lues par le lecteur de l'étage 1
  3 l'IMAGINÉ, pas à pas (1, 2, 4, 8, 12 gestes)                mêmes lecteurs sur le résumé imaginé (départ sans futur)
A  erreur de lecture (px) sur des films de jeu libre jamais vus     B  dans les scènes de la tâche (48 plans de 12 gestes joués pour de vrai) : erreur à l'arrivée et
accord de rang « distance lue au but » ↔ vraie distance objet–but     C  l'imaginé pas à pas contre « recopier la position de départ ».
  python av_resume_fin.py --ckpt .../bebe5loc_0e_70k.pt --res .../resume5_nofut_sent.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_world0 import gen_world0, VIEW
from av_resume import Resume
from av_resume_diag import mlp_fit
import av_plan0
from av_plan0 import Push0, VMAX


class CellReader(nn.Module):                      # instrument : chaque case vote (poids) pour un endroit (son centre appris + un décalage lu dans la case)
    def __init__(s, d, npf):
        super().__init__(); nP = int(round(npf ** 0.5)); g = (torch.arange(nP).float() + 0.5) * H / nP
        s.c = nn.Parameter(torch.stack([g.repeat(nP), g.repeat_interleave(nP)], -1)); s.sc = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1)); s.of = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 2))
    def forward(s, Z): return (torch.softmax(s.sc(Z).squeeze(-1), -1)[..., None] * (s.c + s.of(Z))).sum(1)


def cell_fit(Z, Y, d, npf, dev, steps=3000):
    f = CellReader(d, npf).to(dev); opt = torch.optim.AdamW(f.parameters(), 1e-3, weight_decay=0.01); Yd = Y.to(dev)
    for i in range(steps):
        ix = torch.randint(0, len(Z), (512,)); loss = F.smooth_l1_loss(f(Z[ix].to(dev).float()), Yd[ix.to(dev)]); opt.zero_grad(); loss.backward(); opt.step()
    f.eval()
    @torch.no_grad()
    def g(Q): return torch.cat([f(Q[i:i + 1024].to(dev).float()).cpu() for i in range(0, len(Q), 1024)])
    return g


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--res", required=True); p.add_argument("--task", default="objet"); p.add_argument("--n_ep", type=int, default=40); p.add_argument("--K", type=int, default=48)
    p.add_argument("--lots", type=int, default=12); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T; av_plan0.T = T
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]
    rk = torch.load(a.res, map_location=dev, weights_only=False); rc = rk["cfg"]; n = max(int(rc["tavg"]), 1); nI = T - n + 1; k = nI - 1; CZ, CS = rk["ckZ"].to(dev), rk["ckS"].to(dev)
    m = Resume(d, npf, D=rc["D"], senses=rc["senses"], M=rc.get("M", 4), raw=rc.get("raw", 0)).to(dev); m.load_state_dict(rk["m"]); m.eval()
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}
    log(f"OÙ SE PERD LA PRÉCISION SUR L'OBJET : tête au pas {rk['it']}, {a.lots} lots de 250 films de jeu libre (2 derniers jamais vus par les lecteurs), puis {a.n_ep} scènes de la tâche {a.task}")

    def enc(b, wins, eyes=False):                # lot -> cases de l'œil (B, W, npf, d) dé-datées et résumés (B, W, D) des fenêtres demandées
        oz, orr = [], []
        for i in range(0, len(b["X"]), 64):
            tok, _ = to_tok0({k_: x[i:i + 64] for k_, x in b.items()}, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
            Z = za[:, :nv].view(B, T, npf, d); S = za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2); zz = [Z[:, w:w + n].mean(1) - CZ[w] for w in wins]
            oz.append(torch.stack(zz, 1)); orr.append(torch.stack([m.read(z_, None if eyes else S[:, w:w + n].mean(1) - CS[w]) for z_, w in zip(zz, wins)], 1))
        return torch.cat(oz), torch.cat(orr)
    def frozen(b):
        bf = {k_: x.clone() for k_, x in b.items()}; B = len(bf["X"])
        for k_ in ("X", "PROP"): bf[k_][:, n:] = bf[k_][:, n - 1:n]
        bf["PROP"][:, n:, 2:] = 0; bf["TOUCH"][:, n:] = 0; bf["CMD"][:, n:] = 0; bf["A"].view(B, T, -1)[:, n:] = 0; return bf
    resay = lambda r: m.resay(r).mean(1)         # cases redites par le résumé (moyenne des regards)

    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}; W3 = (0, 6, k); DZ, DR, DS, DY, DL = [], [], [], [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=444_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0])); Z, R = enc(b, W3); P = w0["POS"][:, :, 0] * H
        DZ.append(Z.flatten(0, 1).half().cpu()); DR.append(R.flatten(0, 1).cpu()); DS.append(resay(R.flatten(0, 1)).half().cpu()); DY.append(torch.from_numpy(np.stack([P[:, w:w + n].mean(1) for w in W3], 1).reshape(-1, 2)).float()); DL.append(torch.full((750,), c0))
        if (c0 + 1) % 4 == 0: log(f"   lot {c0 + 1}/{a.lots} | {time.time() - t_:.0f}s")
    DZ, DR, DS, DY, DL = (torch.cat(x) for x in (DZ, DR, DS, DY, DL)); ok = torch.isfinite(DY).all(-1); tr = ok & (DL < a.lots - 2); te = ok & (DL >= a.lots - 2); torch.set_grad_enabled(True)
    fZ = cell_fit(DZ[tr], DY[tr], d, npf, dev); fS = cell_fit(DS[tr], DY[tr], d, npf, dev); fR = mlp_fit(DR[tr], DY[tr], dev, steps=3000); torch.set_grad_enabled(False)
    er = lambda p_, y_: float((p_ - y_).norm(dim=-1).mean()); med = lambda p_, y_: float((p_ - y_).norm(dim=-1).median())
    log(f"\n=== A. ERREUR DE LECTURE DE L'OBJET, films de jeu libre jamais vus ({int(te.sum())} lectures) | {time.time() - t_:.0f}s")
    log(f"   plancher (dire toujours la position moyenne) : {er(DY[tr].mean(0).expand(int(te.sum()), -1), DY[te]):.2f} px")
    for nm, p_ in (("1 cases de l'œil", fZ(DZ[te])), ("2 résumé (lecteur fin)", fR(DR[te])), ("2 cases REDITES par le résumé (lecteur propre à elles)", fS(DS[te])), ("2 cases redites, lues par le lecteur des cases de l'œil", fZ(DS[te]))):
        log(f"   {nm:>58s} : {er(p_, DY[te]):.2f} px (médiane {med(p_, DY[te]):.2f})")

    def roll(r, cand, hs):
        c = torch.from_numpy(cand).float().to(dev) / 0.05; out = {}
        for j in range(c.size(1)):
            r = m.step(r, c[:, j])
            if j + 1 in hs: out[j + 1] = r
        return out
    HS = (1, 2, 4, 8, 12); nrm = lambda x: np.linalg.norm(x, axis=-1); ACC = {}; ERR = {}; STEP = {h: [] for h in HS}; E0 = []
    for ep in range(a.n_ep):
        env = Push0(ep, task=a.task, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + 26); rng = np.random.default_rng(40_000 + ep)
        for _ in range(T - 1): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        s_ = np.clip(rng.normal(0, 0.06, (a.K, 3, 2)), -VMAX, VMAX); cand = np.repeat(s_, 4, 1).astype(np.float32); cand[0] = 0; P0 = env.P * H; gpx = env.g * H; tru, PT, arr = [], [], []
        for c in cand:
            e = copy.deepcopy(env); ps = []
            for g in c: e.step(g); ps.append(e.P * H)
            tru.append(e.dist() * H); PT.append(np.stack(ps)); arr.append(e.batch(e.t - T + 1))
        tru, PT = np.array(tru), np.stack(PT); mv = nrm(PT[:, -1] - P0); Zt, Rt = enc({k_: torch.cat([x[k_] for x in arr]) for k_ in arr[0]}, (k,)); Zt, Rt = Zt[:, 0], Rt[:, 0]
        Z0, R0 = enc(frozen(env.batch(env.t - n + 1)), (0,)); E0.append((float(nrm(fZ(Z0[:, 0].cpu()).numpy() - P0)), float(nrm(fR(R0[:, 0].cpu()).numpy() - P0)))); im = roll(R0[:, 0].expand(a.K, -1), cand, HS)
        V = {"1 cases de l'œil, vrai film d'arrivée": fZ(Zt.cpu()).numpy(), "2 résumé, vrai film d'arrivée": fR(Rt.cpu()).numpy(), "2 cases redites par le vrai résumé": fS(resay(Rt).cpu()).numpy(),
             "3 résumé IMAGINÉ (12 gestes)": fR(im[12].cpu()).numpy(), "3 cases redites par le résumé imaginé": fS(resay(im[12]).cpu()).numpy()}
        ix = np.where(mv >= 0.5)[0]
        for nm, pos in V.items():
            c = nrm(pos - gpx); A = ACC.setdefault(nm, dict(rho=[], rho_mv=[], gain=[], best=[], rnd=[])); ERR.setdefault(nm, []).append(nrm(pos - PT[:, -1])); A["gain"].append(env.dist() * H - tru[int(np.argmin(c))]); A["best"].append(env.dist() * H - tru.min()); A["rnd"].append(env.dist() * H - tru.mean())
            if tru.std() > 0.05: A["rho"].append(spearmanr(c, tru)[0])
            if len(ix) >= 5 and tru[ix].std() > 0.3: A["rho_mv"].append(spearmanr(c[ix], tru[ix])[0])
        for h in HS: STEP[h].append((nrm(fR(im[h].cpu()).numpy() - PT[:, h - 1]), nrm(fS(resay(im[h]).cpu()).numpy() - PT[:, h - 1]), nrm(P0 - PT[:, h - 1]), nrm(PT[:, h - 1] - P0) >= 0.5))
        if (ep + 1) % 10 == 0: log(f"   scène {ep + 1}/{a.n_ep} | {time.time() - t_:.0f}s")
    E0 = np.array(E0); log(f"\n=== B. DANS LES SCÈNES DE LA TÂCHE ({a.n_ep} scènes, {a.K} plans de 12 gestes joués pour de vrai) ; lecture du DÉPART (sans futur) : cases de l'œil {E0[:, 0].mean():.2f} px, résumé {E0[:, 1].mean():.2f} px")
    for nm, A in ACC.items():
        log(f"   {nm:>40s} | erreur de position à l'arrivée {np.concatenate(ERR[nm]).mean():.2f} px | accord avec la vraie distance au but {np.mean(A['rho']):+.2f} ± {np.std(A['rho']) / np.sqrt(len(A['rho'])):.2f}, parmi les plans qui déplacent l'objet {np.mean(A['rho_mv']):+.2f} ({len(A['rho_mv'])} scènes) | "
            f"plan choisi : gain {np.mean(A['gain']):+.2f} px (au hasard {np.mean(A['rnd']):+.2f}, meilleur possible {np.mean(A['best']):+.2f})")
    log("\n=== C. L'IMAGINÉ PAS À PAS : erreur de position de l'objet (px) contre le vrai objet à ce pas ; « recopier » = dire la vraie position de départ")
    for h in HS:
        X = [np.concatenate([x[j] for x in STEP[h]]) for j in range(4)]; mvh = X[3]
        log(f"   après {h:2d} gestes | objet PAS encore déplacé ({(~mvh).mean():.0%}) : résumé imaginé {X[0][~mvh].mean():.2f}, cases redites {X[1][~mvh].mean():.2f} | objet DÉPLACÉ ({mvh.mean():.0%}) : résumé imaginé {X[0][mvh].mean() if mvh.any() else float('nan'):.2f}, cases redites {X[1][mvh].mean() if mvh.any() else float('nan'):.2f}, recopier {X[2][mvh].mean() if mvh.any() else float('nan'):.2f}")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
