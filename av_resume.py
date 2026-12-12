"""
IMAGINER DANS UN RÉSUMÉ DE LA SCÈNE (12 déc. 2026 ; idée du user : « une nouvelle façon d'utiliser les latents ») — pilote, œil GELÉ.
Constat (acquis_et_impasses.md) : les deux yeux JUGENT bien (Push-T avec le vrai monde : 70–77 %), mais aucune imagination qui prédit ou déplace les
64 cases une par une ne marche (œil non local : ampleur contre dérive ; œil local : rien ne bouge). Ici on n'imagine plus les cases :
  1 un LECTEUR à attention condense toute la scène (les 64 cases de son œil-cible, moyennées sur --tavg images pour gommer le tremblement, + ses
    trois sens du même moment) en UN résumé (vecteur) ;
  2 une IMAGINATION pas à pas prédit le résumé suivant à partir du résumé courant et du geste (enchaînée k fois, une fenêtre qui glisse d'une image) ;
  3 pertes, toutes dans les latents, sans étiquette : CONTRASTE (le résumé imaginé doit désigner la vraie image d'arrivée parmi toutes les images du
    lot, celles de sa propre séquence comprises) + rapprochement du vrai résumé (cible sans gradient).
INSTRUMENTS (mesure seulement ; positions du monde, sondes linéaires) : le résumé garde-t-il l'objet et la main (erreur en px, contre la moyenne des
cases) ? le résumé IMAGINÉ déplace-t-il l'objet poussé (lu par la sonde apprise sur les VRAIS résumés), laisse-t-il l'immobile en place ? désigne-t-il
la bonne image de sa séquence ? contrôle : les gestes d'un autre.
  python av_resume.py --ckpt /content/drive/MyDrive/jepa_runs/bebe5loc_0e_70k.pt --out /content/drive/MyDrive/jepa_runs/resume_loc70.pt
"""
import argparse, copy, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, Stream, H
from av_world0 import gen_world0, VIEW


class Resume(nn.Module):
    def __init__(s, d, npf, h=192, K=8, D=256, senses=1):
        super().__init__(); s.senses = senses; s.D = D
        s.inp = nn.Linear(d, h); s.pos = nn.Parameter(torch.randn(npf, h) * 0.02); s.sin = nn.Linear(d, h); s.semb = nn.Parameter(torch.randn(3, h) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.0, batch_first=True, norm_first=True), 2)
        s.q = nn.Parameter(torch.randn(K, h) * 0.02); s.att = nn.MultiheadAttention(h, 4, batch_first=True)
        s.out = nn.Sequential(nn.Linear(K * h, 512), nn.GELU(), nn.Linear(512, D))
        s.cin = nn.Linear(2, 64); s.dyn = nn.Sequential(nn.Linear(D + 64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, D))
        s.g = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128))

    def read(s, Z, S):                            # Z (N, npf, d) cases de l'œil, S (N, 3, d) ses sens du même moment -> résumé (N, D)
        x = s.inp(Z) + s.pos
        if s.senses: x = torch.cat([x, s.sin(S) + s.semb], 1)
        x = s.enc(x); q, _ = s.att(s.q.expand(len(x), -1, -1), x, x)
        return F.layer_norm(s.out(q.flatten(1)), (s.D,))

    def step(s, r, c): return F.layer_norm(r + s.dyn(torch.cat([r, s.cin(c)], -1)), (s.D,))     # un pas : résumé + geste -> résumé suivant

    def roll(s, r, cmd, i0, k, n):                # fenêtre i (images i..i+n-1) -> i+1 avec le geste qui amène l'image i+n
        out = []
        for j in range(k): r = s.step(r, cmd[:, i0 + j + n]); out.append(r)
        return out


def ridge(X, Y, lam=1e-2):                        # sonde linéaire (instrument) : X (N, D) -> Y (N, 2)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
    W = torch.linalg.solve(Xs.T @ Xs + lam * len(X) * torch.eye(Xs.size(1)), Xs.T @ Y)
    return lambda Q: torch.cat([(Q - mu) / sd, torch.ones(len(Q), 1)], 1) @ W


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--out", type=str, default="/content/resume.pt"); p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--kmax", type=int, default=12); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--contact", type=float, default=0.75); p.add_argument("--n_eval", type=int, default=2000); p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--tavg", type=int, default=4, help="images moyennées dans chaque résumé (le tremblement des latents se divise par √n)")
    p.add_argument("--senses", type=int, default=1, help="1 = le lecteur voit aussi ses trois sens du même moment")
    p.add_argument("--reg_w", type=float, default=1.0); p.add_argument("--tau", type=float, default=0.1); p.add_argument("--D", type=int, default=256)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    for q in tgt.parameters(): q.requires_grad_(False)
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; n = max(a.tavg, 1); nI = T - n + 1; assert a.kmax <= nI - 1
    m = Resume(d, npf, D=a.D, senses=a.senses).to(dev); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; sc = float(wkw.get("obj_scale", 1.0))
    log(f"RÉSUMÉ DE SCÈNE (œil GELÉ, pas {ck['state']['it']}, œil local : {cfg.get('loc', 0)}) : {sum(q.numel() for q in m.parameters()) / 1e6:.2f} M de paramètres, {a.steps} pas, lots de {a.bs}, "
        f"résumé de {a.D} nombres, moyenne de {n} images, horizons 1..{a.kmax}")

    @torch.no_grad()
    def latents(b):                              # lot -> cases (B, nI, npf, d) et sens (B, nI, 3, d) moyennés sur n images, gestes (B, T, 2)
        tok, cmd = to_tok0(b, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
        Z = za[:, :nv].view(B, T, npf, d); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)
        return torch.stack([Z[:, i:i + n].mean(1) for i in range(nI)], 1), torch.stack([Zs[:, i:i + n].mean(1) for i in range(nI)], 1), cmd

    def read_all(A, As): B = len(A); return m.read(A.flatten(0, 1), As.flatten(0, 1)).view(B, nI, -1)

    # ---------- données d'examen (instruments : positions du monde), comme av_objimag
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}; EV = []
    for c0 in range(0, a.n_eval, 250):
        w0 = gen_world0(min(250, a.n_eval - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc})
        avg = lambda x: torch.stack([x[:, i:i + n].mean(1) for i in range(nI)], 1)
        EV.append((to_torch(to_np([w0])), avg(torch.from_numpy(w0["POS"][:, :, 0] * H).float()), avg(torch.from_numpy(w0["HAND"] * H).float())))
    log(f"   examen : {a.n_eval} scènes à un objet | {time.time() - t_:.0f}s")

    @torch.no_grad()
    def exam(tag):
        m.eval(); SA, MC, PO, HA, CM = [], [], [], [], []
        for b, POS, HND in EV:
            for i in range(0, len(POS), 125):
                A, As, cmd = latents({k_: x[i:i + 125] for k_, x in b.items()}); SA.append(read_all(A, As).cpu()); MC.append(A.mean(2).cpu()); CM.append(cmd.cpu())
            PO.append(POS); HA.append(HND)
        SA, MC, PO, HA, CM = (torch.cat(x) for x in (SA, MC, PO, HA, CM)); N = len(SA); tr = torch.arange(N) % 2 == 1; te = ~tr
        log(f"\n=== EXAMEN {tag} | {time.time() - t_:.0f}s")
        fo, fh = ridge(SA[tr].flatten(0, 1), PO[tr].flatten(0, 1)), ridge(SA[tr].flatten(0, 1), HA[tr].flatten(0, 1)); go, gh = ridge(MC[tr].flatten(0, 1), PO[tr].flatten(0, 1)), ridge(MC[tr].flatten(0, 1), HA[tr].flatten(0, 1))
        er = lambda f_, X, Y: float((f_(X[te].flatten(0, 1)) - Y[te].flatten(0, 1)).norm(dim=-1).mean())
        log(f"   1 LE RÉSUMÉ GARDE-T-IL LA SCÈNE ? (sonde linéaire, scènes jamais vues par la sonde) objet : résumé {er(fo, SA, PO):.2f} px | moyenne des cases {er(go, MC, PO):.2f} px | dire le milieu "
            f"{float((PO[te] - PO[tr].mean((0, 1))).norm(dim=-1).mean()):.2f} px || main : résumé {er(fh, SA, HA):.2f} px | moyenne des cases {er(gh, MC, HA):.2f} px")
        log("   2 LE RÉSUMÉ IMAGINÉ (sonde apprise sur les VRAIS résumés ; « part » = déplacement lu, projeté sur le vrai, en % ; « autre » = avec les gestes d'un autre)")
        mg = m.to("cpu"); perm = torch.roll(torch.arange(N), 7)
        for i0, k in [(4, k_) for k_ in (1, 2, 4, 8) if k_ <= a.kmax and 4 + k_ <= nI - 1] + ([(0, 12)] if a.kmax >= 12 and 12 <= nI - 1 else []):
            pk = mg.roll(SA[:, i0], CM, i0, k, n)[-1]; pa = mg.roll(SA[:, i0], CM[perm], i0, k, n)[-1]
            sim = torch.einsum("bd,btd->bt", F.normalize(mg.g(pk), dim=-1), F.normalize(mg.g(SA), dim=-1)); top = float((sim.argmax(1) == i0 + k).float().mean())
            dv = PO[:, i0 + k] - PO[:, i0]; dn = dv.norm(dim=-1); hv = HA[:, i0 + k] - HA[:, i0]; mvd = te & (dn >= 2.0)
            log(f"   image {i0 + n - 1} + {k} gestes | il désigne la bonne image de sa séquence : {top:.0%} (hasard {1 / nI:.0%}) | objet déplacé ≥ 2 px : plus près de l'arrivée que du départ "
                f"{float((sim[mvd, i0 + k] > sim[mvd, i0]).float().mean()) if mvd.any() else float('nan'):.0%}")
            def part(f_, Q, real, sel):          # déplacement lu par la sonde (arrivée − départ), projeté sur le vrai ; cosinus ; norme
                de = f_(Q[sel]) - f_(SA[sel, i0]); rn = real[sel].norm(dim=-1).clamp_min(1e-6); return float(((de * real[sel]).sum(-1) / rn).mean() / rn.mean()), float(F.cosine_similarity(de, real[sel], dim=-1).mean()), float(de.norm(dim=-1).mean())
            hs = te & (hv.norm(dim=-1) >= 1.0); a_, c_, _ = part(fh, pk, hv, hs); b_, e_, _ = part(fh, SA[:, i0 + k], hv, hs); x_, y_, _ = part(fh, pa, hv, hs)
            log(f"                 main | vrai {float(hv[hs].norm(dim=-1).mean()):5.2f} px | lu sur le VRAI résumé {b_:4.0%} (cos {e_:+.2f}) | IMAGINÉ {a_:4.0%} (cos {c_:+.2f}) | autre {x_:4.0%} (cos {y_:+.2f})")
            for lo, hi, nm in ((0.0, 0.5, "objet immobile (< 0.5 px)"), (0.5, 2.0, "déplacé de 0.5–2 px"), (2.0, 4.0, "déplacé de 2–4 px"), (4.0, 8.0, "déplacé de 4–8 px"), (8.0, 99.0, "déplacé de > 8 px")):
                sel = te & (dn >= lo) & (dn < hi)
                if int(sel.sum()) < 10: log(f"   {nm:>28s} | n={int(sel.sum()):4d} | trop peu"); continue
                a_, c_, an = part(fo, pk, dv, sel); b_, e_, bn = part(fo, SA[:, i0 + k], dv, sel); x_, y_, xn = part(fo, pa, dv, sel)
                if lo == 0.0: log(f"   {nm:>28s} | n={int(sel.sum()):4d} | déplacement lu sur le VRAI résumé {bn:.2f} px | IMAGINÉ {an:.2f} px | autre {xn:.2f} px")
                else: log(f"   {nm:>28s} | n={int(sel.sum()):4d} | vrai {float(dn[sel].mean()):5.2f} px | lu sur le VRAI résumé {b_:4.0%} (cos {e_:+.2f}) | IMAGINÉ {a_:4.0%} (cos {c_:+.2f}) | autre {x_:4.0%} (cos {y_:+.2f})")
        m.to(dev); m.train()

    exam("au pas 0 (avant tout entraînement : lecteur au hasard)")
    S = Stream(0, a.bs, a.workers, 0.0, wkw=dict(wkw)); S.stage = "0e"; ma = None
    for it in range(1, a.steps + 1):
        S.wkw["obj_scale"] = 1.0 if rng.random() < 0.5 else sc
        b1, b2 = S.next(), S.next(); b = {k_: torch.cat([b1[k_], b2[k_]]) for k_ in b1}; hc = b["TOUCH"].abs().sum((1, 2)) > 0
        ic, in_ = torch.where(hc)[0], torch.where(~hc)[0]; nc = min(len(ic), int(round(a.contact * a.bs))); pick = torch.cat([ic[torch.randperm(len(ic))[:nc]], in_[torch.randperm(len(in_))[:a.bs - nc]]])
        A, As, cmd = latents({k_: x[pick] for k_, x in b.items()}); B = len(A); SA = read_all(A, As)                                   # vrais résumés de toutes les images du lot (B, nI, D)
        k = int(rng.integers(1, a.kmax + 1)); i0 = int(rng.integers(0, nI - k)); pl = m.roll(SA[:, i0], cmd, i0, k, n)
        cand = F.normalize(m.g(SA), dim=-1).flatten(0, 1); lc = lr_ = 0.0; acc = 0.0                                                    # candidats = toutes les images du lot, sa séquence comprise
        for j, q in enumerate(pl):
            lg = F.normalize(m.g(q), dim=-1) @ cand.T / a.tau; y = torch.arange(B, device=dev) * nI + i0 + j + 1
            lc = lc + F.cross_entropy(lg, y) / k; lr_ = lr_ + F.smooth_l1_loss(q, SA[:, i0 + j + 1].detach(), beta=0.1) / k; acc += float((lg.argmax(1) == y).float().mean()) / k
        loss = lc + a.reg_w * lr_; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        cur = np.array([float(lc), float(lr_), acc]); ma = cur if ma is None else 0.98 * ma + 0.02 * cur
        if it % 250 == 0: log(f"  pas {it:5d} | contraste {ma[0]:.3f} (hasard {np.log(B * nI):.2f}) | écart au vrai résumé {ma[1]:.4f} | bonne image désignée parmi {B * nI} : {ma[2]:.0%} | {time.time() - t_:.0f}s")
        if it % a.eval_every == 0 or it == a.steps:
            exam(f"au pas {it}"); torch.save({"m": m.state_dict(), "cfg": dict(vars(a), d=d, npf=npf), "it": it, "ckpt": a.ckpt}, a.out)
    log(f"total {time.time() - t_:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
