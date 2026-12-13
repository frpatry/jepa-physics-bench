"""
IMAGINER DANS UN RÉSUMÉ DE LA SCÈNE (12 déc. 2026 ; idée du user : « une nouvelle façon d'utiliser les latents ») — pilote, œil GELÉ.
Constat (acquis_et_impasses.md) : les deux yeux JUGENT bien (Push-T avec le vrai monde : 70–77 %), mais aucune imagination qui prédit ou déplace les
64 cases une par une ne marche (œil non local : ampleur contre dérive ; œil local : rien ne bouge). Ici on n'imagine plus les cases :
  1 un LECTEUR à attention condense toute la scène (les 64 cases de son œil-cible, moyennées sur --tavg images pour gommer le tremblement, + ses
    trois sens du même moment) en UN résumé (vecteur) ;
  2 une IMAGINATION pas à pas prédit le résumé suivant à partir du résumé courant et du geste (enchaînée k fois, une fenêtre qui glisse d'une image) ;
  3 pertes, toutes dans les latents, sans étiquette : CONTRASTE (le résumé imaginé doit désigner la vraie image d'arrivée parmi toutes les images du
    lot, celles de sa propre séquence comprises) + rapprochement du vrai résumé (cible sans gradient).
VERSION 2 (12 déc., après le 1er essai : le résumé désignait la bonne image grâce à l'HORLOGE des latents et à l'identité de la scène, sans garder
l'objet ni écouter les gestes ; + nuance du user : en jeu il SENT son mouvement à chaque pas) :
  a l'horloge est retirée (moyenne par instant, apprise au fil des lots) et le contraste ne compare que les moments de SA scène ;
  b à chaque geste imaginé le résumé ANNONCE SES SENS (ouïe, toucher, bras ; cibles = latents de son œil-cible) ;
  c le lecteur sait lire YEUX SEULS (l'image-but n'a pas de sens) : résumé yeux seuls rapproché du résumé complet ;
  d deux régimes pour la même tête : IMAGINER (aucun retour) et JOUER EN SENTANT (après chaque pas, ses vrais sens de ce pas corrigent le résumé).
VERSION 3 (12 déc., après v2 : main acquise, contact annoncé, mais le résumé PERD l'objet — rien ne l'exigeait) :
  e le résumé doit pouvoir REDIRE les latents de chaque case de son œil (cible latente) : sur l'œil local l'objet habite ses cases ;
  f PLUSIEURS REGARDS FLOUS (idée user : plusieurs flous moyennés font du précis) : le résumé = --M regards, chacun lu sur une moitié tirée au hasard
    des cases et chacun capable de redire la scène seul ; on mesure un regard seul contre la moyenne des regards.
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
    def __init__(s, d, npf, h=192, K=8, D=512, senses=1, M=4, raw=0):
        super().__init__(); s.raw = raw; s.senses = senses; s.D = D; s.M = M; s.kq = K // M; s.npf = npf; Ds = D // M
        s.cpos = nn.Parameter(torch.randn(npf, 64) * 0.02); s.dec = nn.Sequential(nn.Linear(Ds + 64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, d))
        s.inp = nn.Linear(d, h); s.pos = nn.Parameter(torch.randn(npf, h) * 0.02); s.sin = nn.Linear(d, h); s.semb = nn.Parameter(torch.randn(3, h) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.0, batch_first=True, norm_first=True), 2)
        s.q = nn.Parameter(torch.randn(K, h) * 0.02); s.att = nn.MultiheadAttention(h, 4, batch_first=True)
        s.out = nn.Sequential(nn.Linear(s.kq * h, 512), nn.GELU(), nn.Linear(512, Ds))
        s.cin = nn.Linear(2, 64); s.dyn = nn.Sequential(nn.Linear(D + 64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, D))
        s.g = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, 128))
        s.cs = nn.Sequential(nn.Linear(raw, 128), nn.GELU(), nn.Linear(128, 128)) if raw else nn.Linear(3 * d, 128)        # raw > 0 : RÉTROACTION DU MONDE = ouïe, toucher, bras BRUTS du pas (idée user : pas les yeux, pas de latents mélangés au film)
        s.cor = nn.Sequential(nn.Linear(D + 128, 512), nn.GELU(), nn.Linear(512, D))          # correction par ses VRAIS sens (jouer en sentant)
        s.sh = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 3 * d)); s.d = d                                   # ses sens ANNONCÉS par le résumé imaginé

    def read(s, Z, S):                            # Z (N, npf, d) cases de l'œil, S (N, 3, d) ses sens du même moment -> résumé (N, D)
        x = s.inp(Z) + s.pos
        if s.senses and S is not None: x = torch.cat([x, s.sin(S) + s.semb], 1)
        x = s.enc(x); N = len(x); outs = []
        for m_ in range(s.M):                     # un regard = ses questions, posées (à l'entraînement) sur une moitié des cases tirée au hasard
            mask = None
            if s.training: mask = torch.zeros(N, x.size(1), dtype=torch.bool, device=x.device); mask[:, :s.npf] = torch.rand(N, s.npf, device=x.device) < 0.5
            q, _ = s.att(s.q[m_ * s.kq:(m_ + 1) * s.kq].expand(N, -1, -1), x, x, key_padding_mask=mask); outs.append(s.out(q.flatten(1)))
        return F.layer_norm(torch.cat(outs, -1), (s.D,))

    def resay(s, r):                              # résumé (N, D) -> les cases redites par CHAQUE regard seul (N, M, npf, d)
        N = len(r); z = r.view(N, s.M, 1, -1).expand(-1, -1, s.npf, -1)
        return s.dec(torch.cat([z, s.cpos.expand(N, s.M, -1, -1)], -1))

    def step(s, r, c): return F.layer_norm(r + s.dyn(torch.cat([r, s.cin(c)], -1)), (s.D,))     # un pas : résumé + geste -> résumé suivant

    def feel(s, r, S): return F.layer_norm(r + s.cor(torch.cat([r, s.cs(S.flatten(1))], -1)), (s.D,))   # ses vrais sens du pas corrigent le résumé

    def roll(s, r, cmd, i0, k, n, S=None):        # fenêtre i (images i..i+n-1) -> i+1 avec le geste qui amène l'image i+n ; S (B, nI, 3, d) = ses VRAIS sens : il joue en sentant
        pre, post = [], []
        for j in range(k):
            r = s.step(r, cmd[:, i0 + j + n]); pre.append(r)
            if S is not None: r = s.feel(r, S[:, i0 + j + n] if s.raw else S[:, i0 + j + 1])   # sens bruts : ceux de l'image qui vient d'arriver (i0 + j + n)
            post.append(r)
        return pre, post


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
    p.add_argument("--reg_w", type=float, default=1.0); p.add_argument("--sens_w", type=float, default=1.0); p.add_argument("--eye_w", type=float, default=1.0); p.add_argument("--live", type=float, default=0.5, help="part des lots joués EN SENTANT"); p.add_argument("--tau", type=float, default=0.1); p.add_argument("--D", type=int, default=512); p.add_argument("--M", type=int, default=4, help="nombre de regards"); p.add_argument("--cell_w", type=float, default=1.0)
    p.add_argument("--raw_feel", type=int, default=0, help="1 = jouer en sentant avec ses sens BRUTS du pas (ouïe, toucher, bras), sans passer par l'œil gelé")
    p.add_argument("--init", type=str, default="", help="REPRISE : sauvegarde d'une tête (.pt) -> poids, horloge et numéro de pas repris (l'optimiseur repart à neuf, le calendrier du pas d'apprentissage est avancé)")
    p.add_argument("--exam0", type=int, default=1); p.add_argument("--hours", type=float, default=0.0, help="arrêt propre (sauvegarde) au bout de tant d'heures ; 0 = jamais")
    p.add_argument("--nofut", type=int, default=0, help="1 = SANS FUITE DU FUTUR : le départ de l'imagination est résumé par un œil qui n'a vu que le passé (la suite du film est figée, sens muets)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    for q in tgt.parameters(): q.requires_grad_(False)
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; n = max(a.tavg, 1); nI = T - n + 1; assert a.kmax <= nI - 1
    def rawsens(b):                              # lot -> ses sens bruts normalisés par image (B, T, W + 12) : ouïe | toucher | bras
        tok, _ = to_tok0(b, st, v, P_, dev); return torch.cat([tok[:, nv:nv + T], tok[:, nv + T:nv + 2 * T, :8], tok[:, nv + 2 * T:nv + 3 * T, :4]], -1)
    rawd = rawsens(to_torch(to_np([gen_world0(2, "0e", T, H, seed=1, nobj=(1, 1))]))).size(-1) if a.raw_feel else 0
    m = Resume(d, npf, D=a.D, senses=a.senses, M=a.M, raw=rawd).to(dev); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    ckZ = torch.zeros(nI, npf, d, device=dev); ckS = torch.zeros(nI, 3, d, device=dev); ckn = [0]                # HORLOGE : moyenne par instant (cases et sens), au fil des lots
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; sc = float(wkw.get("obj_scale", 1.0))
    log(f"RÉSUMÉ DE SCÈNE (œil GELÉ, pas {ck['state']['it']}, œil local : {cfg.get('loc', 0)}) : {sum(q.numel() for q in m.parameters()) / 1e6:.2f} M de paramètres, {a.steps} pas, lots de {a.bs}, "
        f"résumé de {a.D} nombres, moyenne de {n} images, horizons 1..{a.kmax}")

    @torch.no_grad()
    def cut(b, f):                               # le film arrêté à l'image f : la suite est figée (image et bras répétés, vitesse nulle, toucher et ouïe muets) -> rien du futur
        c = {k_: x.clone() for k_, x in b.items()}; B = len(c["X"])
        for k_ in ("X", "PROP"): c[k_][:, f + 1:] = c[k_][:, f:f + 1]
        c["PROP"][:, f + 1:, 2:] = 0; c["TOUCH"][:, f + 1:] = 0; c["CMD"][:, f + 1:] = 0; c["A"].view(B, T, -1)[:, f + 1:] = 0; return c

    @torch.no_grad()
    def latents(b, upd=True):                              # lot -> cases (B, nI, npf, d) et sens (B, nI, 3, d) moyennés sur n images, gestes (B, T, 2)
        tok, cmd = to_tok0(b, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
        Z = za[:, :nv].view(B, T, npf, d); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d).transpose(1, 2)
        A, As = torch.stack([Z[:, i:i + n].mean(1) for i in range(nI)], 1), torch.stack([Zs[:, i:i + n].mean(1) for i in range(nI)], 1)
        if m.training and upd:
            w_ = max(0.02, 1.0 / (ckn[0] + 1)); ckZ.mul_(1 - w_).add_(w_ * A.mean(0)); ckS.mul_(1 - w_).add_(w_ * As.mean(0)); ckn[0] += 1
        return A - ckZ, As - ckS, cmd                                                                              # dé-datés

    def read_all(A, As): B = len(A); return m.read(A.flatten(0, 1), None if As is None else As.flatten(0, 1)).view(B, nI, -1)

    # ---------- données d'examen (instruments : positions du monde), comme av_objimag
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}; EV = []
    for c0 in range(0, a.n_eval, 250):
        w0 = gen_world0(min(250, a.n_eval - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc})
        avg = lambda x: torch.stack([x[:, i:i + n].mean(1) for i in range(nI)], 1)
        EV.append((to_torch(to_np([w0])), avg(torch.from_numpy(w0["POS"][:, :, 0] * H).float()), avg(torch.from_numpy(w0["HAND"] * H).float()), avg(torch.from_numpy(np.abs(w0["TOUCH"]).sum(-1) > 0).float()) > 0))
    log(f"   examen : {a.n_eval} scènes à un objet | {time.time() - t_:.0f}s")

    @torch.no_grad()
    def exam(tag):
        from av_judge import auc
        m.eval(); SA, SE, SS, MC, PO, HA, CM, CT, AC, RW = [], [], [], [], [], [], [], [], [], []
        for b, POS, HND, CNT in EV:
            for i in range(0, len(POS), 125):
                RW.append(rawsens({k_: x[i:i + 125] for k_, x in b.items()}).cpu()); A, As, cmd = latents({k_: x[i:i + 125] for k_, x in b.items()}); SA.append(read_all(A, As).cpu()); SE.append(read_all(A, None).cpu()); SS.append(As.cpu()); MC.append(A.mean(2).cpu()); CM.append(cmd.cpu()); AC.append(A[:, nI // 2].cpu())
            PO.append(POS); HA.append(HND); CT.append(CNT)
        SA, SE, SS, MC, PO, HA, CM, CT = (torch.cat(x) for x in (SA, SE, SS, MC, PO, HA, CM, CT)); RW = torch.cat(RW); N = len(SA); tr = torch.arange(N) % 2 == 1; te = ~tr
        log(f"\n=== EXAMEN {tag} | {time.time() - t_:.0f}s")
        fo, fh = ridge(SA[tr].flatten(0, 1), PO[tr].flatten(0, 1)), ridge(SA[tr].flatten(0, 1), HA[tr].flatten(0, 1)); go, gh = ridge(MC[tr].flatten(0, 1), PO[tr].flatten(0, 1)), ridge(MC[tr].flatten(0, 1), HA[tr].flatten(0, 1))
        ft = ridge(SS[tr][:, :, 1].flatten(0, 1), CT[tr].flatten(0, 1).float()[:, None])                          # sonde « je touche » sur son VRAI toucher (latent)
        er = lambda f_, X, Y: float((f_(X[te].flatten(0, 1)) - Y[te].flatten(0, 1)).norm(dim=-1).mean())
        log(f"   1 LE RÉSUMÉ GARDE-T-IL LA SCÈNE ? (sonde linéaire, scènes jamais vues par la sonde) objet : résumé {er(fo, SA, PO):.2f} px (yeux seuls {er(fo, SE, PO):.2f}) | moyenne des cases {er(go, MC, PO):.2f} px | dire le milieu "
            f"{float((PO[te] - PO[tr].mean((0, 1))).norm(dim=-1).mean()):.2f} px || main : résumé {er(fh, SA, HA):.2f} px (yeux seuls {er(fh, SE, HA):.2f}) | moyenne des cases {er(gh, MC, HA):.2f} px")
        AC = torch.cat(AC); R = m.to("cpu").resay(SA[te, nI // 2]); m.to(dev); T_ = AC[te]
        log(f"     CASES REDITES depuis le résumé (écart aux latents de son œil) : un regard seul {float((R - T_[:, None]).abs().mean()):.3f} | moyenne des {m.M} regards {float((R.mean(1) - T_).abs().mean()):.3f} | ne rien dire {float(T_.abs().mean()):.3f}")
        log("   2 LE RÉSUMÉ APRÈS k GESTES (sonde apprise sur les VRAIS résumés ; % = déplacement lu, projeté sur le vrai ; IMAGINÉ = aucun retour ; EN SENTANT = ses vrais sens à chaque pas, yeux fermés ; autre = imaginé avec les gestes d'un autre)")
        mg = m.to("cpu"); perm = torch.roll(torch.arange(N), 7)
        for i0, k in [(4, k_) for k_ in (4, 8) if k_ <= a.kmax and 4 + k_ <= nI - 1] + ([(0, 12)] if a.kmax >= 12 and 12 <= nI - 1 else []):
            pre, _ = mg.roll(SA[:, i0], CM, i0, k, n); pk = pre[-1]; pa = mg.roll(SA[:, i0], CM[perm], i0, k, n)[0][-1]; pl_ = mg.roll(SA[:, i0], CM, i0, k, n, S=RW if mg.raw else SS)[1][-1]
            cs_ = F.normalize(mg.g(SA), dim=-1); top = lambda Q: float((torch.einsum("bd,btd->bt", F.normalize(mg.g(Q), dim=-1), cs_).argmax(1) == i0 + k).float().mean())
            dv = PO[:, i0 + k] - PO[:, i0]; dn = dv.norm(dim=-1); hv = HA[:, i0 + k] - HA[:, i0]
            sp = mg.sh(pk).view(N, 3, d); nc0 = te & ~CT[:, i0]; yt = CT[nc0, i0 + k].numpy()
            log(f"   image {i0 + n - 1} + {k} gestes | bonne image de sa scène désignée : IMAGINÉ {top(pk):.0%}, EN SENTANT {top(pl_):.0%}, autre {top(pa):.0%} (hasard {1 / nI:.0%}) | ses sens ANNONCÉS : écart {float((sp - SS[:, i0 + k]).abs().mean()):.3f} (recopier {float((SS[:, i0] - SS[:, i0 + k]).abs().mean()):.3f}) | "
                f"contact À VENIR (pas de contact au départ, {yt.mean():.0%} des scènes) lu sur son toucher : VRAI {auc(ft(SS[nc0, i0 + k, 1])[:, 0].numpy(), yt):.2f}, ANNONCÉ {auc(ft(sp[nc0, 1])[:, 0].numpy(), yt):.2f}")
            def part(f_, Q, real, sel):          # déplacement lu par la sonde (arrivée − départ), projeté sur le vrai ; cosinus ; norme
                de = f_(Q[sel]) - f_(SA[sel, i0]); rn = real[sel].norm(dim=-1).clamp_min(1e-6); return float(((de * real[sel]).sum(-1) / rn).mean() / rn.mean()), float(F.cosine_similarity(de, real[sel], dim=-1).mean()), float(de.norm(dim=-1).mean())
            def line(nm, f_, real, sel):
                r_ = [part(f_, Q, real, sel) for Q in (SA[:, i0 + k], pk, pl_, pa)]
                log(f"   {nm:>28s} | n={int(sel.sum()):4d} | vrai {float(real[sel].norm(dim=-1).mean()):5.2f} px | lu sur le VRAI résumé {r_[0][0]:4.0%} (cos {r_[0][1]:+.2f}) | IMAGINÉ {r_[1][0]:4.0%} (cos {r_[1][1]:+.2f}) | EN SENTANT {r_[2][0]:4.0%} (cos {r_[2][1]:+.2f}) | autre {r_[3][0]:4.0%} (cos {r_[3][1]:+.2f})")
            line("main", fh, hv, te & (hv.norm(dim=-1) >= 1.0))
            for lo, hi, nm in ((0.0, 0.5, "objet immobile (< 0.5 px)"), (0.5, 2.0, "déplacé de 0.5–2 px"), (2.0, 4.0, "déplacé de 2–4 px"), (4.0, 8.0, "déplacé de 4–8 px"), (8.0, 99.0, "déplacé de > 8 px")):
                sel = te & (dn >= lo) & (dn < hi)
                if int(sel.sum()) < 10: log(f"   {nm:>28s} | n={int(sel.sum()):4d} | trop peu"); continue
                if lo == 0.0: log(f"   {nm:>28s} | n={int(sel.sum()):4d} | déplacement lu sur le VRAI résumé {part(fo, SA[:, i0 + k], dv, sel)[2]:.2f} px | IMAGINÉ {part(fo, pk, dv, sel)[2]:.2f} px | EN SENTANT {part(fo, pl_, dv, sel)[2]:.2f} px")
                else: line(nm, fo, dv, sel)
        m.to(dev); m.train()

    it0 = 0
    if a.init:
        rk = torch.load(a.init, map_location=dev, weights_only=False); m.load_state_dict(rk["m"]); ckZ.copy_(rk["ckZ"].to(dev)); ckS.copy_(rk["ckS"].to(dev)); ckn[0] = 10 ** 6; it0 = int(rk["it"])
        if "opt" in rk: opt.load_state_dict(rk["opt"])
        for _ in range(it0): sch.step()
        rng = np.random.default_rng(a.seed + it0); torch.manual_seed(a.seed + it0); log(f"   REPRISE de {a.init} au pas {it0}")
    save = lambda it_: torch.save({"m": m.state_dict(), "cfg": dict(vars(a), d=d, npf=npf, raw=rawd), "it": it_, "ckpt": a.ckpt, "ckZ": ckZ.cpu(), "ckS": ckS.cpu(), "opt": opt.state_dict()}, a.out)
    if a.exam0 and not it0: exam("au pas 0 (avant tout entraînement : lecteur au hasard)")
    S = Stream(a.seed + it0, a.bs, a.workers, 0.0, wkw=dict(wkw)); S.stage = "0e"; ma = None
    for it in range(it0 + 1, a.steps + 1):
        S.wkw["obj_scale"] = 1.0 if rng.random() < 0.5 else sc
        b1, b2 = S.next(), S.next(); b = {k_: torch.cat([b1[k_], b2[k_]]) for k_ in b1}; hc = b["TOUCH"].abs().sum((1, 2)) > 0
        ic, in_ = torch.where(hc)[0], torch.where(~hc)[0]; nc = min(len(ic), int(round(a.contact * a.bs))); pick = torch.cat([ic[torch.randperm(len(ic))[:nc]], in_[torch.randperm(len(in_))[:a.bs - nc]]])
        bp = {k_: x[pick] for k_, x in b.items()}; A, As, cmd = latents(bp); B = len(A); SA = read_all(A, As); SE = read_all(A, None)         # vrais résumés (dé-datés) de toutes les images : complets, et yeux seuls
        le = F.smooth_l1_loss(SE, SA.detach(), beta=0.1)                                                                               # c : yeux seuls ≈ complet (l'image-but n'a pas de sens)
        k = int(rng.integers(1, a.kmax + 1)); i0 = int(rng.integers(0, nI - k)); live = rng.random() < a.live
        if a.nofut:                              # départ SANS futur : même film arrêté à l'image du présent (i0 + n - 1)
            Ac, Asc, _ = latents(cut(bp, i0 + n - 1), upd=False); r0 = torch.where(torch.rand(B, 1, device=dev) < 0.5, m.read(Ac[:, i0], None), m.read(Ac[:, i0], Asc[:, i0]))
        else: r0 = torch.where(torch.rand(B, 1, device=dev) < 0.5, SE[:, i0], SA[:, i0])
        pre, post = m.roll(r0, cmd, i0, k, n, S=(rawsens(bp) if a.raw_feel else As) if live else None)
        tc = A.flatten(0, 1)[:, None].expand(-1, m.M, -1, -1); lx = F.smooth_l1_loss(m.resay(SA.flatten(0, 1)), tc, beta=0.1) + F.smooth_l1_loss(m.resay(pre[-1]), A[:, i0 + k][:, None].expand(-1, m.M, -1, -1), beta=0.1)   # e, f : chaque regard redit les cases (vraies, et imaginées au dernier pas)
        cand = F.normalize(m.g(SA), dim=-1); lc = lr_ = ls = 0.0; acc = 0.0; y = torch.full((B,), 0, device=dev, dtype=torch.long)      # a : candidats = les moments de SA scène seulement
        for j in range(k):
            for q in ([pre[j], post[j]] if live else [pre[j]]):
                lg = torch.einsum("bd,btd->bt", F.normalize(m.g(q), dim=-1), cand) / a.tau; y = torch.full((B,), i0 + j + 1, device=dev, dtype=torch.long); w_ = (0.5 if live else 1.0) / k
                lc = lc + w_ * F.cross_entropy(lg, y); lr_ = lr_ + w_ * F.smooth_l1_loss(q, SA[:, i0 + j + 1].detach(), beta=0.1)
            acc += float((lg.argmax(1) == y).float().mean()) / k
            sp = m.sh(pre[j]).view(B, 3, d); st_ = As[:, i0 + j + 1]; ls = ls + F.smooth_l1_loss(sp, st_, beta=0.1) / k                 # b : ses sens annoncés
            lgs = torch.einsum("bsd,csd->sbc", F.normalize(sp, dim=-1), F.normalize(st_, dim=-1)) / 0.1; ls = ls + 0.5 * F.cross_entropy(lgs.reshape(-1, B), torch.arange(B, device=dev).repeat(3)) / k
        loss = lc + a.reg_w * lr_ + a.sens_w * ls + a.eye_w * le + a.cell_w * lx; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        cur = np.array([float(lc.detach()), float(lr_.detach()), acc, float(ls.detach()), float(le.detach()), float(lx.detach())]); ma = cur if ma is None else 0.98 * ma + 0.02 * cur
        if it % 250 == 0: log(f"  pas {it:5d} | contraste {ma[0]:.3f} (hasard {np.log(nI):.2f}) | écart au vrai résumé {ma[1]:.4f} | bon moment de sa scène désigné parmi {nI} : {ma[2]:.0%} | sens annoncés {ma[3]:.3f} | yeux seuls {ma[4]:.4f} | cases redites {ma[5]:.4f} | {time.time() - t_:.0f}s")
        if it % a.eval_every == 0 or it == a.steps:
            save(it); exam(f"au pas {it}")
        elif it % 500 == 0: save(it)
        if a.hours > 0 and time.time() - t_ > a.hours * 3600: save(it); log(f"   ARRÊT PROPRE au pas {it} ({a.hours} h)"); break
    log(f"total {time.time() - t_:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
