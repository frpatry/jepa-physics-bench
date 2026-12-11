"""
JUGE QUI LIT L'IMAGINÉ (10 déc. 2026). Constat du jour : avec le VRAI monde, son œil + l'écart latent au but (main du but là où elle sera) classent bien les plans
(accord avec la couverture réelle +0.63 à 8 gestes) ; le même écart lu sur une scène IMAGINÉE (av_objimag) ne garde que +0.35 puis +0.14, et note tout mouvement de
main pire que rester. Ce juge apprend, sur le JEU LIBRE seulement (jamais Push-T, aucune étiquette, aucun état du monde, aucune cible tirée des pixels) :
  entrée  = la scène IMAGINÉE à l'image f = t+h (son module d'imagination, pas à pas, avec ses vrais gestes, depuis la dernière image vue t)
            + le but tel que le planificateur le montre : « vrai passé ≤ t, puis la scène d'un AUTRE instant b du même jeu, avec sa main là où elle sera », lu à f ;
  cible   = ce que SON ŒIL dirait de la VRAIE scène à f face à ce même but (écart de ses latents) — un nombre calculé dans ses latents.
Autrement dit : « lis dans ce que tu imagines ce que ton œil verrait ». Le bébé et le module d'imagination restent gelés.
"""
import os, time
import numpy as np, torch, torch.nn.functional as F
from av_phase0 import to_tok0, to_torch, to_np, layout, H, KEYS
from av_world0 import gen_world0, VIEW
from av_judge import DistHead


def _rank(x): r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r
def spear(x, y): return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


@torch.no_grad()
def judge3_data(tgt, om, cfg, st, dev, n=6000, per=2, nb=3, hmin=4, hmax=12, plan_c=3, seed=4343, bs=32, log=print):
    """jeu libre -> ZI (N, npf, d) scènes imaginées ; ZG (N, nb, npf, d) buts ; Y (N, nb) écart de l'œil sur la vraie scène ; C0 (N, nb) écart brut de l'imaginé ; HH (N,) ; SEQ (N,)"""
    T = int(cfg.get("T", 16)); P_ = cfg["P"]; d = cfg["d"]; npf = (H // P_) ** 2; nv = T * npf; md, fr = layout(nv, npf); v = VIEW["0e"]; hmax = min(hmax, T - 1 - plan_c)
    LN = lambda u: F.layer_norm(u.float(), (d,))
    def eye(tok, upto):                          # ce que son œil-cible voit de l'image `upto` quand il a vu les images ≤ upto (comme dans le planificateur)
        vi = torch.from_numpy(np.where((fr <= upto) & (md == 0))[0]).to(dev)[None].expand(len(tok), -1)
        return LN(tgt(torch.gather(tok, 1, vi.unsqueeze(-1).expand(-1, -1, tok.size(-1))), vi))[:, -npf:]
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}; wkw.update(p_out=0.0, nohand=True)
    rng = np.random.default_rng(seed); ZI, ZG, Y, C0, HH, SEQ, CT = [], [], [], [], [], [], []; t_ = time.time()
    for c0 in range(0, n, 500):
        w = to_np([gen_world0(min(500, n - c0), "0e", T, H, seed=seed + c0 // 500, **wkw)])
        for i in range(0, len(w["X"]), bs):
            b = to_torch(w, slice(i, i + bs)); B = len(b["X"]); tok, cmd = to_tok0(b, st, v, P_, dev)
            za = LN(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1))); Zs = za[:, nv:nv + 3 * T].view(B, 3, T, d)    # ouïe, toucher, bras (ce qu'il sent)
            prop, tch = tok[:, nv + 2 * T:, :4], tok[:, nv + T:nv + 2 * T, :8]
            hm = (b["X"] != b["XNH"]).any(-1, keepdim=True)                      # (B, T, H, H, 1) là où est sa main dans chaque image
            for _ in range(per):
                hh = int(rng.integers(hmin, hmax + 1)); t0 = T - 1 - hh if rng.random() < 0.7 else int(rng.integers(plan_c, T - hh)); f = t0 + hh
                c = cmd.clone(); c[:, f + 1:] = 0
                zi = om.roll(eye(tok, t0), c, prop, tch, t0, hh, aud=Zs[:, 0, t0] if om.audio else None, sens=Zs[:, :, t0] if getattr(om, "senses", 0) else None)[0][-1].float()
                zr = eye(tok, f)
                gb = np.concatenate([[f], rng.choice(T, nb - 1, replace=False)])  # buts : la vraie scène d'arrivée (écart ≈ 0) + d'autres instants du même jeu
                Xg = b["X"][:, None].repeat(1, nb, 1, 1, 1, 1); G = b["XNH"][:, gb]                                  # (B, nb, H, H, 3) le monde de l'instant b, sans main
                for q in range(t0 + 1, T):
                    qq = min(q, f); Xg[:, :, q] = torch.where(hm[:, qq][:, None], b["X"][:, qq][:, None], G)       # … avec SA main là où elle sera (le long de son trajet, puis à l'arrivée)
                bg = {k: b[k].repeat_interleave(nb, 0) for k in KEYS}; bg["X"] = Xg.flatten(0, 1); tkg, _ = to_tok0(bg, st, v, P_, dev)
                zg = torch.cat([eye(tkg[j:j + 64], f) for j in range(0, B * nb, 64)]).view(B, nb, npf, d)
                Y.append(((zr[:, None] - zg) ** 2).sum(-1).mean(-1).cpu()); C0.append(((zi[:, None] - zg) ** 2).sum(-1).mean(-1).cpu())
                ZI.append(zi.half().cpu()); ZG.append(zg.half().cpu()); HH.append(torch.full((B,), hh)); SEQ.append(torch.arange(c0 + i, c0 + i + B)); CT.append(b["TOUCH"][:, t0 + 1:f + 1].abs().sum((1, 2)) > 0)   # a-t-il SENTI un contact pendant le plan ?
        log(f"   juge : jeu libre {min(c0 + 500, n)}/{n} | {time.time() - t_:.0f}s")
    return torch.cat(ZI), torch.cat(ZG), torch.cat(Y), torch.cat(C0), torch.cat(HH), torch.cat(SEQ), torch.cat(CT)


def build_judge3(tgt, om, cfg, st, dev, n=6000, steps=4000, seeds=2, file="", log=print):
    """rend juge(z_imaginé (K, npf, d), z_but (K, npf, d)) -> note (K,), petite = près du but (moyenne des têtes). Si `file` existe : rechargé ; sinon appris puis enregistré."""
    d = cfg["d"]; npf = (H // cfg["P"]) ** 2; t_ = time.time()
    def wrap(nets): return lambda zn, zg: torch.stack([net(zn.float(), zg.float()) for net in nets]).mean(0)
    if file and os.path.exists(file):
        sd = torch.load(file, map_location=dev, weights_only=False); nets = []
        for s_ in sd["nets"]: net = DistHead(d, npf).to(dev); net.load_state_dict(s_); net.eval(); nets.append(net)
        log(f"JUGE QUI LIT L'IMAGINÉ : rechargé de {file} ({len(nets)} têtes)"); return wrap(nets)
    ZI, ZG, Y, C0, HH, SEQ, CT = judge3_data(tgt, om, cfg, st, dev, n=n, log=log); N, nb = Y.shape; ly = torch.log1p(Y); mu, sg = float(ly.mean()), float(ly.std()) + 1e-6; yt = (ly - mu) / sg
    tr = torch.where(SEQ < int(0.85 * n))[0]; te = torch.where(SEQ >= int(0.85 * n))[0]; trc, trn = tr[CT[tr]], tr[~CT[tr]]
    log(f"JUGE QUI LIT L'IMAGINÉ : {N} scènes imaginées de jeu libre × {nb} buts (horizons {int(HH.min())}..{int(HH.max())}) | écart de l'œil sur la vraie scène : médiane {float(Y.median()):.1f} "
        f"(but = la scène d'arrivée elle-même : {float(Y[:, 0].median()):.1f}) | écart brut de l'imaginé : médiane {float(C0.median()):.1f} (but = arrivée : {float(C0[:, 0].median()):.1f}) | plans où il a SENTI un contact : {float(CT.float().mean()):.0%} (écart de l'œil, médiane {float(Y[CT][:, 1:].median()):.2f} ; sans contact {float(Y[~CT][:, 1:].median()):.2f}) | {time.time() - t_:.0f}s")
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed); net = DistHead(d, npf).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
        for _ in range(steps):
            s_ = torch.cat([trc[torch.randint(0, len(trc), (192,))], trn[torch.randint(0, len(trn), (64,))]]); k_ = torch.randint(0, nb, (256,))   # 3/4 de plans AVEC contact (là où un objet a pu bouger)
            l = F.smooth_l1_loss(net(ZI[s_].to(dev).float(), ZG[s_, k_].to(dev).float()), yt[s_, k_].to(dev)); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        net.eval(); nets.append(net)
        with torch.no_grad(): pr = torch.stack([torch.cat([net(ZI[c].to(dev).float(), ZG[c, k].to(dev).float()).cpu() for c in te.split(512)]) for k in range(nb)], 1).numpy()
        y, c0, hh = Y[te].numpy(), C0[te].numpy(), HH[te].numpy(); o = slice(1, None); ct = CT[te].numpy()        # (sans le but « scène d'arrivée », trop facile)
        dj, d0, dy = pr[:, o] - pr[:, :1], c0[:, o] - c0[:, :1], y[:, o]                       # « à quel point ce but est plus loin que là où j'arrive »
        log(f"   tête {seed} | jeu libre à part ({len(te)} scènes) — accord (rang) avec l'écart de l'œil sur la VRAIE scène : juge {spear(pr[:, o].ravel(), y[:, o].ravel()):+.2f} | écart brut de l'imaginé {spear(c0[:, o].ravel(), y[:, o].ravel()):+.2f}"
            f" || par horizon (juge / brut) : " + ", ".join(f"h={h_} {spear(pr[hh == h_][:, o].ravel(), y[hh == h_][:, o].ravel()):+.2f} / {spear(c0[hh == h_][:, o].ravel(), y[hh == h_][:, o].ravel()):+.2f}" for h_ in sorted(set(hh.tolist())) if (hh == h_).sum() > 20)
            + f" || plans AVEC CONTACT seulement ({int(ct.sum())}) : juge {spear(pr[ct][:, o].ravel(), y[ct][:, o].ravel()):+.2f} / brut {spear(c0[ct][:, o].ravel(), y[ct][:, o].ravel()):+.2f}"
            + f" || buts PROCHES (écart vrai sous la médiane) : juge {spear(pr[:, o][dy < np.median(dy)], dy[dy < np.median(dy)]):+.2f} / brut {spear(c0[:, o][dy < np.median(dy)], dy[dy < np.median(dy)]):+.2f} | {time.time() - t_:.0f}s")
    if file: torch.save({"nets": [net.state_dict() for net in nets], "mu": mu, "sg": sg, "n": n, "steps": steps}, file); log(f"   juge enregistré : {file}")
    del ZI, ZG
    return wrap(nets)


# ---------------------------------------------------------------- JUGE « QUEL PLAN EST LE MEILLEUR ? » (10 déc. 2026, nuit)
# Le juge ci-dessus apprend UNE note par scène ; le planificateur, lui, lui demande de COMPARER plusieurs suites d'une même scène (« rester » comprise), et c'est là qu'il se
# trompe (il juge une poussée meilleure que rester 13–17 % des fois ; vrai : 2–4 %). Ici il apprend exactement cela, toujours sans Push-T : dans le monde où le bébé a grandi
# (un objet de forme quelconque — JAMAIS un T —, sa main, aucune tâche), depuis une même scène on joue K suites de gestes (rester, des poussées, des gestes au hasard) sur des
# copies du monde. But = le monde tel qu'une de ces suites le laisse (ou un peu plus loin dans la même direction), avec sa main là où elle sera. Cible = l'écart que SON ŒIL
# voit entre la vraie scène obtenue et ce but ; entrée = la scène que son module IMAGINE pour cette suite.
@torch.no_grad()
def judge4_data(Push0, tgt, om, cfg, st, dev, n=3000, K=12, hs=(8, 12), seed=600_000, vmax=0.1, log=print):
    import copy
    T = int(cfg.get("T", 16)); P_ = cfg["P"]; d = cfg["d"]; npf = (H // P_) ** 2; nv = T * npf; md, fr = layout(nv, npf); v = VIEW["0e"]; wk = cfg.get("wkw", {})
    LN = lambda u: F.layer_norm(u.float(), (d,))
    def eye(tok, upto):
        vi = torch.from_numpy(np.where((fr <= upto) & (md == 0))[0]).to(dev)[None].expand(len(tok), -1)
        return LN(tgt(torch.gather(tok, 1, vi.unsqueeze(-1).expand(-1, -1, tok.size(-1))), vi))[:, -npf:]
    def eye_x(b1, X):                            # la suite d'images X (n, T, H, H, 3) [0..1] vue par son œil jusqu'à la dernière image (les autres sens ne sont pas lus)
        out = []
        for j in range(0, len(X), 48):
            bK = {k: x.expand(len(X[j:j + 48]), *x.shape[1:]).clone() for k, x in b1.items()}; bK["X"] = torch.from_numpy((X[j:j + 48] * 255).round().astype(np.uint8))
            out.append(eye(to_tok0(bK, st, v, P_, dev)[0], T - 1))
        return torch.cat(out)
    rng = np.random.default_rng(seed); ZI, ZG, Y, C0, MV, HH = [], [], [], [], [], []; t_ = time.time(); ep = seed; nT = 0
    while len(ZI) < n:
        ep += 1; env = Push0(ep, task="objet", damp=wk.get("damp", 0.0), echo=wk.get("echo", 0.0), shape_phys=bool(wk.get("shape_phys", False)), L=T, obj_scale=wk.get("obj_scale", 1.0) if rng.random() < 0.5 else 1.0)
        if env.kind == 3: nT += 1; continue                                # jamais un T
        hh = int(hs[rng.integers(len(hs))]); t0 = T - 1 - hh; mode = rng.random(); w_ = rng.normal(0, 0.04, 2)
        for _ in range(t0):                                                # un bout de jeu libre avant (il va vers l'objet, ou il erre)
            dv = env.P - env.Hp; w_ = 0.7 * w_ + 0.3 * rng.normal(0, 0.05, 2)
            env.step(np.clip(dv / (np.linalg.norm(dv) + 1e-9) * rng.uniform(0.01, 0.07) + rng.normal(0, 0.02, 2) if mode < 0.6 else w_, -vmax, vmax))
        hv = env.P - env.Hp; dn = float(np.linalg.norm(hv)) + 1e-9; pl = np.zeros((K, hh, 2), np.float32); nq = K // 2
        an = rng.normal(0, 0.6, nq); sp = np.minimum(vmax, (dn + rng.uniform(-0.05, 0.25, nq)).clip(0.02) / hh)
        pl[1:1 + nq] = (np.stack([np.cos(an) * hv[0] - np.sin(an) * hv[1], np.sin(an) * hv[0] + np.cos(an) * hv[1]], 1) / dn * sp[:, None])[:, None]        # à travers l'objet (angle et vitesse variés)
        ns = 4; rp = -(-hh // ns); pl[1 + nq:] = np.clip(rng.normal(0, 0.06, (K - 1 - nq, ns, 2)), -vmax, vmax).repeat(rp, 1)[:, :hh]                          # gestes au hasard (4 morceaux droits)
        Xk = env.X; XR = np.repeat(env.X[None, :T], K, 0).copy(); EP, EA = [], []
        for k in range(K):
            e2 = copy.deepcopy(env)
            for j, ac in enumerate(pl[k]): e2.step(ac, render=False); XR[k, t0 + 1 + j] = e2.frame(e2.P, e2.Hp)
            EP.append(e2.P.copy()); EA.append(e2.ang)
        EP = np.array(EP); mv = np.linalg.norm(EP - env.P, axis=1) * H; mk = np.where(mv >= 1.0)[0]
        if len(mk) == 0 and rng.random() < 0.8: continue                   # (peu de scènes où aucune suite ne déplace l'objet)
        j0 = int(rng.choice(mk)) if len(mk) else 0; g0 = (EP[j0], EA[j0])  # but 1 : le monde tel qu'une des suites le laisse
        if len(mk): j1 = int(rng.choice(mk)); al = rng.uniform(1.5, 3.0); g1 = (env.P + al * (EP[j1] - env.P), env.ang + al * (EA[j1] - env.ang) + rng.normal(0, 0.4))   # but 2 : plus loin dans la direction d'une poussée
        else: a_ = rng.uniform(0, 2 * np.pi); g1 = (env.P + rng.uniform(0.06, 0.2) * np.array([np.cos(a_), np.sin(a_)]), env.ang + rng.normal(0, 0.6))
        g1 = (np.clip(g1[0], env.rc, 1 - env.rc).astype(np.float32), float(g1[1]))
        b1 = env.batch(0); tok, cmd0 = to_tok0(b1, st, v, P_, dev); za = LN(tgt(tok, torch.arange(tok.size(1), device=dev)[None]))
        cmd = cmd0.expand(K, -1, -1).clone(); cmd[:, t0 + 1:] = 0; cmd[:, t0 + 1:t0 + 1 + hh] = torch.from_numpy(pl).to(dev) / 0.05
        sens = torch.stack([za[0, nv + t0], za[0, nv + T + t0], za[0, nv + 2 * T + t0]])[None].expand(K, -1, -1) if getattr(om, "senses", 0) else None
        zi = om.roll(eye(tok, t0).float().expand(K, -1, -1), cmd, tok[:, nv + 2 * T:, :4].expand(K, -1, -1), tok[:, nv + T:nv + 2 * T, :8].expand(K, -1, -1), t0, hh,
                     aud=za[:, nv + t0].expand(K, -1) if om.audio else None, sens=sens)[0][-1].float()
        zr = eye_x(b1, XR); h0 = env.PROP[env.t, :2]; cu = np.cumsum(pl, 1); XG = np.repeat(env.X[None, None, :T], 2, 0).repeat(K, 1).copy()                  # (2, K, T, H, H, 3)
        for gi, (gp, ga) in enumerate((g0, g1)):
            for k in range(K):
                for j in range(hh): XG[gi, k, t0 + 1 + j] = env.frame(gp, np.clip(h0 + cu[k, j], env.Rh, 1 - env.Rh), ga)                                         # le but avec SA main là où elle sera
        zg = eye_x(b1, XG.reshape(2 * K, *XG.shape[2:])).view(2, K, npf, d)
        Y.append(((zr[None] - zg) ** 2).sum(-1).mean(-1).t().cpu()); C0.append(((zi[None] - zg) ** 2).sum(-1).mean(-1).t().cpu())                                 # (K, 2)
        ZI.append(zi.half().cpu()); ZG.append(zg.transpose(0, 1).half().cpu()); MV.append(torch.from_numpy(mv).float()); HH.append(hh)
        if len(ZI) % 250 == 0: log(f"   juge : {len(ZI)}/{n} scènes × {K} suites (T écartés : {nT}) | {time.time() - t_:.0f}s")
    return torch.stack(ZI), torch.stack(ZG), torch.stack(Y), torch.stack(C0), torch.stack(MV), torch.tensor(HH)


def build_judge4(Push0, tgt, om, cfg, st, dev, n=3000, steps=6000, seeds=2, file="", log=print):
    d = cfg["d"]; npf = (H // cfg["P"]) ** 2; t_ = time.time()
    ZI, ZG, Y, C0, MV, HH = judge4_data(Push0, tgt, om, cfg, st, dev, n=n, log=log); N, K = Y.shape[:2]; ly = torch.log1p(Y); mu, sg = float(ly.mean()), float(ly.std()) + 1e-6; yt = (ly - mu) / sg
    ntr = int(0.85 * N); te = torch.arange(ntr, N)
    log(f"JUGE « QUEL PLAN EST LE MEILLEUR ? » : {N} scènes de jeu libre (sans T) × {K} suites × 2 buts | écart de l'œil sur la vraie scène : médiane {float(Y.median()):.2f} ; rester {float(Y[:, 0].median()):.2f} | "
        f"écart brut de l'imaginé : médiane {float(C0.median()):.1f} | suites qui déplacent l'objet (≥ 1 px) : {float((MV >= 1).float().mean()):.0%} | suites VRAIMENT meilleures que rester : {float((Y[:, 1:] < Y[:, :1]).float().mean()):.0%} | {time.time() - t_:.0f}s")
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed); net = DistHead(d, npf).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
        for _ in range(steps):
            s_ = torch.randint(0, ntr, (24,)); g_ = torch.randint(0, 2, (24,)); y_ = yt[s_, :, g_].to(dev)                      # 24 scènes × toutes leurs suites, un but chacune
            p_ = net(ZI[s_].flatten(0, 1).to(dev).float(), ZG[s_, :, g_].flatten(0, 1).to(dev).float()).view(24, K)
            l = F.smooth_l1_loss(p_, y_) + F.smooth_l1_loss(p_ - p_.mean(1, keepdim=True), y_ - y_.mean(1, keepdim=True))        # la note, et surtout l'ÉCART entre les suites d'une même scène
            opt.zero_grad(); l.backward(); opt.step(); sch.step()
        net.eval(); nets.append(net)
        with torch.no_grad(): pr = torch.stack([torch.cat([net(ZI[c].flatten(0, 1).to(dev).float(), ZG[c, :, g].flatten(0, 1).to(dev).float()).view(len(c), K).cpu() for c in te.split(32)]) for g in range(2)], 2).numpy()
        y, c0, mv = Y[te].numpy(), C0[te].numpy(), MV[te].numpy(); R = {"juge": [], "brut": []}; top = {"juge": [], "brut": []}
        for i in range(len(te)):
            for g in range(2):
                if np.ptp(y[i, :, g]) < 1e-6: continue
                for nm, x in (("juge", pr[i, :, g]), ("brut", c0[i, :, g])): R[nm].append(spear(x, y[i, :, g])); top[nm].append(_rank(y[i, :, g])[int(x.argmin())] / (K - 1))
        bs = lambda x: float((x[:, 1:] < x[:, :1]).mean()); pm = mv[:, 1:, None].repeat(2, 2) >= 1
        log(f"   tête {seed} | scènes à part ({len(te)}) — classement des {K} suites d'une MÊME scène, accord avec l'œil sur la vraie scène : juge {np.mean(R['juge']):+.2f} | écart brut de l'imaginé {np.mean(R['brut']):+.2f}"
            f" || rang VRAI de la suite qu'il préfère (0 % = la meilleure) : juge {np.mean(top['juge']):.0%} | brut {np.mean(top['brut']):.0%}"
            f" || suites jugées meilleures que rester : juge {bs(pr):.0%} | brut {bs(c0):.0%} | en vrai {bs(y):.0%}"
            f" || parmi les suites qui déplacent l'objet : juge {float((pr[:, 1:] < pr[:, :1])[pm].mean()):.0%} | brut {float((c0[:, 1:] < c0[:, :1])[pm].mean()):.0%} | en vrai {float((y[:, 1:] < y[:, :1])[pm].mean()):.0%} | {time.time() - t_:.0f}s")
    if file: torch.save({"nets": [net.state_dict() for net in nets], "mu": mu, "sg": sg, "n": n, "steps": steps}, file); log(f"   juge enregistré : {file}")
    del ZI, ZG
    return lambda zn, zg: torch.stack([net(zn.float(), zg.float()) for net in nets]).mean(0)
