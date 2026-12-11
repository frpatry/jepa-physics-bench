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
