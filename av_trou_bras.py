"""
FILM À TROU, test qui tranche (13 déc. 2026, accord user) : le cas le plus simple et entièrement déterminé, et cette fois L'ŒIL APPREND AUSSI (sur une copie).
  début = 2 à 5 images AVEC sa main et tous ses sens ; plus tard = UNE image AVEC sa main (la vue seulement) ; il ne remplit QUE SON BRAS du milieu ;
  gestes du milieu = signal « inconnu » appris. Cibles = latents de l'œil-cible GELÉ sur le film vécu (pas d'effondrement possible : la cible ne bouge pas).
  Une part des tirages reste l'ancienne devinette « imagine la suite avec tes gestes » (tous les sens).
Question : le lien IMAGE -> BRAS s'apprend-il quand l'œil peut apprendre ? (œil gelé : direction +0,29 -> +0,58 puis plateau). --eye 0 = œil gelé (contrôle).
MESURE tous les --every pas, films jamais vus, début = images 0..3, fin = image 15 (sonde linéaire latent du bras -> main, instrument).
  python av_trou_bras.py --ckpt .../bebe5loc_0e_70k.pt --out /kaggle/working/trou_bras.pt
"""
import argparse, copy, math, time, multiprocessing as mp
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW
from av_resume import ridge
from av_trou_train import wrap


def _gen(job):
    seed, wkw, T = job; return to_np([gen_world0(256, "0e", T, H, seed=seed, **wkw)])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=10000); p.add_argument("--bs", type=int, default=48)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--lr_eye", type=float, default=1e-4); p.add_argument("--eye", type=int, default=1, help="1 : l'œil (copie) apprend aussi ; 0 : œil gelé")
    p.add_argument("--share", type=float, default=0.8); p.add_argument("--reuse", type=int, default=2); p.add_argument("--workers", type=int, default=3); p.add_argument("--every", type=int, default=2000); p.add_argument("--lots", type=int, default=6)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); rng = np.random.default_rng(0)
    pool = mp.get_context("fork").Pool(a.workers)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    for q in list(baby.parameters()) + list(tgt.parameters()): q.requires_grad_(False)
    eye = copy.deepcopy(baby)                                         # la copie dont l'œil apprend ; le bébé d'origine n'est pas touché
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    pred = wrap(baby.pred, d).to(dev).train(); groups = [{"params": list(pred.parameters()), "lr": a.lr}]
    if a.eye:
        for q in eye.enc.parameters(): q.requires_grad_(True)
        groups.append({"params": list(eye.enc.parameters()), "lr": a.lr_eye})
    opt = torch.optim.AdamW(groups, weight_decay=0.01); allp = [q for g_ in groups for q in g_["params"]]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"); arm = nv + 2 * T + np.arange(T)
    log(f"paramètres qui apprennent : imagination {sum(q.numel() for q in pred.parameters() if q.requires_grad) / 1e6:.2f} M")
    log(f"FILM À TROU, BRAS SEUL, image de fin AVEC sa main ; œil {'qui APPREND (copie)' if a.eye else 'GELÉ'} ; {a.steps} pas, lots de {a.bs}, part « film à trou » {a.share:.0%}")

    def fill(tok, cmd, t0, e, end=True, known=False, grad=False):    # -> latents du bras remplis aux images t0+1..e (sauf e si son bras est montré : jamais ici), indices
        B = len(tok); cm = (fr <= t0) | (((md == 0) & (fr == e)) if end else False); ti0 = arm[t0 + 1:e + 1]
        ci = torch.from_numpy(np.where(cm)[0]).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
        with torch.set_grad_enabled(grad and bool(a.eye)), ac(): ctx = eye.context(_gather(tok, ci), ci)
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1)
        if not known: c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
        with ac(): pr = pred(ctx, ti, c3, ci)
        return pr, ti, ti0

    EV, Xa, Ya = [], [], []
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=333_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        if c0 >= a.lots // 2: EV.append((b, w0["HAND"] * H)); continue
        for i in range(0, 250, 50):
            with torch.no_grad(), ac(): tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy((w0["HAND"][i:i + 50] * H).reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = ridge(Xa[:cut], Ya[:cut]); HD = np.concatenate([x[1] for x in EV]); nrm = lambda q: np.linalg.norm(q, axis=-1)
    log(f"sonde (instrument) bras -> main sur de vrais latents jamais vus : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()):.2f} px | {time.time() - t_:.0f}s")

    def evalue(it):
        pred.eval(); t0, e = 3, T - 1; dt = HD[:, e] - HD[:, t0]; far = nrm(dt) > 6; mid = np.arange(t0 + 1, e); hd = HD[:, mid]
        log(f"\n=== MESURE au pas {it} ({len(HD)} films jamais vus ; grands trajets = main qui parcourt plus de 6 px : {far.mean():.0%}) | {time.time() - t_:.0f}s")
        log(f"   erreur sur la main au milieu, grands trajets — repères : recopier {nrm(HD[:, t0:t0 + 1] - hd)[far].mean():.2f} px ; ligne droite vers la vraie fin {nrm(HD[:, t0:t0 + 1] + ((mid - t0) / (e - t0))[None, :, None] * dt[:, None] - hd)[far].mean():.2f} px")
        for nm, end, known in (("gestes inconnus + IMAGE DE FIN (la devinette)", True, False), ("gestes inconnus, fin cachée (repère bas)", False, False), ("gestes connus, fin cachée (ce qu'il savait déjà)", False, True)):
            pos = []
            for b, _ in EV:
                for i in range(0, 250, 50):
                    with torch.no_grad():
                        tok, cmd = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); pr, _, _ = fill(tok, cmd, t0, e, end, known); pr = pr.float().cpu(); pos.append(fh(pr.flatten(0, 1)).view(len(pr), -1, 2).numpy())
            pos = np.concatenate(pos); dp = pos[:, -1] - HD[:, t0]; cos = (dp * dt).sum(-1) / (nrm(dp) * nrm(dt) + 1e-9)
            log(f"   {nm:>50s} : erreur {nrm(pos[:, :-1] - hd)[far].mean():.2f} px | main de fin à {nrm(pos[:, -1] - HD[:, e])[far].mean():.2f} px | direction {np.nanmean(cos[far]):+.2f} | ampleur {nrm(dp)[far].mean() / nrm(dt)[far].mean():.0%}")
        pred.train()

    evalue(0); jobs = []; seed = 80_000_000; it = 0; R = {}
    while it < a.steps:
        while len(jobs) < 6: jobs.append(pool.apply_async(_gen, ((seed, wkw, T),))); seed += 1
        w = jobs.pop(0).get(); b = {k_: torch.from_numpy(x) for k_, x in w.items()}; n_ = len(b["X"])
        for _ in range(a.reuse):
            perm = torch.randperm(n_)
            for i in range(0, n_ - a.bs + 1, a.bs):
                bb = {k_: x[perm[i:i + a.bs]] for k_, x in b.items()}
                with torch.no_grad(), ac(): tok, cmd = to_tok0(bb, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(a.bs, -1)).float(), (d,))
                if rng.random() < a.share:
                    kind = "trou"; t0 = int(rng.integers(1, 5)); e = int(rng.integers(t0 + 4, T)); pr, ti, ti0 = fill(tok, cmd, t0, e, grad=True)
                else:                                                # ancienne devinette : imagine la suite (tous les sens) avec tes gestes
                    kind = "suite"; t0 = int(rng.integers(3, T - 2)); ti0 = np.where((fr > t0) & (fr <= t0 + 8))[0]; ci = torch.from_numpy(np.where(fr <= t0)[0]).to(dev).expand(a.bs, -1); ti = torch.from_numpy(ti0).to(dev).expand(a.bs, -1)
                    with torch.set_grad_enabled(bool(a.eye)), ac(): ctx = eye.context(_gather(tok, ci), ci)
                    with ac(): pr = pred(ctx, ti, torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1), ci)
                er = (pr.float() - _gather(z, ti)).abs().mean(-1); mt = torch.from_numpy(md[ti0]).to(dev); per = {k_: er[:, mt == k_].mean() for k_ in range(4) if bool((mt == k_).any())}; loss = sum(per.values()) / len(per)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(allp, 1.0); scaler.step(opt); scaler.update(); sch.step(); it += 1
                R.setdefault(kind, []).append(float(per[3].detach()))
                if it % 500 == 0: log(f"   pas {it}/{a.steps} | erreur sur le bras — " + " | ".join(f"{k_} {np.mean(x):.3f}" for k_, x in sorted(R.items())) + f" | {time.time() - t_:.0f}s"); R = {}
                if it % 1000 == 0 or it == a.steps: torch.save({"pred": pred.state_dict(), "enc": eye.enc.state_dict(), "it": it, "eye": a.eye}, a.out)
                if it % a.every == 0 or it == a.steps: evalue(it)
                if it >= a.steps: break
            if it >= a.steps: break
    pool.terminate(); log(f"fini : {a.out} | total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
