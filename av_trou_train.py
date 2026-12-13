"""
APPRENDRE LE FILM À TROU (13 déc. 2026, idée user, option 1 : l'ŒIL RESTE GELÉ, seule l'imagination du bébé apprend la nouvelle devinette).
Devinette, sur le JEU LIBRE, sans étiquette (cibles = latents de son œil-cible, comme toujours) :
  on lui montre le DÉBUT d'un film (images 0..t0, tous ses sens) et UNE IMAGE PLUS TARD (la vue seulement) ; tout le milieu est caché (images, bras, toucher, ouïe) ;
  les gestes du milieu sont marqués INCONNUS (un signal appris à part, pas des gestes nuls qui diraient « je ne bouge pas ») ; il remplit tout. La longueur du trou varie.
Pour ne rien perdre, une part des tirages reste l'ancienne devinette « imagine la suite avec tes gestes ».
On part d'une COPIE de son imagination ; l'œil, l'œil-cible et l'imagination d'origine ne sont pas modifiés. Sortie : la nouvelle imagination seule (--out).
  python av_trou_train.py --ckpt .../bebe5loc_0e_70k.pt --out /kaggle/working/trou_pred.pt
"""
import argparse, copy, math, time, multiprocessing as mp
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, layout, _gather, PredAC, H
from av_world0 import gen_world0


class EcUnk(nn.Module):                           # gestes (B, T, 3) : 2 nombres du geste + 1 drapeau « geste inconnu » -> le signal appris remplace le geste
    def __init__(s, ec, d): super().__init__(); s.ec = ec; s.unk = nn.Parameter(torch.zeros(d))
    def forward(s, c): return s.ec(c) if c.size(-1) == 2 else s.ec(c[..., :2]) * (1 - c[..., 2:3]) + s.unk.to(c.dtype) * c[..., 2:3]


def wrap(pred, d):
    assert isinstance(pred, PredAC), "film à trou : écrit pour le prédicteur unique (PredAC)"
    pred = copy.deepcopy(pred); pred.ec = EcUnk(pred.ec, d)
    for q in pred.parameters(): q.requires_grad_(True)             # ⚠ 13 déc. : la copie héritait du gel du bébé -> seul le signal « inconnu » apprenait (essais œil gelé du jour = nuls)
    return pred


def _gen(job):
    seed, wkw, T = job; return to_np([gen_world0(256, "0e", T, H, seed=seed, **wkw)])


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=6000); p.add_argument("--bs", type=int, default=48); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--share", type=float, default=0.7, help="part des tirages « film à trou » (le reste : imagine la suite avec tes gestes)"); p.add_argument("--reuse", type=int, default=2); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); rng = np.random.default_rng(0)
    pool = mp.get_context("fork").Pool(a.workers)                 # les ouvriers qui fabriquent les films, créés AVANT de toucher au GPU
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    for q in list(baby.parameters()) + list(tgt.parameters()): q.requires_grad_(False)
    from av_world0 import VIEW
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); N = len(md)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}
    pred = wrap(baby.pred, d).to(dev).train(); opt = torch.optim.AdamW(pred.parameters(), a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    log(f"APPRENDRE LE FILM À TROU : œil gelé, imagination copiée ({sum(q.numel() for q in pred.parameters()) / 1e6:.1f} M de paramètres), {a.steps} pas, lots de {a.bs}, part « film à trou » {a.share:.0%}, monde du bébé {wkw}")
    jobs = []; seed = 60_000_000; it = 0; R = {}
    def draw():
        if rng.random() < a.share:                                   # FILM À TROU : début + une image plus tard, gestes du milieu inconnus
            t0 = int(rng.integers(1, 5)); e = int(rng.integers(t0 + 4, T)); cm = (fr <= t0) | ((md == 0) & (fr == e)); tg = (fr > t0) & (fr <= e) & ~cm; return "trou", cm, tg, t0
        t0 = int(rng.integers(3, T - 2)); return "suite", fr <= t0, (fr > t0) & (fr <= t0 + 8), None      # IMAGINE LA SUITE avec tes gestes (ancienne devinette)
    while it < a.steps:
        while len(jobs) < 6: jobs.append(pool.apply_async(_gen, ((seed, wkw, T),))); seed += 1
        w = jobs.pop(0).get(); b = {k_: torch.from_numpy(x) for k_, x in w.items()}; n_ = len(b["X"])
        for _ in range(a.reuse):
            perm = torch.randperm(n_)
            for i in range(0, n_ - a.bs + 1, a.bs):
                ix = perm[i:i + a.bs]; kind, cm, tg, t0 = draw(); ci = torch.from_numpy(np.where(cm)[0]).to(dev).expand(a.bs, -1); ti0 = np.where(tg)[0]; ti = torch.from_numpy(ti0).to(dev).expand(a.bs, -1)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    tok, cmd = to_tok0({k_: x[ix] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(a.bs, -1)).float(), (d,)); ctx = baby.context(_gather(tok, ci), ci)
                    c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1)
                    if kind == "trou": c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(ctx, ti, c3, ci)
                er = (pr.float() - _gather(z, ti)).abs().mean(-1); mt = torch.from_numpy(md[ti0]).to(dev); per = [er[:, mt == k_].mean() for k_ in range(4)]; loss = sum(per) / 4      # chaque sens pèse autant (sinon le bras = 12 jetons sur 800)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(pred.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); it += 1
                r_ = R.setdefault(kind, []); r_.append([float(x) for x in per])
                if it % 200 == 0:
                    log(f"   pas {it}/{a.steps} | " + " | ".join(f"{k_} : vue {np.mean(x, 0)[0]:.3f} ouïe {np.mean(x, 0)[1]:.3f} toucher {np.mean(x, 0)[2]:.3f} bras {np.mean(x, 0)[3]:.3f}" for k_, x in R.items()) + f" | {time.time() - t_:.0f}s"); R = {}
                if it % 1000 == 0 or it == a.steps: torch.save({"pred": pred.state_dict(), "it": it, "share": a.share}, a.out)
                if it >= a.steps: break
            if it >= a.steps: break
    pool.terminate(); log(f"fini : {a.out} | total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
