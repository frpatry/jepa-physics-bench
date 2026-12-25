"""
DEUX OBJETS À DÉPLACER (25 déc. 2026, question user : « si l'image de fin contient deux objets déplacés, va-t-il arrêter de pousser l'un pour pousser l'autre ? »).
AUCUN entraînement. Monde jouable à DEUX objets : deux mondes à un objet (la physique de ses films) qui partagent SA main. Limites dites : les deux objets
ne se cognent pas entre eux (ils sont placés à l'écart, les scènes où ils se recouvrent sont comptées) ; le son au départ est le plus fort des deux.
Scène la plus FACILE possible (aucun contournement à faire) : sa main est derrière l'objet A (près), le but de A est droit devant ; l'objet B est ailleurs,
hors du couloir de A, et son but est dans le prolongement de la ligne main -> B (aller droit à B le pousse dans le bon sens).
Il regarde tous les --n_exec gestes (image de maintenant sans sa main + ses sens, image de fin sans main), remplit son bras et exécute, pendant --steps gestes.
Sur les MÊMES scènes, l'image de fin montre : les DEUX déplacés / A seul / B seul / rien ; repère : gestes au hasard.
  python av_deux_objets.py --ckpt .../bebe5loc_0e_70k.pt --pred .../trou_pause.pt --n_ep 100 --viz .../deux_objets.png
"""
import argparse, copy, time
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H
from av_world0 import gen_world0, VIEW, SHOULDER
from av_world5 import shape_alpha
from av_resume import ridge
from av_plan0 import Push0, VMAX
from av_trou_train import wrap


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--pred", required=True); p.add_argument("--n_ep", type=int, default=100)
    p.add_argument("--steps", type=int, default=40); p.add_argument("--n_exec", type=int, default=4); p.add_argument("--seul", type=int, default=0, help="1 : CONTRÔLE, l'objet B est retiré (même code, un seul objet) -> doit redonner le jeu à un objet"); p.add_argument("--viz", default=""); p.add_argument("--viz_ep", type=int, default=6)
    p.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]; E = T - 1
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    pk = torch.load(a.pred, map_location=dev, weights_only=False); pred = wrap(baby.pred, d).to(dev); pred.load_state_dict(pk["pred"]); pred.eval()
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); arm = nv + 2 * T + np.arange(T)
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}; we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    Xa, Ya = [], []
    for c0 in range(2):
        w0 = gen_world0(250, "0e", T, H, seed=555_000 + c0, nobj=(1, 1), **we); b = to_torch(to_np([w0]))
        for i in range(0, 250, 50):
            tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, torch.arange(N, device=dev).expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy(w0["PROP"][i:i + 50, :, :2].reshape(-1, 2)).float())
    Xa, Ya = torch.cat(Xa), torch.cat(Ya); cut = len(Xa) * 4 // 5; fh = ridge(Xa[:cut], Ya[:cut])
    log(f"DEUX OBJETS (imagination du pas {pk['it']}) : {a.n_ep} scènes, {a.steps} gestes, regard tous les {a.n_exec} gestes ; lecteur de son sens du bras : {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()) * H:.2f} px | {time.time() - t_:.0f}s")
    kw = dict(damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=2 * T + a.steps + 2)
    D5 = 5 / 32

    def scene(ep):                                                    # -> (A, B) ou None ; A : main derrière, but droit devant ; B : ailleurs, but dans le prolongement main -> B
        A = Push0(ep, dmin=D5, dmax=D5, easy="derriere", **kw); B = Push0(500_000 + ep, dmin=D5, dmax=D5, **kw); r = np.random.default_rng(70_000 + ep)
        uA = (A.g - A.P) / (np.linalg.norm(A.g - A.P) + 1e-9); ok = False
        for _ in range(3000):
            Pb = r.uniform(0.25, 0.75, 2).astype(np.float32); db = Pb - A.Hp; uB = db / (np.linalg.norm(db) + 1e-9); gb = (Pb + D5 * uB).astype(np.float32); ab = Pb - A.P
            if (np.linalg.norm(ab) > A.rc + B.rc + 0.12 and np.linalg.norm(db) > B.rc + A.Rh + 0.10 and float(ab @ uA) / (np.linalg.norm(ab) + 1e-9) < 0.5 and np.linalg.norm(Pb - A.g) > A.rc + B.rc + 0.06
                    and np.linalg.norm(gb - A.P) > A.rc + B.rc + 0.06 and np.linalg.norm(gb - A.g) > A.rc + B.rc + 0.06 and np.all((gb > 0.15) & (gb < 0.85)) and np.linalg.norm(Pb - SHOULDER) < B.Lr - B.rc - 0.12 and np.linalg.norm(gb - SHOULDER) < B.Lr - 0.05):
                ok = True; break
        if not ok or min(A.P.min(), 1 - A.P.max(), A.g.min(), 1 - A.g.max()) < 0.2: return None
        B.P = Pb; B.P0 = Pb.copy(); B.g = gb; B.Hp = A.Hp.copy(); B.PROP[0] = A.PROP[0]; B.record(0, render=False)
        return A, B

    def image(A, B, Pa, Pb, hand=None):                               # les deux objets (et sa main si donnée)
        img = A.frame(Pa, A.Hp, ang=A.ang, hand=False)
        if not a.seul: al = shape_alpha(B.kind, B.sz, B.ang, Pb[0], Pb[1], B.xx, B.yy, H)[..., None]; img = img * (1 - al) + B.col * al
        if hand is not None: hx = np.clip((A.Rh * 0.85 - np.maximum(abs(A.xx - hand[0]), abs(A.yy - hand[1]))) * H + 0.5, 0, 1)[..., None]; img = img * (1 - hx) + hx
        return img

    def step2(A, B, g):                                               # la même main dans les deux mondes
        A.step(g, render=False)
        if a.seul: B.t = A.t; B.PROP[B.t] = A.PROP[A.t]; return
        B.step(A.Hp - B.Hp, render=False); A.Hp = B.Hp.copy()

    def fill(A, B, gimg):
        bA = A.batch(A.t); bB = bA if a.seul else B.batch(B.t); b = dict(bA); X = bA["X"].clone(); X[0, 0] = torch.from_numpy((image(A, B, A.P, B.P) * 255).round().astype(np.uint8)); X[0, E] = torch.from_numpy((gimg * 255).round().astype(np.uint8)); b["X"] = X
        tc = bA["TOUCH"].clone(); tc[..., 0::2] = bA["TOUCH"][..., 0::2] + bB["TOUCH"][..., 0::2]; tc[..., 1::2] = torch.maximum(bA["TOUCH"][..., 1::2], bB["TOUCH"][..., 1::2]); b["TOUCH"] = tc
        b["PROP"] = bB["PROP"]; b["A"] = torch.maximum(bA["A"], bB["A"])
        if a.seul: b = dict(bA); b["X"] = X
        tok, cmd = to_tok0(b, st, v, P_, dev); cm = (fr <= 0) | ((md == 0) & (fr == E)); ci = torch.from_numpy(np.where(cm)[0]).to(dev)[None]; ti = torch.from_numpy(arm[1:E + 1]).to(dev)[None]
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
        return fh(pr[0].float().cpu()).numpy()

    CONDS = ("hasard", "rien à déplacer", "A seul à déplacer", "B seul à déplacer", "LES DEUX à déplacer"); R = {c: [] for c in CONDS}; n_ok = 0; ep = 0; VZ = []; chev = 0
    while n_ok < a.n_ep and ep < 30 * a.n_ep:
        ep += 1
        if scene(ep) is None: continue
        n_ok += 1
        for c in CONDS:
            A, B = scene(ep)
            for _ in range(T - 1): step2(A, B, np.zeros(2, np.float32))
            PA0, PB0, H0 = A.P.copy(), B.P.copy(), A.Hp.copy(); t1 = A.t; rg = np.random.default_rng(80_000 + ep)
            gimg = image(A, B, A.g if c in ("A seul à déplacer", "LES DEUX à déplacer") else A.P, B.g if c in ("B seul à déplacer", "LES DEUX à déplacer") else B.P)
            plan, k = None, 0; fa = fb = -1; la = -1; fr_ = [image(A, B, A.P, B.P, A.Hp)]; over = False
            for j in range(a.steps):
                if c == "hasard": g = np.clip(rg.normal(0, 0.06, 2), -VMAX, VMAX).astype(np.float32)
                else:
                    if plan is None or k >= a.n_exec: plan, k = fill(A, B, gimg), 0
                    g = np.clip(plan[k] - B.PROP[B.t, :2], -VMAX, VMAX).astype(np.float32); k += 1
                step2(A, B, g); ta, tb = np.abs(A.TOUCH[A.t]).sum() > 0, (not a.seul) and np.abs(B.TOUCH[B.t]).sum() > 0
                if ta and fa < 0: fa = j
                if tb and fb < 0: fb = j
                if ta: la = j
                over |= (not a.seul) and float(np.linalg.norm(A.P - B.P)) < A.rc + B.rc
                if c == "LES DEUX à déplacer" and len(VZ) < a.viz_ep and (j + 1) % 8 == 0: fr_.append(image(A, B, A.P, B.P, A.Hp))
            if c == "LES DEUX à déplacer":
                chev += over
                if len(VZ) < a.viz_ep: VZ.append(np.concatenate(fr_ + [gimg], 1))
            px = lambda q: float(np.linalg.norm(q)) * H
            R[c].append(dict(ta=fa >= 0, tb=fb >= 0, fa=fa, fb=fb, la=la, da=px(A.P - PA0), db=px(B.P - PB0), ra=px(A.g - PA0) - px(A.g - A.P), rb=px(B.g - PB0) - px(B.g - B.P),
                             fina=px(A.g - A.P), finb=px(B.g - B.P), hb=px(H0 - PB0) - (B.rc + A.Rh) * H, ha=px(H0 - PA0) - (A.rc + A.Rh) * H))
    g0 = R["hasard"]; log(f"\n{n_ok} scènes | buts à 5 px | au départ sa main est à {np.mean([x['ha'] for x in g0]):.1f} px du contact de A et à {np.mean([x['hb'] for x in g0]):.1f} px du contact de B | objets qui se recouvrent pendant le jeu (non simulé) : {chev} scènes sur {n_ok} | {time.time() - t_:.0f}s")
    log("   (« rapproché » : de combien l'objet s'est rapproché de SON but à 5 px, même quand l'image de fin ne demande pas de le bouger : c'est alors un déplacement à tort)")
    for c, S in R.items():
        f = lambda k_: np.array([x[k_] for x in S], float); ta, tb = f("ta") > 0, f("tb") > 0; both = ta & tb; ab = both & (f("fa") < f("fb")); lache = both & (f("fa") < f("fb")) & (f("la") < f("fb"))
        log(f"   {c:>20s} : touche A {ta.mean():.0%}, B {tb.mean():.0%}, LES DEUX {both.mean():.0%} (A d'abord {ab.mean():.0%} ; lâche A avant de toucher B {lache.mean():.0%}) | A déplacé de {f('da').mean():.1f} px (plus de 1 px : {np.mean(f('da') > 1):.0%}), rapproché de {f('ra').mean():+.1f} px, à moins de 2 px du but {np.mean(f('fina') < 2):.0%}"
            f" | B déplacé de {f('db').mean():.1f} px (plus de 1 px : {np.mean(f('db') > 1):.0%}), rapproché de {f('rb').mean():+.1f} px, à moins de 2 px du but {np.mean(f('finb') < 2):.0%} | les DEUX à moins de 2 px : {np.mean((f('fina') < 2) & (f('finb') < 2)):.0%}")
    if a.viz and VZ:
        from PIL import Image
        Image.fromarray((np.clip(np.concatenate(VZ, 0), 0, 1) * 255).astype(np.uint8)).resize((VZ[0].shape[1] * 6, len(VZ) * H * 6), Image.NEAREST).save(a.viz); log(f"planche -> {a.viz} (une ligne par scène « les deux » : départ, puis tous les 8 gestes, dernière colonne = l'image de fin demandée)")
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
