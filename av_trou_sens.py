"""
FILM À TROU, 2e essai (13 déc. 2026, idées user) : il remplit le milieu AVEC SES SENS (bras, toucher, ouïe), pas les images. ŒIL GELÉ, copie de l'imagination.
Devinette, sur le JEU LIBRE, sans étiquette (cibles = latents de son œil-cible sur le film vraiment vécu) :
  variante A : début = 2 à 5 images AVEC sa main et tous ses sens ; plus tard = UNE image SANS sa main (la vue seulement)
  variante B : début = UNE image SANS sa main + ses sens de cet instant ; plus tard = UNE image SANS sa main
  à remplir   : son bras, son toucher, son ouïe de tout le milieu (jusqu'à l'image montrée) ; gestes du milieu = signal « inconnu » appris.
Une part des tirages reste l'ancienne devinette « imagine la suite avec tes gestes ».
MESURE tous les --every pas (instruments : sondes linéaires latent du bras -> main, latent du toucher -> contact, apprises sur de vrais latents d'autres films) :
  films où l'objet A BOUGÉ entre le début et la fin : le bras rempli passe-t-il par l'objet ? le toucher rempli annonce-t-il le contact au bon moment ?
  films où l'objet N'A PAS bougé : annonce-t-il un contact à tort ?
  python av_trou_sens.py --ckpt .../bebe5loc_0e_70k.pt --out /kaggle/working/trou_sens.pt
SES PROPRES ESSAIS (--soi, 25 déc. 2026, idée user : un bébé passe DE LUI-MÊME du geste grossier au geste fin) : une part des films d'entraînement
vient de LUI. Dans une scène du monde jouable (même physique, 1 objet), un petit jeu libre donne une fin VÉCUE ; on repart du même départ, il
remplit son bras vers cette fin (son imagination du moment, lue par le lecteur de son sens du bras) et exécute, avec un TREMBLEMENT du corps fort au
début puis faible. Le film de CET essai, réussi ou non, rejoint les films d'entraînement (mêmes devinettes, cibles = latents du film vraiment
vécu ; aucune étiquette, aucune imitation, rien n'est trié). La part de ses essais monte (--soi0 -> --soi) pendant que le tremblement descend.
"""
import argparse, copy, math, os, time, multiprocessing as mp
import numpy as np, torch, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, layout, _gather, H, gen_world0 as _gen_world0   # gen_world0 d'av_phase0 : aiguille vers le monde du BRAS si le bébé en vient
from av_world0 import VIEW
from av_resume import ridge
from av_resume_fin import cell_fit
from av_trou_train import wrap
from av_plan0 import Push0, VMAX
from av_phase0 import KEYS


PAS = 1
def gen_world0(n, stage, T, H, **kw):
    """FILMS ESPACÉS (--pas N, 1er janv. 2027) : le MÊME jeu libre, fabriqué sur (T − 1)·N + 1 instants, dont on garde une image sur N (et ses sens à ces instants-là).
    Rien n'est scripté ni trié ; le début et la fin du film sont seulement séparés par N fois plus de gestes. Le geste noté à une image gardée = la somme des N gestes qui y mènent."""
    if PAS == 1: return _gen_world0(n, stage, T, H, **kw)
    Tl = (T - 1) * PAS + 1; w = _gen_world0(n, stage, Tl, H, **kw); out = {}
    for k, x in w.items():
        if isinstance(x, np.ndarray) and x.ndim >= 2 and x.shape[1] == Tl:
            if k == "CMD": c = np.zeros_like(x[:, ::PAS]); c[:, 1:] = x[:, 1:].reshape(len(x), T - 1, PAS, -1).sum(2); out[k] = c
            else: out[k] = np.ascontiguousarray(x[:, ::PAS])
        else: out[k] = x
    return out


def _gen(job):
    seed, wkw, T = job; return to_np([gen_world0(256, "0e", T, H, seed=seed, nohand=True, **wkw)])


def _soi_env(ep, wkw, T):
    """une scène pour SES essais : monde jouable (physique de ses films, 1 objet) ; main près de l'objet (2 scènes sur 3) ou loin (1 sur 3) ;
    T-1 gestes minuscules pour que ses sens aient un passé. Toujours la même scène pour le même numéro (elle est rejouée à l'identique)."""
    env = Push0(ep, damp=wkw.get("damp", 0.0), echo=wkw.get("echo", 0.0), shape_phys=bool(wkw.get("shape_phys", False)), L=3 * T + 2, hd=(0.3, 0.65) if ep % 3 == 0 else None)
    r = np.random.default_rng(40_000 + ep)
    for k in range(T - 1): env.step(np.clip(r.normal(0, 0.03, 2), -VMAX, VMAX), render=k == T - 2)
    return env


def _soi_scene(job):
    """étape 1 (ouvrier) : la scène vue au départ (image SANS sa main + ses sens) et une fin VÉCUE (petit jeu libre de T-1 gestes : la main va vers un
    point tiré près de l'objet, vitesse et durée tirées, parfois s'arrête -> parfois l'objet bouge, parfois non). Le film de ce jeu libre n'est PAS gardé."""
    ep0, n, wkw, T = job; e = T - 1; out = {k: [] for k in KEYS}; PF = []
    for ep in range(ep0, ep0 + n):
        env = _soi_env(ep, wkw, T); b = env.batch(env.t); X = b["X"].numpy().copy(); X[0, 0] = (env.XN[env.t] * 255).round().astype(np.uint8)
        r = np.random.default_rng(60_000 + ep); left = 0
        for _ in range(e):
            if left <= 0: cible = env.P + r.normal(0, 0.12, 2); vit = float(np.exp(r.uniform(np.log(0.008), np.log(0.07)))); left = int(r.integers(2, 9)); arret = r.random() < 0.15
            dd = cible - env.Hp; g = np.zeros(2) if arret else dd / (np.linalg.norm(dd) + 1e-9) * min(vit, float(np.linalg.norm(dd)))
            env.step(np.clip(g + r.normal(0, 0.004, 2), -VMAX, VMAX).astype(np.float32), render=False); left -= 1
        X[0, e] = (env.frame(env.P, env.Hp, ang=env.ang, hand=False) * 255).round().astype(np.uint8); PF.append(env.P.copy()); out["X"].append(X)
        for k in KEYS[1:]: out[k].append(b[k].numpy())
    return {**{k: np.concatenate(x) for k, x in out.items()}, "PF": np.stack(PF)}


def _soi_joue(job):
    """étape 2 (ouvrier) : même scène, il exécute SON bras rempli (geste = point suivant du bras rempli − où il sent sa main) + le tremblement du
    corps (bruit lissé, force tirée par essai entre S/4 et S). -> le film vraiment vécu de cet essai (T images) + relevés (instruments)."""
    ep0, wkw, T, plans, S, PF = job; e = T - 1; out = {k: [] for k in KEYS + ("XNH",)}; rel = []
    for i, ep in enumerate(range(ep0, ep0 + len(plans))):
        env = _soi_env(ep, wkw, T); P0 = env.P.copy(); r = np.random.default_rng(50_000 + ep); sg = S * float(np.exp(r.uniform(np.log(0.25), 0.0))); nz = np.zeros(2)
        for k in range(e):
            nz = 0.7 * nz + 0.714 * r.normal(0, sg, 2); env.step(np.clip(plans[i, k] - env.PROP[env.t, :2] + nz, -VMAX, VMAX).astype(np.float32))
        b = env.batch(T - 1); out["XNH"].append((env.XN[T - 1:2 * T - 1][None] * 255).round().astype(np.uint8))
        for k in KEYS: out[k].append(b[k].numpy())
        rel.append([np.linalg.norm(env.P - P0) * H, np.linalg.norm(P0 - PF[i]) * H, np.linalg.norm(env.P - PF[i]) * H, float((np.abs(env.TOUCH[T:2 * T - 1]).sum(-1) > 0).any())])
    out = {k: np.concatenate(x) for k, x in out.items()}
    for k in ("TOUCH", "PROP", "CMD"): out[k] = out[k].astype(np.float32)
    return out, np.array(rel, np.float32)


def lecteur_nl(X, Y, dev, steps=3000):
    """LECTEUR NON LINÉAIRE (instrument, 31 déc. 2026) : latent du sens du bras -> position de la main. Au bras, la main dépend des angles (et du côté d'où
    vient le bras) de façon courbe : la sonde linéaire lisait la main à 6,35 px, donc le bulletin de la main était illisible. Même usage que ridge."""
    torch.manual_seed(1); mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); ym, ys = Y.mean(0), Y.std(0).clamp_min(1e-6)
    net = torch.nn.Sequential(torch.nn.Linear(X.size(1), 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, Y.size(1))).to(dev)
    Xd, Yd = ((X - mu) / sd).float().to(dev), ((Y - ym) / ys).float().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for _ in range(steps):
            ix = torch.randint(len(Xd), (512,), device=dev); loss = F.smooth_l1_loss(net(Xd[ix]), Yd[ix]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def f(Q):
        with torch.no_grad(): return torch.cat([net(((q - mu) / sd).float().to(dev)).float().cpu() for q in Q.float().cpu().split(8192)]) * ys + ym
    return f


def auc(s, y):
    if y.all() or not y.any(): return float("nan")
    r = s.argsort().argsort() + 1; n1 = int(y.sum()); n0 = len(y) - n1; return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=18000); p.add_argument("--bs", type=int, default=48); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--share", type=float, default=0.8, help="part des tirages « film à trou » (le reste : imagine la suite avec tes gestes)"); p.add_argument("--reuse", type=int, default=2); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--every", type=int, default=2000); p.add_argument("--vary", type=float, default=-1, help="part de gestes PLUS VARIÉS dans les films (segments droits, poussées courtes et fortes) ; -1 = monde du bébé"); p.add_argument("--p_out", type=float, default=-1, help="part des films où la table déborde du champ ; -1 = monde du bébé")
    p.add_argument("--mesure_monde", default="", help="BULLETIN (25 déc.) : ne fait QUE la mesure (aucun entraînement, rien n'est écrit), sur un monde de mesure modifié : « seul » = l'objet bouge tout seul (p_auto 1), « parent » = la main d'un parent le pousse (p_parent 1), « coup » = poussées extérieures (kick 1), « bebe » = le monde de mesure habituel"); p.add_argument("--push", type=float, default=-1, help="part du JEU DE POUSSÉE dans les films d'entraînement (-1 = monde du bébé, 1.0) ; les films de mesure gardent le monde du bébé"); p.add_argument("--pause", type=int, default=-1, help="1 : rallume la « pause pour regarder » après un contact (3 à 6 images sans bouger) dans les films d'entraînement ; -1 = monde du bébé (éteinte)"); p.add_argument("--sched_steps", type=int, default=0, help="longueur de la descente de la vitesse d'apprentissage (0 = --steps) : la fixer permet de rallonger --steps plus tard sans que la vitesse remonte"); p.add_argument("--lr_floor", type=float, default=0.0, help="la vitesse d'apprentissage descend en cosinus jusqu'à cette part de sa valeur (0 = jusqu'à zéro, comme avant) : avec 0.3 un palier en fin de course veut dire quelque chose"); p.add_argument("--resume", type=int, default=0, help="1 : repart de l'état complet <out>_etat.pt s'il existe (imagination, optimiseur, vitesse, tirages, numéro de film) -> pas de sursaut à la reprise"); p.add_argument("--ferme", type=float, default=0.0, help="part des tirages « YEUX FERMÉS » (16 déc., idée user) : il voit le début, puis ne reçoit que son toucher, son bras et son ouïe (avec ses gestes) et doit remplir les CASES des images qu'il n'a pas vues : le passage sens -> image. Jeu libre inchangé, un sens manque un instant."); p.add_argument("--fill_vis", type=int, default=0, help="1 : en film à trou il remplit AUSSI les cases des images du milieu (objet et main), pas seulement ouïe / toucher / bras : le bras rempli et le trajet de l'objet sortent du même remplissage (15 déc.)"); p.add_argument("--repos", type=float, default=0.0, help="part de films de REPOS : sa main ne fait rien de tout le film, une fois sur deux près d'un objet (av_world0 repos)"); p.add_argument("--chain", type=float, default=0.0, help="part de films « jeu enchaîné » : pousse, s'éloigne, revient, repousse le même objet (av_world0 chain)"); p.add_argument("--contour", type=float, default=0.0, help="part de gestes « faire le tour d'un objet puis pousser » dans les films (av_world0 contour)"); p.add_argument("--share_b", type=float, default=0.5, help="part de la variante B parmi les films à trou"); p.add_argument("--calme", type=float, default=0.0, help="part des films à trou SANS contact senti dans le trou (il apprend à ne pas toucher quand rien ne doit bouger)"); p.add_argument("--init", default="", help="reprendre une imagination déjà entraînée"); p.add_argument("--sens_w", type=str, default="0.1,0.5,1", help="poids de l'ouïe, du toucher, du bras dans la devinette (le bras est le sens qui dit où aller)"); p.add_argument("--contact", type=int, default=1, help="1 : la devinette ne se joue que sur des films où il SENT un contact dans le trou (son propre toucher, pas une étiquette)"); p.add_argument("--lots", type=int, default=6); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--deux", type=float, default=0.0, help="DEUX TEMPS ENTRAÎNÉS (25 déc.) : part des tirages où il imagine d'abord ses sens (toucher, bras, ouïe) avec ses gestes, puis remplit les images non vues à partir de ces sens IMAGINÉS (au lieu des vrais, comme « yeux fermés ») ; cible = latents des vraies images ; 0 = éteint")
    p.add_argument("--soi", type=float, default=0.0, help="SES PROPRES ESSAIS : part visée (à la fin) des pas d'entraînement faits sur des films de ses essais ; 0 = éteint (comme avant)"); p.add_argument("--soi0", type=float, default=0.2, help="part de ses essais au tout début"); p.add_argument("--soi_ramp", type=int, default=150000, help="nombre de pas pour passer de --soi0 à --soi et du gros tremblement au petit")
    p.add_argument("--soi_bruit", type=float, default=0.05, help="tremblement du corps au début (par geste, en unités : 0.05 = 1,6 px ; geste maximal 0.1)"); p.add_argument("--soi_bruit1", type=float, default=0.006, help="tremblement à la fin"); p.add_argument("--soi_n", type=int, default=256, help="essais par lot"); p.add_argument("--soi_reuse", type=int, default=2, help="passages sur un lot de ses essais"); p.add_argument("--soi_workers", type=int, default=0, help="ouvriers pour ses essais (0 = un tiers de --workers)")
    p.add_argument("--pas", type=int, default=1, help="FILMS ESPACÉS : une image gardée sur N (même jeu libre ; N fois plus de gestes entre le début et la fin du film)")
    a = p.parse_args(); globals()["PAS"] = a.pas; dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(0); rng = np.random.default_rng(0)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); bras = int(ck["cfg"].get("bras", 0))   # lu AVANT de créer les ouvriers : ils doivent fabriquer le monde du bébé
    if bras:                                                         # 31 déc. 2026 : bébé au BRAS -> films du monde du bras (jeu libre, 4–5 objets), mêmes devinettes ; XNH = l'image SANS son bras ni sa main
        av_phase0.BRAS = True
        if bras == 2: av_phase0.BRAS_KW.update(sens=2, nmain=16)
        assert a.soi <= 0 and not a.mesure_monde and a.contour <= 0 and a.chain <= 0 and a.repos <= 0, "bébé au bras : ses propres essais, mondes de mesure modifiés et films scriptés ne sont pas portés"
    pool = mp.get_context("fork").Pool(a.workers)                 # les ouvriers qui fabriquent les films, créés AVANT de toucher au GPU
    pool2 = mp.get_context("fork").Pool(a.soi_workers or max(2, a.workers // 3)) if a.soi > 0 else None   # ouvriers de SES essais (file à part : pas d'attente derrière les films du babillage)
    cfg, st = ck["cfg"], {k_: (x.to(dev) if torch.is_tensor(x) else x) for k_, x in ck["norm"].items()}; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); baby.eval(); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    for q in list(baby.parameters()) + list(tgt.parameters()): q.requires_grad_(False)
    P_ = cfg["P"]; npf = (H // P_) ** 2; nv = T * npf; v = VIEW["0e"]; md, fr = layout(nv, npf); md, fr = np.asarray(md), np.asarray(fr); N = len(md); allN = torch.arange(N, device=dev)
    VI = [torch.from_numpy(np.where((md == 0) & (fr == t))[0]).to(dev) for t in range(T)]
    wkw = {k_: x for k_, x in cfg.get("wkw", {}).items() if k_ not in ("nohand", "same_col", "circ")}
    if a.vary >= 0: wkw["vary"] = a.vary
    if a.p_out >= 0: wkw["p_out"] = a.p_out
    if a.contour > 0: wkw["contour"] = a.contour
    if a.chain > 0: wkw["chain"] = a.chain
    if a.repos > 0: wkw["repos"] = a.repos
    we = {**wkw, "contour": 0.0, "chain": 0.0, "repos": 0.0, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0, "obj_scale": float(wkw.get("obj_scale", 1.0))}
    if a.mesure_monde: we.update({"seul": {"p_auto": 1.0}, "parent": {"p_parent": 1.0}, "coup": {"kick": 1.0}, "bebe": {}}[a.mesure_monde])
    if a.push >= 0: wkw["push"] = a.push                           # 24 déc. : seulement les films d'entraînement (we, les films de mesure, est déjà fixé)
    if a.pause >= 0: wkw["pause"] = bool(a.pause)
    pred = wrap(baby.pred, d).to(dev).train()
    if a.init: pred.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["pred"]); log(f"reprise de {a.init}")
    opt = torch.optim.AdamW(pred.parameters(), a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200) * (a.lr_floor + (1 - a.lr_floor) * 0.5 * (1 + math.cos(math.pi * min(i, a.sched_steps or a.steps) / (a.sched_steps or a.steps)))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    log(f"paramètres qui apprennent : imagination {sum(q.numel() for q in pred.parameters() if q.requires_grad) / 1e6:.2f} M")
    if a.pas > 1: log(f"FILMS ESPACÉS : une image sur {a.pas} -> {(T - 1) * a.pas} gestes entre la première et la dernière image (même jeu libre, rien de scripté ni de trié ; le milieu reste caché)")
    if bras: log(f"MONDE DU BRAS (--bras {bras}) : films d'entraînement = le jeu libre du bébé (4–5 objets), films de mesure à UN objet ; image de fin SANS son bras ni sa main ; gestes = angles")
    log(f"FILM À TROU REMPLI AVEC SES SENS : œil gelé, imagination copiée, {a.steps} pas, lots de {a.bs}, part « film à trou » {a.share:.0%} (moitié variante A, moitié B), image de fin SANS sa main ; variante B {a.share_b:.0%} ; films sans contact {a.calme:.0%} ; yeux fermés {a.ferme:.0%} ; deux temps entraînés {a.deux:.0%} ; monde {wkw}")

    def toks(bb):                                                    # jetons du film vécu, jetons du même film SANS sa main (vue), gestes
        tok, cmd = to_tok0(bb, st, v, P_, dev); tokn, _ = to_tok0({**bb, "X": bb["XNH"]}, st, v, P_, dev); return tok, tokn, cmd
    def mix(tok, tokn, frames):                                      # ces images-là sont montrées SANS sa main
        t = tok.clone()
        for f_ in frames: t[:, VI[f_]] = tokn[:, VI[f_]]
        return t
    def fill(tok, tokn, cmd, t0, e, nh):                             # -> latents remplis (ouïe, toucher, bras des images t0+1..e), indices des cibles
        B = len(tok); cm = (fr <= t0) | ((md == 0) & (fr == e)); tg = ((md != 0) & (fr > t0) & (fr <= e)) | ((md == 0) & (fr > t0) & (fr < e) if a.fill_vis else False); ti0 = np.where(tg)[0]
        ci = torch.from_numpy(np.where(cm)[0]).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
        with torch.no_grad(), ac(): ctx = baby.context(_gather(mix(tok, tokn, nh), ci), ci)
        c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
        with ac(): pr = pred(ctx, ti, c3, ci)
        return pr, ti, ti0

    # ---- films de MESURE (un objet, jamais vus à l'entraînement) + sondes sur de vrais latents ----
    EV, Xa, Ya, Xt, Yt, Xo, Yo = [], [], [], [], [], [], []; arm = nv + 2 * T + np.arange(T); tch = nv + T + np.arange(T)
    for c0 in range(a.lots):
        w0 = gen_world0(250, "0e", T, H, seed=444_000 + c0, nobj=(1, 1), nohand=True, **we); b = to_torch(to_np([w0])); ct = np.abs(w0["TOUCH"]).sum(-1) > 0
        if c0 >= a.lots // 2: EV.append((b, w0["HAND"] * H, w0["POS"][:, :, 0] * H, ct)); continue
        for i in range(0, 250, 50):
            with torch.no_grad(), ac(): tok, _ = to_tok0({k_: x[i:i + 50] for k_, x in b.items()}, st, v, P_, dev); z = F.layer_norm(tgt(tok, allN.expand(len(tok), -1)).float(), (d,))
            Xa.append(z[:, arm].flatten(0, 1).cpu()); Ya.append(torch.from_numpy((w0["HAND"][i:i + 50] * H).reshape(-1, 2)).float()); Xt.append(z[:, tch].flatten(0, 1).cpu()); Yt.append(torch.from_numpy(ct[i:i + 50].reshape(-1, 1)).float())
            for f_ in (3, 7, 11): Xo.append(z[:, VI[f_]].half().cpu()); Yo.append(torch.from_numpy(w0["POS"][i:i + 50, f_, 0] * H).float())   # vraies cases d'une image -> position de l'objet
    Xa, Ya, Xt, Yt = torch.cat(Xa), torch.cat(Ya), torch.cat(Xt), torch.cat(Yt); cut = len(Xa) * 4 // 5; fh = lecteur_nl(Xa[:cut], Ya[:cut], dev) if bras else ridge(Xa[:cut], Ya[:cut]); ft = ridge(Xt[:cut], Yt[:cut])
    Xo, Yo = torch.cat(Xo), torch.cat(Yo); ko = torch.isfinite(Yo).all(-1); Xo, Yo = Xo[ko], Yo[ko]; cuo = len(Xo) * 4 // 5; fo = cell_fit(Xo[:cuo], Yo[:cuo], d, npf, dev)
    log(f"lecteur d'objet (instrument) sur de vraies cases jamais vues : {float((fo(Xo[cuo:]) - Yo[cuo:]).norm(dim=-1).mean()):.2f} px")
    HD = np.concatenate([x[1] for x in EV]); OB = np.concatenate([x[2] for x in EV]); CT = np.concatenate([x[3] for x in EV]); nrm = lambda q: np.linalg.norm(q, axis=-1)
    log(f"sondes (instruments) sur de vrais latents jamais vus : bras -> main {float((fh(Xa[cut:]) - Ya[cut:]).norm(dim=-1).mean()):.2f} px ; toucher -> contact, accord {auc(ft(Xt[cut:])[:, 0].numpy(), Yt[cut:, 0].numpy() > 0.5):.2f} (1 = parfait) | {time.time() - t_:.0f}s")

    def evalue(it):
        pred.eval(); log(f"\n=== MESURE au pas {it} ({len(HD)} films jamais vus, dernière image montrée SANS sa main) | {time.time() - t_:.0f}s")
        for nm, t0 in (("A début = images 0..3 avec sa main", 3), ("B début = 1 image sans sa main + ses sens", 0)):
            e = T - 1; nh = [e] + ([0] if t0 == 0 else []); pos, tc = [], []
            for b, _, _, _ in EV:
                for i in range(0, 250, 50):
                    with torch.no_grad():
                        tok, tokn, cmd = toks({k_: x[i:i + 50] for k_, x in b.items()}); pr, _, ti0 = fill(tok, tokn, cmd, t0, e, nh); pr = pr.float().cpu(); B = len(pr)
                        ma, mc = torch.from_numpy(md[ti0] == 3), torch.from_numpy(md[ti0] == 2); pos.append(fh(pr[:, ma].flatten(0, 1)).view(B, -1, 2).numpy()); tc.append(ft(pr[:, mc].flatten(0, 1)).view(B, -1).numpy())
            pos, tc = np.concatenate(pos), np.concatenate(tc); g = slice(t0 + 1, T); hd, ob, ct = HD[:, g], OB[:, g], CT[:, g]; h0 = HD[:, t0:t0 + 1]
            dob = nrm(OB[:, T - 1] - OB[:, t0]); app = lambda q: nrm(q - ob).min(1); dp, dt = pos[:, -1] - h0[:, 0], hd[:, -1] - h0[:, 0]
            cos = (dp * dt).sum(-1) / (nrm(dp) * nrm(dt) + 1e-9); log(f"   {nm}")
            for gn, m in (("objet A BOUGÉ (> 2 px)", dob > 2), ("objet N'A PAS bougé (< 0,3 px)", dob < 0.3)):
                if m.sum() < 5: log(f"      {gn} : trop peu de films ({int(m.sum())})"); continue
                log(f"      {gn}, {int(m.sum())} films : erreur sur la main {nrm(pos - hd)[m].mean():.2f} px (recopier {nrm(h0 - hd)[m].mean():.2f}) | plus petite distance main–objet : vraie {app(hd)[m].mean():.1f} px, remplie {app(pos)[m].mean():.1f}, recopier {app(np.repeat(h0, hd.shape[1], 1))[m].mean():.1f}"
                    f" | trajet de la main : direction {np.nanmean(cos[m]):+.2f}, ampleur {nrm(dp)[m].mean() / max(nrm(dt)[m].mean(), 1e-6):.0%}"
                    f" | contact : senti dans {ct[m].any(1).mean():.0%} des films, annoncé dans {(tc[m] > 0.5).any(1).mean():.0%} ; bon moment (accord image par image) {auc(tc[m].ravel(), ct[m].ravel()):.2f}")
        # LE CÔTÉ ET L'IMAGE DE FIN (31 déc. 2026, demande user : juger sur le côté) : films où l'objet a bougé, bras rempli avec la VRAIE image de fin / SANS / celle d'un AUTRE film.
        # côté = au moment où la main remplie est le plus près de l'objet, est-elle à l'opposé du déplacement de l'objet (+1 = pile derrière) ; « de côté » = films où, au début, la main n'était PAS déjà derrière l'objet (le début ne dit pas le côté).
        for nm, t0 in (("A", 3), ("B", 0)):
            e = T - 1; ob = OB[:, t0 + 1:]; hd = HD[:, t0 + 1:]; dv = OB[:, e] - OB[:, t0]; du = dv / (nrm(dv)[:, None] + 1e-9); mv = nrm(dv) > 2; r0 = OB[:, t0] - HD[:, t0]; dc = mv & (((r0 / (nrm(r0)[:, None] + 1e-9)) * du).sum(-1) < 0.5)
            def side(q): k = nrm(q - ob).argmin(1); r_ = np.arange(len(q)); rel = ob[r_, k] - q[r_, k]; return ((rel / (nrm(rel)[:, None] + 1e-9)) * du).sum(-1)
            Q = {}
            for mode, mn in enumerate(("vraie image de fin", "SANS image de fin", "image d'un AUTRE film")):
                pos = []
                for b, _, _, _ in EV:
                    for i in range(0, 250, 50):
                        with torch.no_grad():
                            tok, tokn, cmd = toks({k_: x[i:i + 50] for k_, x in b.items()}); B = len(tok); tm = mix(tok, tokn, [0] if t0 == 0 else [])
                            if mode != 1: tm[:, VI[e]] = (tokn.roll(1, 0) if mode == 2 else tokn)[:, VI[e]]
                            ti0 = np.where((md != 0) & (fr > t0) & (fr <= e))[0]; ci = torch.from_numpy(np.where((fr <= t0) | (((md == 0) & (fr == e)) if mode != 1 else False))[0]).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
                            c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, t0 + 1:, :2] = 0; c3[:, t0 + 1:, 2] = 1
                            with ac(): pr = pred(baby.context(_gather(tm, ci), ci), ti, c3, ci).float().cpu()
                            pos.append(fh(pr[:, torch.from_numpy(md[ti0] == 3)].flatten(0, 1)).view(B, -1, 2).numpy())
                Q[mn] = np.concatenate(pos)
            for gn, m in (("objet bougé", mv), ("objet bougé ET main PAS derrière au début", dc)):
                if m.sum() < 5: log(f"   CÔTÉ {nm}, {gn} : trop peu de films ({int(m.sum())})"); continue
                log(f"   CÔTÉ {nm}, {gn}, {int(m.sum())} films : vrai côté {side(hd)[m].mean():+.2f} | " + " | ".join(f"{mn} : côté {side(q)[m].mean():+.2f}, erreur de côté {np.abs(side(q) - side(hd))[m].mean():.2f}, main {nrm(q - hd)[m].mean():.2f} px" for mn, q in Q.items()))
        with torch.no_grad():                                         # L'OBJET (relevé du 16 déc.) : vrais gestes depuis l'image 3 -> où est l'objet 1, 4, 8 images plus tard ; et, s'il remplit les images, où est-il au milieu du film
            t0 = 3; ti0 = np.where((fr > t0) & (fr <= t0 + 8))[0]; q = {h: [] for h in (0, 1, 4, 8)}; qm = []; e = T - 1; qf, q2 = [], []
            sm = torch.from_numpy(md[ti0] != 0).to(dev); tv0 = np.where((md == 0) & (fr > t0) & (fr <= t0 + 8))[0]; v8 = torch.from_numpy(fr[tv0] == t0 + 8).to(dev)
            for b, _, _, _ in EV:
                for i in range(0, 250, 50):
                    tok, tokn, cmd = toks({k_: x[i:i + 50] for k_, x in b.items()}); B = len(tok); ci = torch.from_numpy(np.where(fr <= t0)[0]).to(dev).expand(B, -1); ti = torch.from_numpy(ti0).to(dev).expand(B, -1)
                    with ac():
                        z = F.layer_norm(tgt(tok, allN.expand(B, -1)).float(), (d,)); c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); ctx = baby.context(_gather(tok, ci), ci); pr = pred(ctx, ti, c3, ci).float()
                        ci2 = torch.cat([ci, ti[:, sm]], 1); tv = torch.from_numpy(tv0).to(dev).expand(B, -1); nci = ci.size(1)
                        qf.append(pred(baby.context(_gather(tok, ci2), ci2), tv, c3, ci2).float()[:, v8].half().cpu())                                  # yeux fermés, VRAIS sens des images 4..11
                        q2.append(pred(torch.cat([ctx[:, :nci], pr[:, sm].to(ctx.dtype), ctx[:, nci:]], 1), tv, c3, ci2).float()[:, v8].half().cpu())   # deux temps : ses sens IMAGINÉS mis à la place des vrais
                    q[0].append(z[:, VI[t0]].half().cpu())
                    for h in (1, 4, 8): q[h].append(pr[:, torch.from_numpy((md[ti0] == 0) & (fr[ti0] == t0 + h)).to(dev)].half().cpu())
                    if a.fill_vis: pf, _, tj = fill(tok, tokn, cmd, 0, e, [e, 0]); qm.append(pf.float()[:, torch.from_numpy((md[tj] == 0) & (fr[tj] == 7)).to(dev)].half().cpu())
            p0 = fo(torch.cat(q[0])).numpy(); out = []
            for h in (1, 4, 8):
                ph = fo(torch.cat(q[h])).numpy(); dr = OB[:, t0 + h] - OB[:, t0]; di = ph - p0; big = 1.0 if h == 1 else 4.0; m = np.isfinite(dr).all(-1) & (nrm(dr) > big); s0 = np.isfinite(dr).all(-1) & (nrm(dr) < 0.3)
                out.append(f"{h} image{'s' if h > 1 else ''} plus tard, poussé de plus de {big:g} px ({int(m.sum())} films, réel {nrm(dr)[m].mean() if m.any() else float('nan'):.1f} px) : part du vrai déplacement {float((di[m] * dr[m]).sum() / max((dr[m] ** 2).sum(), 1e-6)):+.0%}, direction {float(np.mean((di[m] * dr[m]).sum(-1) / (nrm(di[m]) * nrm(dr[m]) + 1e-9))) if m.any() else float('nan'):+.2f} ; pas bougé : lu déplacé de {nrm(di)[s0].mean() if s0.any() else float('nan'):.1f} px")
            log("   OBJET avec les VRAIS gestes (lu dans les cases imaginées) | " + " | ".join(out))
            dr = OB[:, t0 + 8] - OB[:, t0]; m = np.isfinite(dr).all(-1) & (nrm(dr) > 4); s0 = np.isfinite(dr).all(-1) & (nrm(dr) < 0.3); o2 = []
            for nm, Q in (("YEUX FERMÉS avec ses VRAIS sens (toucher, bras, ouïe des images 4..11)", qf), ("DEUX TEMPS : il imagine ses sens, puis yeux fermés avec ces sens imaginés", q2)):
                di = fo(torch.cat(Q)).numpy() - p0; o2.append(f"{nm} : part du vrai déplacement {float((di[m] * dr[m]).sum() / max((dr[m] ** 2).sum(), 1e-6)):+.0%}, direction {float(np.mean((di[m] * dr[m]).sum(-1) / (nrm(di[m]) * nrm(dr[m]) + 1e-9))):+.2f}, erreur {nrm(di - dr)[m].mean():.1f} px ; pas bougé : lu déplacé de {nrm(di)[s0].mean():.1f} px")
            log(f"   OBJET 8 images plus tard, poussé de plus de 4 px ({int(m.sum())} films) | " + " | ".join(o2))
            if a.fill_vis:
                pm = fo(torch.cat(qm)).numpy(); dr = OB[:, e] - OB[:, 0]; m = np.isfinite(dr).all(-1) & (nrm(dr) > 4); sh = lambda P: float(((P[m] - OB[m, 0]) * dr[m]).sum() / max((dr[m] ** 2).sum(), 1e-6))
                log(f"   OBJET dans le FILM REMPLI (variante B, image 7 sur {e}, poussé de plus de 4 px, {int(m.sum())} films) : part du chemin départ -> but {sh(pm):+.0%} (vrai objet {sh(OB[:, 7]):+.0%}) | erreur de position {nrm(pm - OB[:, 7])[m].mean():.1f} px")
        pred.train()

    p_soi = lambda i: a.soi0 + (a.soi - a.soi0) * min(1.0, i / max(1, a.soi_ramp)); bruit = lambda i: a.soi_bruit1 + (a.soi_bruit - a.soi_bruit1) * max(0.0, 1 - i / max(1, a.soi_ramp))
    def soi_plan(sc):                                                # SES essais : il remplit son bras (variante B : 1 image sans sa main + ses sens, la fin vécue sans main) -> points du bras, en unités
        e = T - 1; cm = (fr <= 0) | ((md == 0) & (fr == e)); out = []; pred.eval()
        with torch.no_grad():
            for i in range(0, len(sc["X"]), 64):
                tok, cmd = to_tok0({k_: torch.from_numpy(sc[k_][i:i + 64]) for k_ in KEYS}, st, v, P_, dev); B = len(tok)
                ci = torch.from_numpy(np.where(cm)[0]).to(dev).expand(B, -1); ti = torch.from_numpy(arm[1:e + 1]).to(dev).expand(B, -1)
                c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); c3[:, 1:, :2] = 0; c3[:, 1:, 2] = 1
                with ac(): pr = pred(baby.context(_gather(tok, ci), ci), ti, c3, ci)
                out.append(fh(pr.float().flatten(0, 1).cpu()).view(B, e, 2).numpy() / H)
        pred.train(); return np.concatenate(out)
    s1, s2, sseed, st_soi, st_tot, SS, CH = [], [], 1_000_000, 0, 0, [], 16   # scènes en préparation, essais en cours, n° de la prochaine scène (les tests jouent sur des n° < 1 000 000), pas faits sur ses films / en tout, relevés
    if a.soi > 0: log(f"SES PROPRES ESSAIS : part des pas {a.soi0:.0%} -> {a.soi:.0%} et tremblement {a.soi_bruit * H:.1f} -> {a.soi_bruit1 * H:.2f} px par geste en {a.soi_ramp} pas ; lots de {a.soi_n} essais, {a.soi_reuse} passages ; rien n'est trié, aucun essai n'est jeté")
    jobs = []; seed = 70_000_000; it = 0; R = {}; etat = a.out.replace(".pt", "_etat.pt")
    if a.resume and os.path.exists(etat):
        ck = torch.load(etat, map_location=dev, weights_only=False); pred.load_state_dict(ck["pred"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"]); scaler.load_state_dict(ck["scaler"]); it = ck["it"]; seed = ck["seed"]; sseed = ck.get("sseed", sseed); rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["trng"].cpu())
        log(f"REPRISE de l'état complet au pas {it} (film n° {seed}, vitesse {sch.get_last_lr()[0]:.2e})")
    else: evalue(0)
    if a.mesure_monde: log(f"MESURE SEULE (monde « {a.mesure_monde} ») : terminé"); pool.terminate(); pool2 and pool2.terminate(); return
    def sauve(): torch.save({"pred": pred.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "scaler": scaler.state_dict(), "it": it, "seed": seed, "rng": rng.bit_generator.state, "trng": torch.get_rng_state(), "share": a.share, "sseed": sseed}, etat + ".tmp"); os.replace(etat + ".tmp", etat)
    def draw():
        if a.deux > 0 and rng.random() < a.deux: t0 = int(rng.integers(1, 5)); return "deux temps", t0, int(rng.integers(t0 + 4, T)), None
        if rng.random() < a.ferme: t0 = int(rng.integers(1, 5)); return "yeux fermés", t0, int(rng.integers(t0 + 4, T)), None
        if rng.random() < a.share:
            if rng.random() >= a.share_b: t0 = int(rng.integers(1, 5)); e = int(rng.integers(t0 + 4, T)); return "trou A", t0, e, [e]
            e = int(rng.integers(4, T)); return "trou B", 0, e, [e, 0]
        return "suite", int(rng.integers(3, T - 2)), None, None
    while it < a.steps:
        while len(jobs) < max(6, 2 * a.workers): jobs.append(pool.apply_async(_gen, ((seed, wkw, T),))); seed += 1
        mine = None
        if a.soi > 0:                                                # SES essais : scènes (ouvriers) -> il remplit son bras (ici) -> il joue (ouvriers) -> le film rejoint l'entraînement
            while len(s1) < 2: s1.append((sseed, [pool2.apply_async(_soi_scene, ((sseed + c, min(CH, a.soi_n - c), wkw, T),)) for c in range(0, a.soi_n, CH)])); sseed += a.soi_n
            if len(s2) < 2 and all(r_.ready() for r_ in s1[0][1]):
                eb, rs = s1.pop(0); sc = [r_.get() for r_ in rs]; sc = {k_: np.concatenate([x[k_] for x in sc]) for k_ in sc[0]}; pl = soi_plan(sc); S_ = bruit(it)
                s2.append([pool2.apply_async(_soi_joue, ((eb + c, wkw, T, pl[c:c + CH], S_, sc["PF"][c:c + CH]),)) for c in range(0, a.soi_n, CH)])
            if s2 and st_soi < p_soi(it) * (st_tot + 1) and all(r_.ready() for r_ in s2[0]):
                rs = [r_.get() for r_ in s2.pop(0)]; mine = {k_: np.concatenate([x[0][k_] for x in rs]) for k_ in rs[0][0]}; SS.append(np.concatenate([x[1] for x in rs]))
        w = mine if mine is not None else jobs.pop(0).get(); b = {k_: torch.from_numpy(x) for k_, x in w.items()}; n_ = len(b["X"]); senti = b["TOUCH"].abs().sum(-1) > 0
        for _ in range(a.soi_reuse if mine is not None else a.reuse):
            perm = torch.randperm(n_)
            for i in range(0, n_ - a.bs + 1, a.bs):
                ix = perm[i:i + a.bs]; kind, t0, e, nh = draw()
                if a.contact and kind != "suite":                    # seulement des films où il a senti un contact entre le début et l'image montrée
                    ct_ = senti[:, t0 + 1:e + 1].any(1); el = torch.nonzero(~ct_ if rng.random() < a.calme else ct_)[:, 0]
                    if len(el) < 8: kind, t0, e, nh = "suite", int(rng.integers(3, T - 2)), None, None
                    else: ix = el[torch.randint(len(el), (a.bs,))]
                bb = {k_: x[ix] for k_, x in b.items()}
                with torch.no_grad(), ac(): tok, tokn, cmd = toks(bb); z = F.layer_norm(tgt(tok, allN.expand(a.bs, -1)).float(), (d,))
                if kind == "suite":                                  # ancienne devinette : imagine la suite (tous les sens) avec tes gestes
                    ti0 = np.where((fr > t0) & (fr <= t0 + 8))[0]; ci = torch.from_numpy(np.where(fr <= t0)[0]).to(dev).expand(a.bs, -1); ti = torch.from_numpy(ti0).to(dev).expand(a.bs, -1)
                    with torch.no_grad(), ac(): ctx = baby.context(_gather(tok, ci), ci)
                    with ac(): pr = pred(ctx, ti, torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1), ci)
                elif kind == "yeux fermés":                          # début vu ; ensuite seulement ses sens (et ses gestes) -> les cases des images non vues
                    ti0 = np.where((md == 0) & (fr > t0) & (fr <= e))[0]; ci = torch.from_numpy(np.where((fr <= t0) | ((md != 0) & (fr <= e)))[0]).to(dev).expand(a.bs, -1); ti = torch.from_numpy(ti0).to(dev).expand(a.bs, -1)
                    with torch.no_grad(), ac(): ctx = baby.context(_gather(tok, ci), ci)
                    with ac(): pr = pred(ctx, ti, torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1), ci)
                elif kind == "deux temps":                           # temps 1 (sans apprendre) : ses sens imaginés avec ses gestes ; temps 2 (appris) : les images non vues à partir de ces sens imaginés
                    si0 = np.where((md != 0) & (fr > t0) & (fr <= e))[0]; ti0 = np.where((md == 0) & (fr > t0) & (fr <= e))[0]; ci = torch.from_numpy(np.where(fr <= t0)[0]).to(dev).expand(a.bs, -1); si = torch.from_numpy(si0).to(dev).expand(a.bs, -1); ti = torch.from_numpy(ti0).to(dev).expand(a.bs, -1)
                    c3 = torch.cat([cmd, torch.zeros_like(cmd[..., :1])], -1); nci = ci.size(1); ci2 = torch.cat([ci, si], 1)
                    with torch.no_grad(), ac(): ctx = baby.context(_gather(tok, ci), ci); sim = pred(ctx, si, c3, ci)
                    with ac(): pr = pred(torch.cat([ctx[:, :nci], sim.to(ctx.dtype), ctx[:, nci:]], 1), ti, c3, ci2)
                else: pr, ti, ti0 = fill(tok, tokn, cmd, t0, e, nh)
                er = (pr.float() - _gather(z, ti)).abs().mean(-1); mt = torch.from_numpy(md[ti0]).to(dev); per = {k_: er[:, mt == k_].mean() for k_ in range(4) if bool((mt == k_).any())}; SW = [1.0] + [float(x) for x in a.sens_w.split(",")]; loss = sum(per.values()) / len(per) if kind == "suite" else sum(SW[k_] * x for k_, x in per.items()) / sum(SW[k_] for k_ in per)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(pred.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); it += 1; st_tot += 1; st_soi += mine is not None
                if a.soi > 0 and it % 2000 == 0:                     # relevé de SES essais (instruments ; le tremblement est compris dans ses gestes)
                    if SS:
                        q = np.concatenate(SS); SS = []; mb, m0 = q[:, 1] > 1, q[:, 1] < 0.5
                        log(f"   SES ESSAIS au pas {it} : part des pas depuis le début {st_soi / max(st_tot, 1):.0%} (visée {p_soi(it):.0%}) | tremblement {bruit(it) * H:.2f} px par geste | {len(q)} essais : touche l'objet {q[:, 3].mean():.0%}, le déplace de plus de 1 px {np.mean(q[:, 0] > 1):.0%}"
                            + (f" | fin vécue à plus de 1 px ({int(mb.sum())} essais, à {q[mb, 1].mean():.1f} px) : objet rapproché de {(q[mb, 1] - q[mb, 2]).mean():+.1f} px, finit à moins de 2 px {np.mean(q[mb, 2] < 2):.0%}" if mb.sum() >= 5 else "")
                            + (f" | rien à faire ({int(m0.sum())} essais) : déplacé à tort de plus de 1 px {np.mean(q[m0, 0] > 1):.0%}" if m0.sum() >= 5 else ""))
                    else: log(f"   SES ESSAIS au pas {it} : aucun lot à lui depuis le dernier relevé (part des pas depuis le début {st_soi / max(st_tot, 1):.0%}, visée {p_soi(it):.0%}) -> ouvriers trop lents, augmenter --soi_workers")
                R.setdefault(kind, []).append([float(per[k_].detach()) if k_ in per else float("nan") for k_ in range(4)])
                if it % 500 == 0:
                    log(f"   pas {it}/{a.steps} | " + " | ".join(f"{k_} : images {np.nanmean(np.array(x)[:, 0]) if np.isfinite(np.array(x)[:, 0]).any() else float('nan'):.3f} ouïe {np.nanmean(np.array(x)[:, 1]):.3f} toucher {np.nanmean(np.array(x)[:, 2]):.3f} bras {np.nanmean(np.array(x)[:, 3]):.3f}" for k_, x in sorted(R.items())) + f" | {time.time() - t_:.0f}s"); R = {}
                if it % 1000 == 0 or it == a.steps: torch.save({"pred": pred.state_dict(), "it": it, "share": a.share}, a.out); sauve()
                if it % a.every == 0 or it == a.steps: evalue(it); torch.save({"pred": pred.state_dict(), "it": it, "share": a.share}, a.out.replace(".pt", f"_{it}.pt"))   # une copie par relevé (avant : une seule, écrasée)
                if it >= a.steps: break
            if it >= a.steps: break
    pool.terminate(); pool2 and pool2.terminate(); log(f"fini : {a.out} | total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
