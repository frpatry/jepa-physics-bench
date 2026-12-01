"""
L'IMAGINATION TIENT-ELLE AVEC DES GESTES QU'IL N'A PAS PRATIQUÉS ? (28 nov. 2026 ; bébé GELÉ, aucun entraînement — instruments de mesure seulement)
Question : y a-t-il un décalage entre les gestes de SON JEU (ceux de l'entraînement) et les gestes que le planificateur essaie (2 segments constants sur 8 pas) ?
Protocole :
  a) scènes de SON monde (réglages lus dans la sauvegarde = run_bebe4.sh ; un objet, table dans le champ, pas de parent) tirées une à une avec gen_world0 ; on garde
     celles où, à l'image t (défaut 7), sa main est PRÈS de l'objet (centre à centre < --near px), l'objet est AU REPOS et rien n'est touché à t−1 et t.
     (au repos : seule façon de connaître l'état complet à t — vitesse et rotation nulles — car gen_world0 ne rend ni les vitesses ni la masse.)
  b) l'état à t est GREFFÉ dans Push0 (av_plan0 : la copie pas à pas de la physique, celle de --real_wm) ; les constantes cachées (taille, masse, couleur,
     frottement, longueur du bras) sont retrouvées en refaisant les MÊMES tirages que gen_world0 (vérifié à chaque scène sur forme, position et angle de départ).
     Depuis ce même état, 4 familles de gestes sont jouées k = 8 pas dans le VRAI simulateur :
       jeu     : la suite que le générateur a faite (ses commandes t+1..t+8 rejouées ; l'écart au futur du générateur est imprimé = contrôle de la greffe)
       init    : planificateur, 1er tirage du CEM : 2 segments constants, randn × 0.06 bornés à VMAX
       large   : 2 segments constants uniformes dans [−VMAX, VMAX]
       hasard  : un geste indépendant par pas, uniforme dans [−VMAX, VMAX]
  c) pour chaque famille : même passé réel + ces gestes -> SON imagination par objet enchaînée (ObjImag.roll, comme l'examen « étape 5 » et av_plan0 --objimag self),
     comparée au vrai futur à chaque pas 1..8 : déplacement de la MAIN et de l'OBJET (vrai, imaginé = déplacement des grains moyenné sur les cases de la chose,
     comme l'examen), cos de direction, objet poussé (vrai > 0.5 px) / jamais touché (vrai < 0.3 px : dérive), erreur latente (recopier | recopier + horloge | module).
  Deux façons de lui donner le présent (--vue) : « passe » = comme le PLANIFICATEUR (son œil ne voit que les images ≤ t ; sens du présent lus avec le futur vide) ;
  « tout » = comme l'EXAMEN et l'entraînement (son œil-cible a vu toute la séquence, futur compris, et on prend ses cases de l'image t).
  python av_gest_diag.py --ckpt "/kaggle/input/**/bebe4.pt"
"""
import argparse, copy, glob, math, time
import numpy as np, torch, torch.nn.functional as F
import av_plan0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, H
from av_plan0 import Push0, VMAX
from av_world0 import gen_world0, VIEW, STAGES
from av_world5 import shape_alpha
from av_jepa import PAL
from av_objpos_diag import PUSH_WKW, FORMES

FAMS = (("jeu", "SON JEU (suite du générateur, rejouée)"), ("init", "PLANIFICATEUR INIT (2 segments constants, randn × 0.06)"),
        ("large", "PLANIFICATEUR LARGE (2 segments constants, uniforme ± VMAX)"), ("hasard", "AU HASARD À CHAQUE PAS (uniforme ± VMAX)"))
BINS = ((0.5, 2), (2, 4), (4, 8), (8, 1e9))


def caches(seed, wk):
    """constantes CACHÉES de la scène gen_world0(1, "0e", seed, nobj=(1, 1), **wk) : les mêmes appels au tirage, dans le même ordre, que le début de gen_world0
    (valable seulement pour : un objet, étape 0e, pas de parent, touch = 0, blocks = 0). L'appelant VÉRIFIE forme, position et angle de départ."""
    cf = STAGES["0e"]; rng = np.random.default_rng(seed); N = 1
    rng.uniform(*cf["hand"]); Lr = rng.uniform(*cf["reach"]); rng.integers(1, 2); kind = rng.integers(0, 4, N)
    s = wk.get("obj_scale", 1.0) * np.where(kind == 3, rng.uniform(0.12, 0.16, N), rng.uniform(0.08, 0.14, N)); rc = np.where(kind == 3, 0.95, 0.9) * s
    col = np.clip(PAL[rng.choice(len(PAL), N, replace=False)] * rng.uniform(0.7, 1.0, (N, 1)) + rng.normal(0, 0.08, (N, 3)), 0.1, 0.95).astype(np.float32)
    m = np.exp(rng.uniform(np.log(1 / 3), np.log(3), N)); mat = rng.integers(0, 3, N)
    P0 = rng.uniform(rc[0], 1 - rc[0], 2)
    rng.random(N); rng.uniform(0, 2 * math.pi, N); rng.uniform(0.02, 0.08, N); ang0 = rng.uniform(0, 2 * math.pi, N); rng.normal(0, 0.15, N)
    calm = wk.get("calm", 0.0); fric = 0.008 if calm > 0 and rng.random() < calm else rng.choice([0.0015, 0.004])
    return dict(Lr=float(Lr), kind=int(kind[0]), s=float(s[0]), rc=float(rc[0]), col=col[0], m=float(m[0]), mat=int(mat[0]), fric=float(fric), P0=P0.astype(np.float32), ang0=float(ang0[0]))


def greffe(w, hid, t, wk, T):
    """l'état de la scène w (gen_world0, un objet AU REPOS à l'image t) dans un Push0 prêt à être joué pas à pas depuis t (passé = celui du générateur)."""
    env = Push0(0, task="objet", damp=wk.get("damp", 0.0), echo=wk.get("echo", 0.0), shape_phys=bool(wk.get("shape_phys", False)), L=T)
    env.Rh, env.Lr, env.kind, env.sz, env.rc, env.col, env.m, env.mat, env.fric = float(w["RH"][0]), hid["Lr"], hid["kind"], hid["s"], hid["rc"], hid["col"], hid["m"], hid["mat"], hid["fric"]
    env.P = w["POS"][0, t, 0].astype(np.float32).copy(); env.V = np.zeros(2, np.float32); env.ang = float(w["ANG"][0, t, 0]); env.om = 0.0
    env.Hp = w["HAND"][0, t].astype(np.float32).copy(); env.vib = np.zeros(2, np.float32); env.t = t; env.ev = []; env.touched = False; env.P0 = env.P.copy()
    n = t + 1; env.X[:] = 0; env.XN[:] = 0; env.X[:n] = w["X"][0, :n]; env.POS[:n] = w["POS"][0, :n, 0]; env.HAND[:n] = w["HAND"][0, :n]; env.ANG[:n] = w["ANG"][0, :n, 0]
    env.CMD[:n] = w["CMD"][0, :n]; env.TOUCH[:n] = w["TOUCH"][0, :n]; env.PROP[:n] = w["PROP"][0, :n]; env.vact[:] = 0; env.vact[1:n] = w["HAND"][0, 1:n] - w["HAND"][0, :n - 1]
    return env


def cases(env, P, ang, Hp, nP, P_):
    """instrument : part de chaque case couverte par l'objet (visible, hors main) et par sa main — même dessin que gen_world0 (masks=True)."""
    al = shape_alpha(env.kind, env.sz, ang, P[0], P[1], env.xx, env.yy, H)
    hx = np.clip((env.Rh * 0.85 - np.maximum(abs(env.xx - Hp[0]), abs(env.yy - Hp[1]))) * H + 0.5, 0, 1)
    c = lambda M: M.reshape(nP, P_, nP, P_).mean((1, 3)).reshape(-1).astype(np.float32)
    return c(al * (1 - hx)), c(hx)


def gestes(fam, rng, K, jeu, seg):
    rep = -(-K // seg)
    if fam == "jeu": return np.asarray(jeu, np.float32)
    if fam == "init": return np.repeat(np.clip(rng.normal(0, 0.06, (seg, 2)), -VMAX, VMAX), rep, 0)[:K].astype(np.float32)
    if fam == "large": return np.repeat(rng.uniform(-VMAX, VMAX, (seg, 2)), rep, 0)[:K].astype(np.float32)
    return rng.uniform(-VMAX, VMAX, (K, 2)).astype(np.float32)


def scenes(a, wk, T, t, K, nP, P_, log, t0):
    """-> S (présent commun : lot « futur vide » du planificateur, cases objet / main à t, forme) et, par famille, le vrai futur (lot complet, positions, cases, contacts, gestes)."""
    S = dict(bP=[], FO0=[], FH0=[], kind=[], d0=[]); D = {f: dict(b=[], POS=[], HND=[], FO=[], FH=[], C=[], G=[]) for f, _ in FAMS}
    rng = np.random.default_rng(a.seed); ecart = []; rej = dict(loin=0, contact=0, hors=0); tries = 0
    while len(S["kind"]) < a.n and tries < a.max_tries * a.n:
        sd = a.seed + tries; tries += 1
        w = gen_world0(1, "0e", T, H, seed=sd, nobj=(1, 1), **wk); pos, ang, hnd = w["POS"][0, :, 0], w["ANG"][0, :, 0], w["HAND"][0]
        if not np.isfinite(pos).all() or not ((pos[t] > 0.02) & (pos[t] < 0.98)).all(): rej["hors"] += 1; continue
        d0 = float(np.linalg.norm(hnd[t] - pos[t])) * H
        if d0 >= a.near: rej["loin"] += 1; continue
        repos = max(float(np.abs(pos[t] - pos[t - 1]).max()), float(np.abs(pos[t - 1] - pos[t - 2]).max()), abs(float(ang[t] - ang[t - 1])), abs(float(ang[t - 1] - ang[t - 2]))) < 1e-5
        if not repos or w["TSRC"][0, t - 1:t + 1].any(): rej["contact"] += 1; continue
        hid = caches(sd, wk)
        if hid["kind"] != int(w["SHAPE"][0, 0]) or not np.allclose(hid["P0"], pos[0], atol=1e-5) or abs(hid["ang0"] - float(ang[0])) > 1e-4:
            raise SystemExit(f"ARRÊT : les tirages refaits (caches) ne retrouvent pas la scène de gen_world0 (graine {sd}) : forme {hid['kind']} / {int(w['SHAPE'][0, 0])}, position {hid['P0']} / {pos[0]}, "
                             f"angle {hid['ang0']:.4f} / {float(ang[0]):.4f} — gen_world0 a changé d'ordre de tirage : revoir caches() dans av_gest_diag.py")
        env = greffe(w, hid, t, wk, T); bG = to_torch(to_np([w])); bP = env.batch(); bP["A"][:, :t + 1] = bG["A"][:, :t + 1]   # le passé ENTENDU = celui du générateur
        fo0, fh0 = cases(env, env.P, env.ang, env.Hp, nP, P_); S["bP"].append(bP); S["FO0"].append(fo0); S["FH0"].append(fh0); S["kind"].append(hid["kind"]); S["d0"].append(d0)
        for f, _ in FAMS:
            g = gestes(f, rng, K, w["CMD"][0, t + 1:t + 1 + K], a.plan_seg); e2 = copy.deepcopy(env); c, fo, fh = [], [], []
            for ac in g:
                e2.touched = False; e2.step(ac); c.append(e2.touched); x, y = cases(e2, e2.P, e2.ang, e2.Hp, nP, P_); fo.append(x); fh.append(y)
            b = e2.batch(); b["A"][:, :t + 1] = bG["A"][:, :t + 1]; d = D[f]
            d["b"].append(b); d["POS"].append(e2.POS[t:t + K + 1] * H); d["HND"].append(e2.HAND[t:t + K + 1] * H); d["FO"].append(np.stack(fo)); d["FH"].append(np.stack(fh)); d["C"].append(c); d["G"].append(e2.CMD[t + 1:t + 1 + K].copy())
            if f == "jeu": ecart.append((float(np.linalg.norm(e2.POS[t + K] - pos[t + K])) * H, float(np.linalg.norm(e2.HAND[t + K] - hnd[t + K])) * H))
        if len(S["kind"]) % 100 == 0: log(f"   {len(S['kind'])} scènes gardées sur {tries} tirées | {time.time() - t0:.0f}s")
    n = len(S["kind"]); assert n > 0, "aucune scène gardée : élargir --near ou --max_tries"
    cat = lambda L: {k: torch.cat([b[k] for b in L]) for k in L[0]}
    S = dict(bP=cat(S["bP"]), FO0=torch.from_numpy(np.stack(S["FO0"])), FH0=torch.from_numpy(np.stack(S["FH0"])), kind=np.array(S["kind"]), d0=np.array(S["d0"]))
    for f, _ in FAMS:
        d = D[f]; D[f] = dict(b=cat(d["b"]), POS=torch.from_numpy(np.stack(d["POS"])).float(), HND=torch.from_numpy(np.stack(d["HND"])).float(), FO=torch.from_numpy(np.stack(d["FO"])), FH=torch.from_numpy(np.stack(d["FH"])),
                              C=np.array(d["C"], bool), G=np.stack(d["G"]))
    ec = np.array(ecart)
    log(f"   {n} scènes gardées sur {tries} tirées (écartées : main à ≥ {a.near:.0f} px {rej['loin']}, objet en mouvement ou touché à t−1 / t {rej['contact']}, objet au bord {rej['hors']}) | "
        f"formes : " + ", ".join(f"{FORMES[k]} {np.mean(S['kind'] == k):.0%}" for k in range(4)) + f" | main–objet à t : {S['d0'].mean():.1f} px (centre à centre)")
    log(f"   CONTRÔLE DE LA GREFFE (ses gestes rejoués dans Push0 contre le futur du générateur, à t+{K}) : objet {ec[:, 0].mean():.3f} px en moyenne (95 % des scènes < {np.percentile(ec[:, 0], 95):.3f}, "
        f"> 0.5 px dans {np.mean(ec[:, 0] > 0.5):.1%}) | main {ec[:, 1].mean():.3f} px (> 0.5 px dans {np.mean(ec[:, 1] > 0.5):.1%})   [≈ 0 attendu : sinon « jeu » n'est plus exactement sa suite]")
    return S, D


def tableau(R, K, log):
    """un tableau (une ligne par pas) -> les mesures du dernier pas pour la synthèse."""
    ok5 = lambda q: int(q.sum()) >= 5; mn = lambda x, q: float(x[q].mean()) if ok5(q) else float("nan")
    cs = lambda x, y, q: float(F.cosine_similarity(x[q], y[q], dim=-1).mean()) if ok5(q) else float("nan")
    log(f"   {'pas':>3s} | MAIN  vrai  imag.   cos | OBJET POUSSÉ (> 0.5 px)   n  vrai  imag.  ampl.   cos | JAMAIS TOUCHÉ (< 0.3 px)   n  dérive | erreur latente sur l'objet poussé : recopier  + horloge   MODULE | "
        f"image entière : recopier  + horloge   MODULE")
    for j in range(1, K + 1):
        dt, di, ht, hi, ok, okh = (R[(x, j)] for x in ("dt", "di", "ht", "hi", "ok", "okh")); dn, hn = dt.norm(dim=-1), ht.norm(dim=-1); din, hin = di.norm(dim=-1), hi.norm(dim=-1)
        pu, im, hm = (dn > 0.5) & ok, (dn < 0.3) & ok, (hn > 0.5) & okh; al = torch.ones_like(ok)
        r = dict(part=float((dn > 0.5).float().mean()), h_v=mn(hn, hm), h_i=mn(hin, hm), h_c=cs(hi, ht, hm), n_p=int(pu.sum()), o_v=mn(dn, pu), o_i=mn(din, pu), o_c=cs(di, dt, pu), n_i=int(im.sum()), der=mn(din, im),
                 ec=mn(R[("ec", j)], pu), es=mn(R[("es", j)], pu), em=mn(R[("em", j)], pu), gc=mn(R[("gc", j)], al), gs=mn(R[("gs", j)], al), gm=mn(R[("gm", j)], al))
        r["h_a"] = r["h_i"] / r["h_v"] if r["h_v"] == r["h_v"] and r["h_v"] > 0 else float("nan"); r["o_a"] = r["o_i"] / r["o_v"] if r["o_v"] == r["o_v"] and r["o_v"] > 0 else float("nan")
        log(f"   {j:>3d} |      {r['h_v']:5.2f}  {r['h_i']:5.2f} {r['h_c']:+5.2f} | {'':>21s} {r['n_p']:4d} {r['o_v']:5.2f}  {r['o_i']:5.2f}  {r['o_a']:5.0%} {r['o_c']:+5.2f} | {'':>22s} {r['n_i']:4d}  {r['der']:6.2f} | "
            f"{'':>35s} {r['ec']:8.3f} {r['es']:9.3f} {r['em']:8.3f} | {'':>15s} {r['gc']:8.3f} {r['gs']:9.3f} {r['gm']:8.3f}")
    r["bins"] = [(int(q.sum()), mn(din, q) / mn(dn, q) if ok5(q) else float("nan"), cs(di, dt, q)) for q in (ok & (dn >= lo) & (dn < hi) for lo, hi in BINS)]
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="sauvegarde du bébé (chemin ou motif, ** permis : la plus avancée) — bébé v2+ (imagination par objet dans le bébé)")
    p.add_argument("--n", type=int, default=600, help="scènes gardées"); p.add_argument("--k", type=int, default=8, help="pas imaginés"); p.add_argument("--t", type=int, default=-1, help="dernière image vue (défaut T/2 − 1 = 7, comme l'examen)")
    p.add_argument("--near", type=float, default=12.0, help="main PRÈS de l'objet à t : centre à centre < near px (contact vers 5–7 px)")
    p.add_argument("--calm", type=float, default=0.3, help="« calme » du monde (fin de l'étape 0e de run_bebe4.sh : 0.3)"); p.add_argument("--plan_seg", type=int, default=2)
    p.add_argument("--vue", type=str, default="les2", choices=["passe", "tout", "les2"], help="passe = présent donné comme au planificateur (images ≤ t) ; tout = comme l'examen (œil-cible sur toute la séquence)")
    p.add_argument("--max_tries", type=int, default=60, help="scènes tirées au plus = max_tries × n"); p.add_argument("--bs", type=int, default=100); p.add_argument("--seed", type=int, default=910_000)
    p.add_argument("--sens", type=str, default="futur_vide", choices=["futur_vide", "passe"], help="vue « passe » : sens du présent lus sur le lot au futur vide (planificateur actuel) ou sur les jetons ≤ t seulement (entraînement --oi_past 1)")
    p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t0 = time.time(); log = lambda s_: print(s_, flush=True)
    fs = sorted(glob.glob(a.ckpt, recursive=True)) or [a.ckpt]; CK = {f: torch.load(f, map_location="cpu", weights_only=False) for f in fs}; fck = max(CK, key=lambda f_: int(CK[f_]["state"]["it"])); ck = CK[fck]; del CK
    cfg = ck["cfg"]; st = {k: (x.to(dev) if torch.is_tensor(x) else x) for k, x in ck["norm"].items()}; d = cfg["d"]
    m = baby_from_cfg(cfg, dev); m.load_state_dict(ck["m"]); m.eval(); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval()   # (baby_from_cfg fixe av_phase0.T)
    assert hasattr(m, "oi"), "ce bébé n'a pas d'imagination par objet (bébé v2+ : --oi_w > 0)"
    oi = m.oi.eval(); senses = int(getattr(oi, "senses", 0)); T = int(cfg.get("T", 16)); av_plan0.T = T                                             # Push0 lit la longueur des séquences dans av_plan0
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; K = a.k; t = a.t if a.t >= 0 else T // 2 - 1
    assert 3 <= t and t + K <= T - 1, f"il faut 3 ≤ t et t + k ≤ {T - 1}"
    wk = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ", "vary")}   # (« vary » retiré : mêmes scènes pour tous les bébés, et caches() refait les tirages du jeu d'origine)
    if not wk.get("push", 0): log("(la sauvegarde ne porte pas le jeu de poussée : réglages de run_bebe4.sh pris dans av_objpos_diag.PUSH_WKW)"); wk = dict(PUSH_WKW)
    assert not wk.get("blocks") and not wk.get("touch"), "caches() ne refait pas les tirages d'un monde de blocs / d'objets collés"
    wk.update(p_out=0.0, p_parent=0.0, kick=0.0, calm=a.calm)                                                                                 # un objet, table dans le champ, pas de parent (comme l'examen)
    log(f"BÉBÉ GELÉ : {fck} (pas {ck['state']['it']}) | imagination par objet enchaînée, t = {t}, {K} pas | {a.n} scènes | monde : {wk}")
    S, D = scenes(a, wk, T, t, K, nP, P_, log, t0); n = len(S["kind"])
    LN = lambda u: F.layer_norm(u.float(), (d,))

    @torch.no_grad()
    def latents(b):                              # lot complet -> vrais latents de vue (B, T, npf, d), gestes, bras, toucher, sens (B, 3, T, d) — comme l'examen (oi_lat d'av_phase0)
        tok, cmd = to_tok0(b, st, v, P_, dev); B = len(tok); za = LN(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)))
        return za[:, :nv].view(B, T, npf, d), cmd, tok[:, nv + 2 * T:, :4], tok[:, nv + T:nv + 2 * T, :8], za[:, nv:nv + 3 * T].view(B, 3, T, d)

    @torch.no_grad()
    def present(b):                              # comme le PLANIFICATEUR (av_plan0 imag_cost) : cases de l'image t vues SANS le futur ; sens du présent lus sur le lot « futur vide »
        tok, _ = to_tok0(b, st, v, P_, dev); B = len(tok); vi = torch.arange((t + 1) * npf, device=dev).expand(B, -1)
        zt = LN(tgt(tok[:, :(t + 1) * npf], vi))[:, -npf:]
        if a.sens == "passe":                    # sens du présent lus par l'œil-cible sur les jetons ≤ t (comme l'entraînement --oi_past 1)
            ci = torch.cat([torch.arange((t + 1) * npf), nv + torch.arange(t + 1), nv + T + torch.arange(t + 1), nv + 2 * T + torch.arange(t + 1)]).to(dev)
            zp = LN(tgt(tok[:, ci], ci.expand(B, -1))); q = (t + 1) * npf
            return zt, torch.stack([zp[:, q + t], zp[:, q + (t + 1) + t], zp[:, q + 2 * (t + 1) + t]], 1)
        zf = LN(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)))
        return zt, torch.stack([zf[:, nv + t], zf[:, nv + T + t], zf[:, nv + 2 * T + t]], 1)

    avg = lambda x, M: (x * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp_min(1) if x.dim() == 3 else (x * M).sum(1) / M.sum(1).clamp_min(1)

    @torch.no_grad()
    def mesure(Df, mode):
        R = {}; add = lambda k_, x: R.setdefault(k_, []).append(x)
        for i in range(0, n, a.bs):
            sl = slice(i, i + a.bs); Z, cmd, prop, tch, Zs = latents({k_: x[sl] for k_, x in Df["b"].items()})
            Zt, sn = (Z[:, t], Zs[:, :, t]) if mode == "tout" else present({k_: x[sl] for k_, x in S["bP"].items()})
            sn = sn if senses else None
            pl, f8, _, _ = oi.roll(Zt, cmd, prop, tch, t, K, sens=sn); ps = oi.roll(Zt, cmd, prop, tch, t, K, zero_flow=True, sens=sn)[0]
            fo0, fh0 = S["FO0"][sl], S["FH0"][sl]; core = ((fo0 >= 0.5) & (fh0 < 0.1)).float(); hc = (fh0 >= 0.5).float()                      # cases de l'objet / de la main à t (seuils de l'examen)
            for j in range(1, K + 1):
                f = (f8 if j == K else oi.roll(Zt, cmd, prop, tch, t, j, sens=sn)[1]).cpu() * P_                                               # déplacement total des grains après j pas (px)
                foj, fhj = Df["FO"][sl, j - 1], Df["FH"][sl, j - 1]; ev = (((fo0 >= 0.1) | (foj >= 0.1)) & (fh0 < 0.02) & (fhj < 0.02)).float()
                add(("dt", j), Df["POS"][sl, j] - Df["POS"][sl, 0]); add(("di", j), avg(f, core)); add(("ht", j), Df["HND"][sl, j] - Df["HND"][sl, 0]); add(("hi", j), avg(f, hc))
                for nm, q in (("c", Zt), ("s", ps[j - 1]), ("m", pl[j - 1])):
                    e = (q - Z[:, t + j]).abs().mean(-1).cpu(); add(("e" + nm, j), avg(e, ev)); add(("g" + nm, j), e.mean(1))
                add(("ok", j), (core.sum(1) > 0) & (ev.sum(1) > 0)); add(("okh", j), hc.sum(1) > 0)
        return {k_: torch.cat(x) for k_, x in R.items()}

    modes = (("passe", "PRÉSENT DONNÉ COMME AU PLANIFICATEUR (son œil n'a vu que les images ≤ t)"), ("tout", "PRÉSENT DONNÉ COMME À L'EXAMEN (œil-cible sur toute la séquence, futur compris)"))
    for mode, mnom in modes:
        if a.vue not in (mode, "les2"): continue
        log(f"\n================ {mnom} | {time.time() - t0:.0f}s"); RES = {}
        for f, fnom in FAMS:
            g = np.linalg.norm(D[f]["G"], axis=-1) * H
            log(f"\n--- {fnom} | geste moyen {g.mean():.2f} px par pas (médiane {np.median(g):.2f}) | séquences avec contact {D[f]['C'].any(1).mean():.0%} | déplacements en px, à chaque pas depuis t")
            RES[f] = tableau(mesure(D[f], mode), K, log); RES[f]["geste"] = float(g.mean()); RES[f]["contact"] = float(D[f]["C"].any(1).mean())
        log(f"\n--- SYNTHÈSE à {K} pas ({mode}) — amplitude = imaginé / vrai ; « / horl. » = erreur du module ÷ erreur de « recopier + horloge » (< 1 = le déplacement imaginé aide)")
        log(f"   {'famille':<8s} | geste px/pas | contact | objet poussé | MAIN ampl.   cos | OBJET POUSSÉ vrai px  ampl.   cos | immobile : dérive px | err. latente objet poussé : module  / horl. | image entière : module  / horl.")
        for f, _ in FAMS:
            r = RES[f]
            log(f"   {f:<8s} | {r['geste']:12.2f} | {r['contact']:7.0%} | {r['part']:12.0%} | {r['h_a']:9.0%} {r['h_c']:+5.2f} | {r['o_v']:20.2f} {r['o_a']:6.0%} {r['o_c']:+5.2f} | {r['der']:20.2f} | "
                f"{r['em']:34.3f} {r['em'] / r['es']:8.2f} | {r['gm']:22.3f} {r['gm'] / r['gs']:8.2f}")
        log(f"   À DÉPLACEMENT VRAI ÉGAL (objet, à {K} pas) : n | amplitude | cos")
        log(f"   {'famille':<8s} | " + " | ".join(f"{('%g–%g px' % (lo, hi)) if hi < 1e8 else ('> %g px' % lo):>22s}" for lo, hi in BINS))
        for f, _ in FAMS:
            log(f"   {f:<8s} | " + " | ".join(f"{n_:6d} {a_:6.0%} {c_:+8.2f}" if n_ >= 5 else f"{n_:6d} {'trop peu':>15s}" for n_, a_, c_ in RES[f]["bins"]))
    log(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
