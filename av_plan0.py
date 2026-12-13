"""
PLANIFICATION avec le bébé de PHASE 0 (le test qui compte) : « pousse l'objet sur la cible », jamais appris.
Le bébé a seulement babillé (av_phase0.py). Ici, il IMAGINE les conséquences de séquences de gestes avec son modèle du
monde (encodeur des 4 sens gelé + prédicteur conditionné par la COMMANDE, en une passe : contexte = tout ce qu'il a vécu
jusqu'à t, requêtes = vue de la frame t+h), choisit la meilleure (CEM), joue le 1er geste, regarde, recommence (MPC).
Coût = distance objet–cible lue par un LECTEUR de positions (instrument supervisé, comme en phase 2 ; entraîné sur les
latents cibles normalisés = l'espace que le prédicteur imite).

Sorties :
  1 LECTEUR : précision sur les vrais latents (px), main et objet ;
  2 IMAGINATION DÉCODÉE : contexte frames 0..7, futur 8..15 imaginé avec SES gestes vs ceux d'une autre séquence vs copie ;
  3 DIAG (c) : l'imagination classe-t-elle des gestes candidats comme la VRAIE physique ? (corrélation de rang) ;
  4 PLANIFICATION : hasard / oracle (connaît l'état) / MPC du bébé — distance finale, réussite (< 0.06), progrès.
Repères phase 2 (autre monde, 2 disques) : hasard 0.201 / 2 %, oracle 0.145 / 18 %, MPC 0.175–0.18 / 0–5 %, état exact 0.121 / 27 %.

  python av_plan0.py --ckpt /content/drive/MyDrive/jepa_runs/phase0.pt
"""
import argparse, copy, math, os, time
import numpy as np, torch, torch.nn.functional as F
from av_jepa import PAL, SPF, SR, band_matrix, render_audio, hum_signal
from av_world0 import gen_world0, cont_sound, SHOULDER
from av_world5 import shape_alpha
from av_shape import contact as shape_contact, shape_sdf
from av_dev_long import _PosReader
from av_phase0 import Baby0, baby_from_cfg, to_tok0, to_np, to_torch, layout, VIEW, T, H, goal_encode

VMAX = 0.1

class LocalReader(torch.nn.Module):
    """LECTEUR LOCAL (instrument adapté à un œil local) : chaque case lit dans SON latent « la chose est-elle chez moi ? » (score) et
    « où exactement dans ma case ? » (décalage) ; la position = moyenne des centres de cases + décalages, pondérée par les scores
    (softmax). Rien n'est mélangé entre cases. Même interface que _PosReader : sorties NORMALISÉES ((pos − mu) / sd)."""
    def __init__(s, d, npf, nout=4, h=128, mu=None, sd=None):
        super().__init__(); nP = int(round(npf ** 0.5)); s.nP, s.k = nP, nout // 2
        s.f = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU())
        s.score, s.off = torch.nn.Linear(h, s.k), torch.nn.Linear(h, 2 * s.k)
        r, c = torch.meshgrid(torch.arange(nP), torch.arange(nP), indexing="ij")
        s.register_buffer("ctr", torch.stack([(c.flatten() + 0.5) / nP, (r.flatten() + 0.5) / nP], -1).float())   # (npf, 2) x, y
        s.register_buffer("mu", torch.zeros(nout) if mu is None else mu.float().clone()); s.register_buffer("sd", torch.ones(nout) if sd is None else sd.float().clone())
    def forward(s, x):
        f = s.f(x.float()); w = s.score(f).softmax(1)                                   # (B, npf, k) : où est chaque chose
        off = torch.tanh(s.off(f)).view(*f.shape[:2], s.k, 2) * (0.5 / s.nP)            # décalage dans la case
        pos = (w.unsqueeze(-1) * (s.ctr[None, :, None] + off)).sum(1).reshape(len(x), -1)   # (B, 2k)
        return (pos - s.mu) / s.sd

class Push0:
    """un épisode de la tâche dans la PHYSIQUE du monde 0e (copie de gen_world0, 1 objet au repos, main R 0.07, bras limité)."""
    def __init__(s, ep, a_sub=2, hum=0.15, dmin=0.12, dmax=0.22, fric=0.004, task="objet", blocks=False, damp=0.0, echo=0.0, L=None, shape_phys=False, obj_scale=1.0, hd=None, easy=None):   # hd = (min, max) : distance main–objet au départ (None = près, comme avant)
        s.task, s.blocks, s.bowl, s.shape_phys = task, blocks, task == "bol", shape_phys or task == "pusht"
        s.damp, s.echo, s.vib = damp, echo, np.zeros(2, np.float32)   # MÊME monde que le vécu (remarque user : pas de patinoire si le bébé a appris sur une table)                            # « main » : amener SA MAIN sur un point, pièce VIDE (idée user)
        rng = np.random.default_rng(10_000 + ep); s.rng = np.random.default_rng(20_000 + ep); s.a_sub, s.hum = a_sub, hum
        s.Rh, s.Lr = 0.07, 0.9; s.kind = 3 if task == "pusht" else int(rng.integers(0, 4))   # PUSH-T : toujours un T
        s.sz = obj_scale * (rng.uniform(0.12, 0.16) if s.kind == 3 else rng.uniform(0.08, 0.14)); s.rc = (0.95 if s.kind == 3 else 0.9) * s.sz
        s.col = np.clip(PAL[rng.integers(len(PAL))] * rng.uniform(0.7, 1.0) + rng.normal(0, 0.08, 3), 0.1, 0.95).astype(np.float32)
        s.m = float(np.exp(rng.uniform(np.log(1 / 3), np.log(3)))); s.mat = int(rng.integers(0, 3)); s.fric = fric   # frottement « s'arrête vite » (vécu en babillant) : sinon l'objet glisse comme sur la glace
        if blocks: s.m = float(np.exp(np.log(s.m) * np.log(1.25) / np.log(3)))   # BLOC : masse ~constante (mêmes tirages aléatoires)
        for _ in range(500):                                            # objet À PORTÉE, avec de la place autour pour pousser
            s.P = rng.uniform(s.rc + 0.05, 1 - s.rc - 0.05, 2).astype(np.float32)
            if np.linalg.norm(s.P - SHOULDER) < s.Lr - s.rc - 0.12: break
        s.V = np.zeros(2, np.float32); s.ang = float(rng.uniform(0, 2 * math.pi)); s.om = 0.0
        for _ in range(500):                                            # la main démarre PRÈS de l'objet
            s.Hp = s.place(rng.uniform(s.Rh, 1 - s.Rh, 2)); dd = np.linalg.norm(s.P - s.Hp)
            if (hd[0] if hd else s.rc + s.Rh + 0.03) < dd < (hd[1] if hd else 0.3): break
        for _ in range(500):                                            # cible à 0.12–0.22 de l'objet, dans le champ et à portée
            a_ = rng.uniform(0, 2 * math.pi); s.g = (s.P + rng.uniform(dmin, dmax) * np.array([math.cos(a_), math.sin(a_)])).astype(np.float32)
            if np.all((s.g > s.rc + 0.02) & (s.g < 1 - s.rc - 0.02)) and np.linalg.norm(s.g - SHOULDER) < s.Lr - 0.05: break
        if easy:                                                        # TEST FACILE (remarque user : objet collé au bord / à contourner = trop dur) : objet au MILIEU, loin des bords ; main « derriere » (alignée, il suffit de pousser), « cote » ou « devant » (à contourner)
            r2 = np.random.default_rng(30_000 + ep); off = {"derriere": 0.0, "cote": math.pi / 2, "devant": math.pi}[easy]
            for _ in range(5000):
                s.P = r2.uniform(0.35, 0.65, 2).astype(np.float32); a_ = r2.uniform(0, 2 * math.pi); s.g = (s.P + r2.uniform(dmin, dmax) * np.array([math.cos(a_), math.sin(a_)])).astype(np.float32)
                b_ = a_ + math.pi + off * r2.choice([-1.0, 1.0]); hh = s.P + (s.rc + s.Rh + r2.uniform(0.04, 0.10)) * np.array([math.cos(b_), math.sin(b_)]); s.Hp = s.place(hh)
                if np.all((s.g > 0.15) & (s.g < 0.85)) and np.linalg.norm(s.g - SHOULDER) < s.Lr - 0.05 and np.linalg.norm(s.P - SHOULDER) < s.Lr - s.rc - 0.12 and np.linalg.norm(s.Hp - hh) < 1e-4: break
        s.touched = False
        if task.startswith("main"):                                     # pièce vide : l'objet est rangé loin (invisible, inerte)
            s.P = np.array([5.0, 5.0], np.float32); lo, hi = (0.35, 0.6) if task == "main_loin" else (0.15, 0.35)
            for _ in range(2000):
                s.Hp = s.place(rng.uniform(0.15, 0.85, 2)); a_ = rng.uniform(0, 2 * math.pi)
                s.g = (s.Hp + rng.uniform(lo, hi) * np.array([math.cos(a_), math.sin(a_)])).astype(np.float32)
                if np.all((s.g > 0.12) & (s.g < 0.88)) and np.linalg.norm(s.g - SHOULDER) < s.Lr - 0.03: break
        s.P0 = s.P.copy(); s.u = np.zeros(2, np.float32)
        if task in ("bouger", "direction"):                             # FAIRE BOUGER l'objet (n'importe comment / dans une direction donnée)
            for _ in range(2000):
                s.Hp = s.place(rng.uniform(s.Rh, 1 - s.Rh, 2)); dd = float(np.linalg.norm(s.P - s.Hp))
                if s.rc + s.Rh + 0.03 < dd < 0.3: break
            a_ = rng.integers(0, 4) * math.pi / 2; s.u = np.array([math.cos(a_), math.sin(a_)], np.float32)   # gauche/droite/haut/bas
            s.g = (s.P + 0.5 * s.u).astype(np.float32)                       # (repère de l'oracle : pousser franchement dans la direction)
        if task == "toucher":                                           # TOUCHER un objet immobile : la main part à 0.25–0.45 de lui
            for _ in range(2000):
                s.Hp = s.place(rng.uniform(s.Rh, 1 - s.Rh, 2)); dd = float(np.linalg.norm(s.P - s.Hp))
                if 0.25 < dd < 0.45: break
            s.g = s.P.copy()
        s.g_ang = s.ang                                                 # PUSH-T : orientation voulue = tournée de 30–90° (à gauche ou à droite)
        if task == "pusht": s.g_ang = float(s.ang + rng.choice([-1.0, 1.0]) * rng.uniform(math.pi / 6, math.pi / 2))
        L = s.L = L or T                                                # durée de l'épisode (> T : ÉPISODE LONG, le bébé voit une fenêtre de T images qui glisse)
        s.t = 0; s.X = np.zeros((L, H, H, 3), np.float32); s.XN = np.zeros((L, H, H, 3), np.float32); s.POS = np.zeros((L, 2), np.float32); s.HAND = np.zeros((L, 2), np.float32)
        s.ANG = np.zeros(L, np.float32)
        s.CMD = np.zeros((L, 2), np.float32); s.TOUCH = np.zeros((L, 8), np.float32); s.PROP = np.zeros((L, 4), np.float32)
        s.vact = np.zeros((L, 2), np.float32); s.ev = []; s.yy, s.xx = (np.mgrid[0:H, 0:H].astype(np.float32) + 0.5) / H
        s.PROP[0] = np.concatenate([s.Hp, s.vact[0]]) + s.rng.normal(0, 0.005, 4); s.record(0)
    def place(s, h):
        h = np.clip(h, s.Rh, 1 - s.Rh); d = h - SHOULDER; nd = float(np.linalg.norm(d))
        return (SHOULDER + d * s.Lr / nd if nd > s.Lr else h).astype(np.float32)
    def dist(s):
        if s.task == "toucher": return max(0.0, float(np.linalg.norm(s.Hp - s.P)) - (s.rc + s.Rh))   # écart avant le contact
        if s.task == "bouger": return max(0.0, 0.05 - float(np.linalg.norm(s.P - s.P0)))                 # il reste à le déplacer de…
        if s.task == "direction": return max(0.0, 0.05 - float((s.P - s.P0) @ s.u))                       # …dans la bonne direction
        if s.task == "pusht": return float(np.linalg.norm(s.P - s.g)) + 0.15 * s.ang_err()   # position + 0.15 × angle (rad)
        return float(np.linalg.norm((s.Hp if s.task.startswith("main") else s.P) - s.g))
    def ang_err(s):
        return abs((s.ang - s.g_ang + math.pi) % (2 * math.pi) - math.pi)
    def coverage(s, P=None, ang=None):
        """PUSH-T : part de la SURFACE DU T-BUT couverte par le T (règle du vrai Push-T : réussi si ≥ 95 %), géométrie exacte
        (av_shape.shape_sdf = le dessin) sur une grille fine (pas 0.002) autour du but. Repères (T de 0.14) : 95 % ≈ 0.005 de
        décalage (0.3 px) OU 2.5° ; l'ancienne règle « < 0.06 et < 20° » acceptait ~25 % de couverture."""
        if not hasattr(s, "_gc"):
            r = 1.45 * s.sz; X, Y = np.meshgrid(np.arange(s.g[0] - r, s.g[0] + r, 0.002), np.arange(s.g[1] - r, s.g[1] + r, 0.002))
            G = shape_sdf(s.kind, s.sz, s.g_ang, s.g[0], s.g[1], X, Y) > 0; s._gc = (X[G], Y[G])
        P, ang = (s.P, s.ang) if P is None else (P, ang); X, Y = s._gc
        return float(np.mean(shape_sdf(s.kind, s.sz, ang, P[0], P[1], X, Y) > 0))
    def frame(s, P, Hp, ang=None, hand=True):
        """image du monde avec l'objet en P et la main en Hp (le BOL, s'il y en a un, est un anneau gris fixe autour de la cible) ; hand=False : sans la main."""
        img = np.zeros((H, H, 3), np.float32)
        if s.bowl:
            r_ = np.sqrt((s.xx - s.g[0]) ** 2 + (s.yy - s.g[1]) ** 2); rb = s.rc + 0.035
            ring = np.clip(1.0 - np.abs(r_ - rb) * H / 0.9, 0, 1)[..., None]; img = img * (1 - ring) + 0.45 * ring
        al = shape_alpha(s.kind, s.sz, s.ang if ang is None else ang, P[0], P[1], s.xx, s.yy, H)[..., None]; img = img * (1 - al) + s.col * al
        if not hand: return img
        hx = np.clip((s.Rh * 0.85 - np.maximum(abs(s.xx - Hp[0]), abs(s.yy - Hp[1]))) * H + 0.5, 0, 1)[..., None]
        return img * (1 - hx) + hx
    def record(s, t, render=True):
        s.POS[t], s.HAND[t], s.ANG[t] = s.P, s.Hp, s.ang
        if render: s.X[t] = s.frame(s.P, s.Hp); s.XN[t] = s.frame(s.P, s.Hp, hand=False)   # XN : la même image SANS sa main (--see_hand 0)
    def step(s, cmd, render=True):
        t = s.t = s.t + 1; rc, m = s.rc, s.m; s.CMD[t] = np.clip(cmd, -VMAX, VMAX)
        H0 = s.Hp.copy(); s.Hp = s.place(s.Hp + s.CMD[t])
        if s.task.startswith("main"):                                   # pièce vide : seule la main bouge
            s.vact[t] = s.Hp - H0; s.PROP[t] = np.concatenate([s.Hp, s.vact[t]]) + s.rng.normal(0, 0.005, 4); s.record(t, render); return
        P0 = s.P.copy(); s.P = s.P + s.V; s.ang += s.om
        for dd in range(2):                                             # murs
            if s.P[dd] < rc or s.P[dd] > 1 - rc:
                wall = rc if s.P[dd] < rc else 1 - rc; fr_ = float(np.clip((wall - P0[dd]) / (s.V[dd] + 1e-9), 0, 0.999))
                J = 2 * m * abs(s.V[dd]); s.V[dd] = -s.V[dd]; s.om += s.rng.normal(0, 0.05)
                s.P[dd] = 2 * rc - s.P[dd] if s.P[dd] < rc else 2 * (1 - rc) - s.P[dd]
                if J > 1e-4: s.ev.append((t - 1 + fr_, 0, J, s.P[0]))
        vh = s.Hp - H0; dv = s.P - s.Hp; dist = float(np.linalg.norm(dv)); lim = rc + s.Rh
        c_ = shape_contact(s.kind, s.sz, s.ang, s.P, s.V, s.om, m, s.Hp, vh, s.Rh) if s.shape_phys else None
        if (c_ is not None) if s.shape_phys else (1e-6 < dist < lim):  # main <-> objet (même règle que le monde vécu)
            nv = c_["nv"] if s.shape_phys else dv / dist; vh_n = float(vh @ nv); vo_n = float(s.V @ nv); s_ = vo_n - vh_n
            side = (0 if nv[0] > 0 else 1) if abs(nv[0]) >= abs(nv[1]) else (2 if nv[1] > 0 else 3); J = 0.0
            if s.shape_phys and c_["J"] > 0:                            # PHYSIQUE DE FORME : impulsion au point de contact (rotation)
                J = c_["J"]; s.V, s.om = c_["V"].astype(np.float32), c_["om"]; s.ev.append((t - 0.5, 0, J, float((s.P[0] + s.Hp[0]) / 2)))
                if s.echo > 0: s.vib = s.vib - J * nv
            elif not s.shape_phys and s_ < 0:
                J = -2 * s_ * m / (1 + m); s.V = s.V + J / m * nv; s.om += s.rng.normal(0, 0.1); s.ev.append((t - 0.5, 0, J, float((s.P[0] + s.Hp[0]) / 2)))
                if s.echo > 0: s.vib = s.vib - J * nv                  # le choc repousse le bras (rémanence, comme le monde vécu)
            ov = c_["ov"] if s.shape_phys else lim - dist; w_ = m / (1 + m)
            s.Hp = s.place(s.Hp - nv * ov * w_); s.P = np.clip(s.P + nv * ov * (1 - w_), rc, 1 - rc).astype(np.float32)
            s.TOUCH[t, 2 * side] += J; s.TOUCH[t, 2 * side + 1] = max(s.TOUCH[t, 2 * side + 1], w_); s.touched = True
        v_ = float(np.linalg.norm(s.V)); s.V = (s.V * np.clip(1 - s.fric / (v_ + 1e-9), 0, 1)).astype(np.float32)
        s.om *= 0.97 if s.fric < 0.003 else 0.9
        if s.blocks: s.V = (s.V * 0.25).astype(np.float32); s.om *= 0.5        # BLOC : il ne bouge que poussé
        if s.damp > 0: s.V = (s.V * (1 - s.damp)).astype(np.float32); s.om *= 1 - s.damp   # frottement de table (--damp du vécu)
        if s.echo > 0:                                                  # rémanence du toucher (--echo du vécu)
            tr_ = s.TOUCH[t - 1]
            s.TOUCH[t, 0::2] += np.where(s.echo * tr_[0::2] > 0.003, s.echo * tr_[0::2], 0)
            s.TOUCH[t, 1::2] = np.maximum(s.TOUCH[t, 1::2], np.where(s.echo * tr_[1::2] > 0.05, s.echo * tr_[1::2], 0))
        s.vact[t] = s.Hp - H0; s.PROP[t] = np.concatenate([s.Hp, s.vact[t] + s.vib]) + s.rng.normal(0, 0.005, 4); s.record(t, render)
        s.vib = (-s.echo * s.vib if float(np.abs(s.vib).max()) * s.echo > 0.002 else np.zeros(2)).astype(np.float32)
    def batch(s, s0=0, nohand=False, pos=None, vfut=0.0):
        """vécu jusqu'à t -> lot (1, T, ...) des images s0 .. s0+T-1 (FENÊTRE ; s0 = 0 = comme avant) ; le futur est rempli « immobile » (hors contexte)."""
        W = slice(s0, s0 + T); t = s.t - s0
        Pp, Hh = s.POS[W].copy(), s.HAND[W].copy(); Pp[t + 1:], Hh[t + 1:] = s.POS[s.t], s.HAND[s.t]; vact = s.vact[W].copy(); vact[t + 1:] = (vfut, 0)
        if pos is not None: Pp = pos.copy()                             # (--snd_goal) positions de l'objet données : le SON d'une suite voulue
        extra = cont_sound(2 * s.hum * np.linalg.norm(vact, axis=1) / 0.08, Hh[:, 0], T, s.rng, "froisse")
        extra = extra + hum_signal(Pp[:, None], np.array([s.mat]), np.array([s.m]), T, s.hum, 1, "fric")
        ev = [(e[0] - s0,) + tuple(e[1:]) for e in s.ev if 0 <= e[0] - s0 < T]                  # chocs dans la fenêtre (temps décalés)
        Ls = SPF // s.a_sub; A = render_audio(ev, np.array([s.mat]), np.array([s.m]), T, s.a_sub, s.rng, band_matrix(Ls),
                                               np.hanning(Ls).astype(np.float32), np.arange(T * SPF) / SR, 1, np.zeros(T, bool), extra)
        w = dict(X=(s.XN if nohand else s.X)[W][None], A=A[None], TOUCH=s.TOUCH[W][None], PROP=s.PROP[W][None], CMD=s.CMD[W][None])
        return to_torch(to_np([w]))

def oracle(env):
    if env.task == "bouger":                                            # foncer dans l'objet
        d = env.P - env.Hp; n_ = float(np.linalg.norm(d)); return np.clip(d / max(n_, 1e-6) * VMAX, -VMAX, VMAX).astype(np.float32)
    if env.task == "toucher":                                           # aller droit vers l'objet jusqu'au contact
        d = env.P - env.Hp; n_ = float(np.linalg.norm(d)); spd = min(VMAX, env.dist() + 0.02)
        return np.clip(d / max(n_, 1e-6) * spd, -VMAX, VMAX).astype(np.float32)
    if env.task.startswith("main"):                                     # aller droit au point (vitesse ∝ distance restante)
        d = env.g - env.Hp; n_ = float(np.linalg.norm(d)); return np.clip(d * min(1.0, VMAX / max(n_, 1e-6)), -VMAX, VMAX).astype(np.float32)
    """connaît l'état ET la physique (masse, frottement) : contourne l'objet, se place derrière, donne UNE poussée dosée pour
    que l'objet s'arrête sur la cible (glissade v²/2f), puis attend qu'il s'arrête avant de corriger."""
    P, g, Hp = env.P, env.g, env.Hp; dg = g - P; dist = float(np.linalg.norm(dg)); u = dg / (dist + 1e-6); perp = np.array([-u[1], u[0]])
    if np.linalg.norm(env.V) > 0.003 or dist < 0.02: return np.zeros(2, np.float32)
    behind = P - u * (env.rc + env.Rh + 0.01); rel = Hp - P
    if np.linalg.norm(Hp - behind) < 0.02 and env.blocks:               # BLOC : pousser en continu, ralentir près de la cible
        return np.clip(u * min(0.08, max(dist - 0.005, 0.008)), -VMAX, VMAX).astype(np.float32)
    if np.linalg.norm(Hp - behind) < 0.02:                              # en place : vitesse de main pour la bonne glissade
        vh = math.sqrt(2 * env.fric * max(dist - 0.005, 0)) * (1 + env.m) / 2; return np.clip(u * max(vh, 0.012), -VMAX, VMAX).astype(np.float32)
    if rel @ u > -(env.rc + env.Rh) * 0.5: side = perp if rel @ perp > 0 else -perp; tgt = P + side * (env.rc + env.Rh + 0.06) - u * 0.05
    else: tgt = behind
    d = tgt - Hp; spd = min(VMAX, float(np.linalg.norm(d))); return np.clip(spd * d / max(np.linalg.norm(d), 1e-6), -VMAX, VMAX).astype(np.float32)

def snd_report(L, Hh, log, ks=("ah", "ar", "a0", "pj", "pjr"), nom="OUÏE"):
    """--snd_diag : SON ouïe imaginée pour un plan dit-elle que ce plan fera VRAIMENT glisser l'objet ? (instruments : sondes linéaires, épisodes de test à part)"""
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
    f32 = lambda k: np.concatenate([x[k] for x in L]).astype(np.float32); n_ = [len(x["mv"]) for x in L]
    mv, AH, AR, cand = f32("mv"), f32(ks[0]), f32(ks[1]), f32("cand"); n = len(mv); y = mv > 0.5
    ep = np.concatenate([np.full(k, x["ep"]) for k, x in zip(n_, L)]); A0 = np.concatenate([np.repeat(x[ks[2]].astype(np.float32), k, 0) for k, x in zip(n_, L)])
    rel = np.concatenate([np.repeat(x["rel"][None], k, 0) for k, x in zip(n_, L)]); gap = np.concatenate([np.full(k, x["gap"]) for k, x in zip(n_, L)])
    te = ep >= ep.max() - max(1, (ep.max() + 1) // 3) + 1; tr = ~te
    log(f"      {nom} IMAGINÉ(E) ({len(L)} relevés, {n} plans de {Hh} gestes joués pour de vrai ; « glisse » = l'objet bouge de > 0.5 px : {y.mean():.0%} des plans ; sondes entraînées sur {tr.sum()} plans, lues sur {te.sum()} plans d'autres épisodes)")
    def probe(X, X2=None):
        sc = StandardScaler().fit(X[tr]); m_ = LogisticRegression(C=0.05, max_iter=300).fit(sc.transform(X[tr]), y[tr]); return m_.predict_proba(sc.transform((X if X2 is None else X2)[te]))[:, 1]
    auc = lambda s_, m=None: roc_auc_score(y[te] if m is None else y[te][m], s_ if m is None else s_[m]) if (y[te] if m is None else y[te][m]).min() != (y[te] if m is None else y[te][m]).max() else float("nan")
    near = gap[te] < 6
    for nm, X in (("le son VRAIMENT entendu en jouant le plan (plafond)", AR.reshape(n, -1)), ("SON OUÏE IMAGINÉE pour le plan", AH.reshape(n, -1)),
                  ("sans son : les gestes du plan + où est l'objet par rapport à sa main", np.concatenate([cand.reshape(n, -1), rel], 1)),
                  ("ouïe imaginée + gestes + position", np.concatenate([AH.reshape(n, -1), cand.reshape(n, -1), rel], 1))):
        pr = probe(X); log(f"        sonde « ce plan fait glisser l'objet » sur {nm:<70s} : AUC {auc(pr):.2f} | main à moins de 6 px de l'objet : {auc(pr, near):.2f} | plus loin : {auc(pr, ~near):.2f}")
    pr = probe(AR.reshape(n, -1), AH.reshape(n, -1)); log(f"        LECTURE APPRISE SUR LE VRAI, APPLIQUÉE À L'IMAGINÉ (ce qu'il faut pour jouer sans juge) : AUC {auc(pr):.2f} | main à moins de 6 px de l'objet : {auc(pr, near):.2f} | plus loin : {auc(pr, ~near):.2f}")
    s1 = np.abs(AH - A0).mean((1, 2)); sp = np.linalg.norm(cand, axis=-1).mean(1); s1r = np.abs(AR - A0).mean((1, 2))
    log(f"        SANS SONDE — écart entre l'ouïe imaginée du plan et celle de « ne rien faire » : dit-il que l'objet glisse ? AUC {roc_auc_score(y, s1):.2f} | la vitesse des gestes seule : AUC {roc_auc_score(y, sp):.2f} | "
        f"cet écart suit la vitesse de sa main : corrélation {np.corrcoef(s1, sp)[0, 1]:+.2f} | (même écart avec le son vraiment entendu : AUC {roc_auc_score(y, s1r):.2f})")
    if ks[3] in L[0]:                           # la DIRECTION « ça glisse » tirée de ses latents (glisse − immobile, sans entraînement) : l'ouïe imaginée projetée dessus
        PJ, PJR = f32(ks[3]), f32(ks[4]); wi = lambda k, f_: np.nanmean([roc_auc_score(x["mv"] > 0.5, f_(x[k])) for x in L if 0 < (x["mv"] > 0.5).sum() < len(x["mv"])])
        log(f"        DIRECTION « ça glisse » (sans sonde, sans entraînement) — ouïe IMAGINÉE projetée : AUC moyenne sur le plan {roc_auc_score(y, PJ.mean(1)):.2f}, max {roc_auc_score(y, PJ.max(1)):.2f} | "
            f"ENTRE LES PLANS D'UN MÊME RELEVÉ (ce que voit le planificateur) : moyenne {wi(ks[3], lambda z: z.mean(1)):.2f}, max {wi(ks[3], lambda z: z.max(1)):.2f} | "
            f"son VRAIMENT entendu projeté : {roc_auc_score(y, PJR.mean(1)):.2f}, max {roc_auc_score(y, PJR.max(1)):.2f} (même relevé : {wi(ks[4], lambda z: z.mean(1)):.2f}) | projection et vitesse de sa main : corrélation {np.corrcoef(PJ.mean(1), sp)[0, 1]:+.2f}")
    e_ = np.abs(AH - AR).mean((1, 2)); e0 = np.abs(A0 - AR).mean((1, 2))
    log(f"        justesse de l'ouïe imaginée (écart au son vraiment entendu) : plans où l'objet GLISSE {e_[y].mean():.3f} (« ne rien faire » {e0[y].mean():.3f}) | plans où il ne bouge pas {e_[~y].mean():.3f} (« ne rien faire » {e0[~y].mean():.3f})")
    log(f"        le son vraiment entendu change-t-il quand l'objet glisse ? écart moyen entre deux plans du même relevé : {np.mean([np.abs(x[ks[1]].astype(np.float32)[x['mv'] > 0.5].mean(0) - x[ks[1]].astype(np.float32)[x['mv'] <= 0.5].mean(0)).mean() for x in L if (x['mv'] > 0.5).any() and (x['mv'] <= 0.5).any()]):.3f} (glisse − ne glisse pas, VRAI) | "
        f"{np.mean([np.abs(x[ks[0]].astype(np.float32)[x['mv'] > 0.5].mean(0) - x[ks[0]].astype(np.float32)[x['mv'] <= 0.5].mean(0)).mean() for x in L if (x['mv'] > 0.5).any() and (x['mv'] <= 0.5).any()]):.3f} (IMAGINÉ)")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--episodes", type=int, default=60); p.add_argument("--diag", type=int, default=30)
    p.add_argument("--gh_mode", type=int, default=2, help="--goal_hand 2 : 0 = cases à changer, dernière image du plan ; 1 = toutes les cases, dernière image ; 2 = toutes les cases, à CHAQUE pas du plan")
    p.add_argument("--plan_commit", type=int, default=1, help="avec --plan_best 1 : nombre de gestes du plan choisi joués avant de replanifier (1 = replanifie à chaque geste)")
    p.add_argument("--gh_alpha", type=float, default=1.0, help="--goal_hand 2 : part du trajet commandé que fait la main dans l'image-but"); p.add_argument("--gh_arm", type=int, default=0, help="--goal_hand 2 : 1 = main du but là où son bras imaginé la sent")
    p.add_argument("--rank_diag", type=int, default=0, help="avec --autopsy (sans --real_wm) : à chaque relevé, 128 plans au hasard notés par son coût IMAGINÉ selon plusieurs façons de traiter la main, comparés au coût vu dans le vrai monde")
    p.add_argument("--plan_avg", type=int, default=0, help="avec --plan_best 1 : 1 = joue le chemin MOYEN des meilleurs plans ; 2 = moyenne de tous les plans essayés pondérée par leur note (--avg_t = largeur)"); p.add_argument("--avg_t", type=float, default=0.5); p.add_argument("--avg_f", type=int, default=16, help="--plan_avg 3 : nombre de premiers morceaux comparés"); p.add_argument("--avg_m", type=int, default=16, help="--plan_avg 3 : nombre de suites par premier morceau")
    p.add_argument("--plan_best", type=int, default=0, help="1 = joue le 1er geste du MEILLEUR plan trouvé (pas de la moyenne des meilleurs) et garde ce plan comme point de départ au geste suivant")
    p.add_argument("--autopsy", type=int, default=0, help="tous les N gestes : SON coût pour des plans connus (rester, son plan, oracle contourner-pousser, main vers le T / le but) et leur effet réel")
    p.add_argument("--plan_c", type=int, default=3); p.add_argument("--plan_h", type=int, default=6); p.add_argument("--plan_seg", type=int, default=2)
    p.add_argument("--plan_steps", type=int, default=12, help="gestes par épisode (12 = comme à T=16)");
    p.add_argument("--propose", type=int, default=0, help="GESTES MANQUANTS (bébé entraîné avec --goal_w) : 1 = la tête propose les gestes vers l'image-but "
                   "(maintenant + but -> K gestes) et la recherche CEM PART de cette proposition (l'imagination vérifie) ; 2 = la proposition seule, exécutée "
                   "sans imagination (intuition « système 1 ») ; objet / pusht")
    p.add_argument("--propose_k", type=int, default=0, help="nb de gestes demandés à la tête (0 = son maximum, --goal_k de l'entraînement)")
    p.add_argument("--chain", type=int, default=0, help="1 = IMAGINER PAS À PAS en planifiant (idée user, sans réentraînement) : l'image t+1 depuis le vrai passé, "
                   "puis t+2 en repartant de t+1 IMAGINÉE (tous les sens, remise à l'échelle des latents de contexte), etc. — au lieu des Hh images d'un coup")
    p.add_argument("--cov", type=float, default=0.95, help="PUSH-T : réussite = COUVERTURE du T-but ≥ cov (règle du vrai Push-T, demande user) ; "
                   "0 = ancienne règle laxiste (< 0.06 et < 20°, ~25 %% de couverture suffisait). Journal : couverture finale / MAX (mesure de Diffusion Policy)")
    p.add_argument("--stop_success", type=int, default=0, help="1 = l'épisode S'ARRÊTE dès la réussite (règle du vrai Push-T : réussi s'il atteint le but à un moment) ; "
                   "0 = jugé à la fin seulement (ancien) ; journal « gestes jusqu'à la réussite »")
    p.add_argument("--slide", type=int, default=0, help="1 = ÉPISODES LONGS (idée user : un bébé plus jeune a besoin de plus de gestes) : --plan_steps peut dépasser T ; "
                   "à chaque geste le bébé voit ses T dernières images (fenêtre qui glisse) et imagine --plan_h images plus loin, puis replanifie"); p.add_argument("--pop", type=int, default=64); p.add_argument("--iters", type=int, default=4)
    p.add_argument("--n_read", type=int, default=6000); p.add_argument("--read_steps", type=int, default=4000)
    p.add_argument("--dump_n", type=int, default=0, help="enregistre les N premiers épisodes MPC (gestes + positions IMAGINÉES) pour les animations")
    p.add_argument("--task", type=str, default="objet", choices=["pusht", "objet", "main", "main_loin", "toucher", "bouger", "direction", "bol"], help="bol : pousser le BLOC dans le BOL (anneau gris visible autour de la cible) ; main / main_loin : SA MAIN sur un point (pièce vide, 0.15–0.35 / 0.35–0.6) ; toucher : toucher un objet immobile")
    p.add_argument("--where_diag", type=int, default=0, help="avec --rank_diag : OÙ SON IMAGINATION MET-ELLE LE T ? (11 déc. 2026) pour des plans qui poussent vraiment, la scène imaginée est comparée (dans ses latents) "
                   "à ce que son œil verrait avec le T à une part α de son vrai trajet (α = −1 … 1.5 ; 0 = pas bougé, 1 = là où il finit en vrai) ; contrôle = la vraie scène (doit donner 1) ; plans qui ne touchent pas : faux trajet de 4 px (doit donner 0)")
    p.add_argument("--far_diag", type=int, default=0, help="L'ŒIL RANGE-T-IL L'OBJET DANS SES CASES ? (11 déc. 2026, rien d'autre : ni épisodes) un petit lecteur (instrument, jeu libre à un objet) doit dire où est l'objet en ne voyant qu'UN QUART fixe de l'image (16 cases) ; "
                   "on regarde son erreur quand l'objet est DANS ce quart et quand il en est LOIN (≥ 8 px) ; contrôle : le même lecteur sur les pixels bruts des mêmes cases (loin = il ne peut pas savoir)")
    p.add_argument("--cell_diag", type=int, default=0, help="avec --rank_diag : D'OÙ VIENT SON COÛT, CASE PAR CASE ? (11 déc. 2026, sans entraînement) sur les 128 plans qui traversent l'endroit du T, son coût (écart imaginé ↔ but, par case) est découpé en cases de SA MAIN "
                   "(départ, trajet, arrivée), cases du T (départ et vraie arrivée), cases du BUT seul, FOND ; on mesure quelle part des différences de coût entre plans vient de chaque sorte de case, et si chaque part classe les plans comme la couverture réelle ; même découpe pour la vraie scène (contrôle)")
    p.add_argument("--where_fig", type=str, default="", help="avec --where_diag : planche d'images (départ | vrai après le plan | la vraie scène qui ressemble le plus à l'imaginé | carte par case : vert = l'imaginé ressemble au vrai, rouge = à « pas bougé »)")
    p.add_argument("--obj_diag", type=int, default=0, help="1 = diag de l'objet dans l'imagination (2b) puis arrêt")
    p.add_argument("--obj_diag_fig", type=str, default="/content/obj_diag.png")
    p.add_argument("--plan_hs", type=str, default="", help="balayage d'horizons pour le MPC, ex. 1,2,6 (même lecteur, un seul chargement)")
    p.add_argument("--subgoal", type=int, default=0, help="1 = SOUS-BUTS CODÉS À LA MAIN (objet / Push-T : se placer derrière puis pousser ; bouger : aller à l'objet puis pousser) — "
                   "AIDE EXTÉRIEURE (le point « derrière » est calculé par nous, pas par le bébé) : ne compte PAS comme une réussite du bébé (remarque user)")
    p.add_argument("--subgoals", type=str, default="", help="balayage, ex. 0,1")
    p.add_argument("--behind", type=float, default=0.21, help="sous-but « derrière » : distance au centre de l'objet perçu (> rayon objet + main ≈ 0.2, sinon inatteignable)"); p.add_argument("--sg_tol", type=float, default=0.06)
    p.add_argument("--reach", type=float, default=0.2, help="bouger : sous-but « aller à l'objet » tant que main–objet perçus > reach")
    p.add_argument("--cost_all", type=int, default=0, help="1 = coût moyen sur TOUS les pas du plan (sinon seulement la fin : le planificateur peut « remettre à plus tard »)")
    p.add_argument("--cost_alls", type=str, default="", help="balayage, ex. 0,1")
    p.add_argument("--blocks", type=int, default=0, help="1 = tâches dans le MONDE DE BLOCS (option B : l'objet ne bouge que poussé) ; lecteur entraîné avec blocs")
    p.add_argument("--film", type=int, default=0, help="FILM : une image par geste planifié pour les N premiers épisodes MPC (plan imaginé vs plan exécuté pour de vrai)")
    p.add_argument("--film_dir", type=str, default="/content")
    p.add_argument("--goal_hand", type=int, default=0, help="--goal_img : 1 = l'image-but montre aussi la MAIN à sa place actuelle (ancien) ; 0 = image-but SANS main "
                   "(décision user ; GIF 2026-10-22 : avec la main dessinée, le bébé « remplissait » la zone-but avec sa main au lieu d'y pousser le T)")
    p.add_argument("--pols", type=str, default="hasard,oracle", help="politiques de repère jouées avant le bébé (vide = le bébé seulement : GIF du bébé à moindre coût)")
    p.add_argument("--gif_frames", type=int, default=160, help="images max par GIF (au-delà : une image sur k)")
    p.add_argument("--gif", type=int, default=0, help="GIF ANIMÉ (demande user) des N premiers épisodes de CHAQUE politique (hasard, oracle, bébé) : "
                   "à gauche ce qui se passe, à droite l'image-but (sans la main) ; dans --film_dir, préfixe --gif_tag")
    p.add_argument("--gif_tag", type=str, default="gif")
    p.add_argument("--reader", type=str, default="attn", choices=["attn", "local"], help="INSTRUMENT de lecture des positions : attn = lecteur attentionnel "
                   "(conçu pour des cases globales) ; local = chaque case dit « la chose est chez moi + décalage » (adapté à un œil local)")
    p.add_argument("--read_level", type=str, default="top", choices=["top", "low", "both"], help="PYRAMIDE : à quel étage on LIT les positions — top = sortie du haut "
                   "(comme avant) ; low = étage fin ; both = les DEUX étages ensemble (général + précis, chaque case = [haut | fin])")
    p.add_argument("--read_on", type=str, default="real", choices=["real", "imag"], help="sur quoi le lecteur de l'IMAGINATION est entraîné : real = vrais latents "
                   "(comme avant) ; imag = latents IMAGINÉS (babillage, vraies positions) — l'imagination peut « écrire » autrement que l'œil ; la perception du présent garde le lecteur du réel")
    p.add_argument("--goal_img", type=int, default=0, help="1 = le BUT est une IMAGE (le monde voulu : objet dans le bol), comparée dans les latents du bébé "
                   "LÀ OÙ LA SCÈNE DOIT CHANGER (cases dont les pixels diffèrent entre maintenant et le but) ; aucun lecteur supervisé dans le coût")
    p.add_argument("--judge", type=int, default=0, help="JUGE APPRIS SUR SON JEU (av_judge.py, plan du 2026-11-10) à la place de l'écart des latents du --goal_img : "
                   "une petite tête dit COMBIEN DE GESTES séparent la scène imaginée de l'image-but (apprise sur le jeu libre, bébé gelé, sans démonstration) ; "
                   "1 = apprise sur de vraies scènes ; 2 = moitié vraies scènes, moitié scènes IMAGINÉES (leçon ARC : les juges meurent en imagination)")
    p.add_argument("--real_wm", type=int, default=0, help="INSTRUMENT (13 nov. 2026) : 1 = le VRAI MONDE à la place de son imagination — chaque plan candidat est joué "
                   "dans une copie du monde, son ŒIL regarde la vraie scène obtenue et son juge (ou l'écart à l'image-but) la note ; sépare « le but / le juge est mauvais » "
                   "de « l'imagination est mauvaise » (avec --goal_img ou --judge)")
    p.add_argument("--task_scale", type=float, default=1.0, help="taille des objets de la TÂCHE × task_scale (0 = celle du monde vécu, --obj_scale de l'entraînement) ; "
                   "constat du 13 nov. 2026 : les tâches gardaient des objets de taille 1 alors que D17q/D17r ont joué avec des objets × 1.8")
    p.add_argument("--sens_past", type=int, default=0, help="1 = l'ouïe, le toucher et le bras du PRÉSENT donnés à l'imagination par objet sont lus par l'œil-cible sur le passé seul (jetons ≤ t). "
                   "0 (avant) : lus sur la fenêtre entière dont le futur est rempli « immobile » — mesuré le 28 nov. 2026 sur le bébé v4 à 110k, ses gestes, 8 pas : direction de l'objet poussé +0.23 ainsi, +0.56 sur le passé seul")
    p.add_argument("--objimag", type=str, default="", help="IMAGINATION PAR OBJET (av_objimag.py, 13 nov. 2026) : module purement latent (groupes transportés pas à pas + horloge) "
                   "posé sur son œil, utilisé À LA PLACE de l'ancienne imagination pour comparer au but (--goal_img, sans juge) ; chaque pas du plan = un geste, une image")
    p.add_argument("--thing_cost", type=int, default=0, help="IDÉE USER (14 nov. 2026) : pas de juge entraîné — on INTERROGE SES LATENTS là où ça compte : avec --objimag, la scène imaginée "
                   "et l'image-but sont comparées seulement sur les cases que le module marque « chose » (dans l'une ou l'autre), sa main (située par le bras) mise à part : "
                   "sous sa main le monde est supposé inchangé")
    p.add_argument("--reach_diag", type=int, default=0, help="1 = DIAG DE PORTÉE (14 nov. 2026 : dans tous les essais le T n'est touché que dans les 10–40 premiers gestes) : tous les 5 gestes, "
                   "les plans du 1er tirage sont joués dans des copies du monde — part de ceux qui toucheraient vraiment l'objet, et ce que SON coût en dit, selon l'écart main–objet et le moment")
    p.add_argument("--sound_w", type=float, default=0.0, help="OUÏE (14 nov. 2026, demande user) : avec un module --objimag qui imagine le son, poids de l'ENVIE de « faire du bruit avec "
                   "quelque chose » (son imaginé avec la scène − son de son corps seul) face à la ressemblance au but (les deux centrées-réduites entre les plans) ; 0 = il entend seulement")
    p.add_argument("--snd_goal", type=int, default=0, help="BUT SONORE (14 nov. 2026, idée user : le bébé a grandi avec le son, pas d'entraînement en plus — on lui DONNE le son au "
                   "moment de décider) : l'ouïe de chaque plan est imaginée par le BÉBÉ lui-même (son imagination d'origine) et comparée au son d'une suite voulue, encodée par son œil-cible. "
                   "1 = le son du CHEMIN (le T glisse d'ici vers le but puis se tait ; l'image-but reste « le monde saute au but ») ; 2 = le GLISSEMENT FINAL (le but montré est une suite : "
                   "le T arrive au but en glissant sur les 3 dernières images, avec son bruit ; l'image-but ET le son viennent de cette suite) ; 3 = CRITÈRE DE CHEMIN : la direction « ça glisse » de ses latents d'ouïe (la suite entendue avec l'objet qui glisse − immobile), "
                   "son ouïe imaginée projetée dessus, à côté de l'image-but")
    p.add_argument("--snd_diag", type=int, default=0, help="1 = DIAG DE L'OUÏE IMAGINÉE (14 nov. 2026) : tous les 5 gestes, les plans du 1er tirage sont joués dans des copies du monde ; "
                   "SON ouïe imaginée pour chaque plan dit-elle que le plan fera vraiment glisser l'objet ? (face au son vraiment entendu, et aux gestes seuls)")
    p.add_argument("--snd_w", type=float, default=1.0, help="--snd_goal : poids du son face à l'image (les deux centrés-réduits entre les plans)")
    p.add_argument("--snd_v", type=float, default=0.03, help="--snd_goal : vitesse du glissement voulu (par image)")
    p.add_argument("--snd_hand", type=float, default=0.06, help="--snd_goal : vitesse de main supposée dans le son voulu (sa main fait du bruit en bougeant : sans ça, le son voulu dirait « ne bouge pas »)")
    p.add_argument("--sens_reader", type=int, default=0, help="ÉTAPE 7 (bébé v2, 15 nov. 2026) : N séquences de JEU LIBRE pour un PETIT LECTEUR de ses sens IMAGINÉS (ouïe + toucher imaginés pas à pas par "
                   "--objimag) : « vais-je SENTIR un contact à ce pas ? » — cible = SON vrai toucher (aucune étiquette du monde, jamais Push-T, bébé figé). Dans le coût : l'image donne le but, "
                   "ses sens imaginés donnent le chemin (plans où il sent qu'il touchera quelque chose)")
    p.add_argument("--sens_w", type=float, default=1.0, help="--sens_reader : poids du contact imaginé face à l'image-but (coût centré-réduit entre les plans)"); p.add_argument("--sens_steps", type=int, default=3000)
    p.add_argument("--sens_diag", type=int, default=0, help="1 = DIAG du petit lecteur (15 nov. 2026 : dans Push-T ses sens imaginés ne favorisent pas les plans qui touchent) : en jeu libre, annonce-t-il un contact "
                   "À VENIR (il ne touche rien maintenant) selon la distance main–objet et l'horizon ? ; avec --reach_diag : dans Push-T, plans joués pour de vrai — ses sens imaginés / son coût image séparent-ils "
                   "les plans qui touchent, et que disent ses sens selon l'endroit où finit la main (coins) ?")
    p.add_argument("--see_hand", type=int, default=1, help="0 = IDÉE USER (13 nov. 2026) : sa main N'EST PAS dans les images qu'il voit pendant la tâche (il la sent par le bras "
                   "et le toucher) ni dans l'image-but — sans réentraînement ; les GIF, eux, montrent toujours la main")
    p.add_argument("--mask_hand", type=int, default=0, help="1 = la comparaison au but (--goal_img sans juge) IGNORE les cases où sera sa main après le geste "
                   "(position connue par le bras : main sentie + gestes du plan) ; 2 = sous sa main le monde est supposé INCHANGÉ (1 laissait « cacher l'erreur avec sa main »)")
    p.add_argument("--imag_ref", type=int, default=0, help="1 = SANS ENTRAÎNEMENT (10 déc. 2026) : la scène imaginée est corrigée de l'écart de fond imaginé − vu, mesuré sur le plan « rester » (écart ≈ 105 quand tout est juste, contre ≈ 0.6 pour un objet déplacé)")
    p.add_argument("--judge_file", type=str, default="", help="--judge 3 : fichier du juge (rechargé s'il existe, sinon appris puis enregistré)")
    p.add_argument("--judge_n", type=int, default=3000, help="séquences de jeu libre du juge"); p.add_argument("--judge_steps", type=int, default=3000); p.add_argument("--judge_seeds", type=int, default=3)
    p.add_argument("--move_diag", type=int, default=0, help="1 = TEST DU SENS DU MOUVEMENT seulement (av_move_diag.py, étape 4 du plan du 2026-11-10) : bébé gelé, une petite tête dit dans "
                   "quelles cases le monde sans sa main aura changé après h gestes — lue sur le vrai futur (plafond), sur l'imaginé avec SES gestes et avec ceux d'un AUTRE ; puis s'arrête")
    p.add_argument("--move_h", type=int, default=6, help="horizon maximal du test --move_diag"); p.add_argument("--move_seeds", type=int, default=2)
    p.add_argument("--hand_sense", type=str, default="vue", choices=["vue", "bras"], help="AUDIT DES SENS : où le bébé sait où est SA MAIN — vue = lue dans l'image "
                   "(imaginée) ; bras = lue dans le BRAS (proprioception, imaginée par le prédicteur) : planification et calibration utilisent alors la main du bras")
    p.add_argument("--senses", type=int, default=0, help="1 = AUDIT DES SENS (section 2s) : la main lue dans le BRAS imaginé et le CONTACT lu dans le TOUCHER imaginé, "
                   "vs copie et vs les gestes d'un AUTRE (l'imagination de chaque sens dépend-elle des gestes ?)")
    p.add_argument("--instr", type=int, default=0, help="MESURE DE L'INSTRUMENT (tâche main) : N épisodes ; pour des gestes de familles différentes (babillage, "
                   "candidats CEM, gestes extrêmes, plans choisis par le planificateur), main lue par le lecteur dans l'imagination vs dans les vraies images "
                   "vs vraie position, et un lecteur NEUF entraîné sur l'imagination (l'info est-elle là ?) ; puis arrêt")
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    if a.judge: a.goal_img = 1                                           # le juge compare la scène imaginée à l'IMAGE-but
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]
    wk_ = cfg.get("wkw", {}); print(f"monde des tâches = monde vécu : frottement {wk_.get('damp', 0.0)}, rémanence {wk_.get('echo', 0.0)}", flush=True)
    global T; T = int(cfg.get("T", 16)); import av_phase0; av_phase0.T = T                 # longueur des séquences de l'instantané
    h = T // 2; nf = min(8, T - h)                                                   # contexte frames < h, imaginé h .. h+nf-1 (8 images comme à T=16)
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; md, fr = layout(nv, npf); v = VIEW["0e"]; d = cfg["d"]
    m = baby_from_cfg(cfg, dev)
    m.load_state_dict(ck["m"]); m.eval(); tgt = copy.deepcopy(m.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval()
    print(f"bébé de phase 0, pas {ck['state']['it']} | {time.time() - t0:.0f}s", flush=True)
    if a.read_level != "top": assert int(cfg.get("levels", 0)), "--read_level low/both : bébé à pyramide (--levels) seulement"
    LN = lambda u: F.layer_norm(u.float(), (d,))
    def teachN(x, ix):                                                   # latents NORMALISÉS de l'œil-cible à l'étage lu (dR par case)
        if a.read_level == "top": return LN(tgt(x, ix))
        top_, low_ = tgt(x, ix, levels=True)
        return LN(low_) if a.read_level == "low" else torch.cat([LN(top_), LN(low_)], -1)
    def imagine(*ar, **kw):                                              # imagination à l'étage lu
        if a.read_level == "top": return m.pred(*ar, **kw)
        top_, low_ = m.pred(*ar, ret_low=True, **kw)
        return low_ if a.read_level == "low" else torch.cat([top_.float(), low_.float()], -1)
    dR = 2 * d if a.read_level == "both" else d
    if a.move_diag:                             # ---------- TEST DU SENS DU MOUVEMENT (rien d'autre : ni lecteur, ni épisodes)
        from av_move_diag import move_diag
        move_diag(m, teachN, imagine, cfg, st, dev, dR, a.move_h, plan_c=a.plan_c, n=a.judge_n, steps=a.judge_steps, seeds=a.move_seeds, log=lambda s_: print(s_, flush=True)); return

    @torch.no_grad()
    def vis_lat(b, bs=50):                      # latents CIBLES normalisés (= ce que le prédicteur imite) : (n, T, npf, d)
        out = []
        for i in range(0, len(b["X"]), bs):
            tok, _ = to_tok0({k: x[i:i + bs] for k, x in b.items()}, st, v, P_, dev); ix = torch.arange(nv, device=dev).expand(len(tok), -1)
            out.append(teachN(tok[:, :nv], ix).view(len(tok), T, npf, dR).half().cpu())
        return torch.cat(out)
    # ---------- 1 LECTEUR (instrument) : objet + main, monde 0e à UN objet
    w = gen_world0(a.n_read, "0e", T, H, seed=777, **{**cfg.get("wkw", {}), **({"blocks": 1.0} if a.blocks else {})}); keep = np.where(w["NOBJ"] == 1)[0]
    wb = to_np([{k: w[k][keep] for k in ("X", "A", "TOUCH", "PROP", "CMD")}]); b = to_torch(wb); n = len(keep)
    Y = torch.from_numpy(np.concatenate([w["POS"][keep, :, 0], w["HAND"][keep]], -1)).float()       # (n, T, 4)
    Z = vis_lat(b); ntr = int(0.8 * n); Ztr, Ytr = Z[:ntr].flatten(0, 1), Y[:ntr].flatten(0, 1)
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-6; torch.manual_seed(0)
    mk_reader = lambda nout, mu_, sd_: (LocalReader(dR, npf, nout, mu=mu_, sd=sd_) if a.reader == "local" else _PosReader(dR, npf, nout=nout)).to(dev)
    ro = mk_reader(4, mu, sd)
    opt = torch.optim.AdamW(ro.parameters(), 3e-4, weight_decay=0.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.read_steps)
    for _ in range(a.read_steps):
        bi = torch.randint(0, len(Ztr), (256,)); l = F.mse_loss(ro(Ztr[bi].to(dev).float()), ((Ytr[bi] - mu) / sd).to(dev))
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    ro.eval(); mu, sd = mu.to(dev), sd.to(dev)
    read = lambda z: ro(z.float()) * sd + mu
    read_now = read                                                      # PERCEPTION du présent : toujours le lecteur du réel
    with torch.no_grad():
        pt = torch.cat([read(Z[ntr:].flatten(0, 1)[i:i + 512].to(dev)).cpu() for i in range(0, (n - ntr) * T, 512)])
    e = (pt - Y[ntr:].flatten(0, 1)).view(-1, 2, 2).norm(dim=-1) * 32
    print(f"1 LECTEUR sur vrais latents ({n} séq. à 1 objet) : objet {e[:, 0].mean():.2f} px, main {e[:, 1].mean():.2f} px  ({time.time() - t0:.0f}s)", flush=True)
    if a.far_diag:                              # ---------- L'ŒIL RANGE-T-IL L'OBJET DANS SES CASES ?
        Xp = b["X"]; assert Xp.shape[1:] == (T, H, H, 3), Xp.shape
        PX = (Xp.view(n, T, nP, P_, nP, P_, 3).permute(0, 1, 2, 4, 3, 5, 6).reshape(n, T, npf, P_ * P_ * 3).float() / 255).half()
        Yo = Y[..., :2]; yo_tr, yo_te = Yo[:ntr].flatten(0, 1), Yo[ntr:].flatten(0, 1); mu2, sd2 = yo_tr.mean(0), yo_tr.std(0) + 1e-6; hq = nP // 2; res = {}
        for nm_, SRC in (("LATENTS de son œil", Z), ("PIXELS bruts (contrôle)", PX)):
            for qy in (0, 1):
                for qx in (0, 1):
                    idx = torch.tensor([(qy * hq + r_) * nP + qx * hq + c_ for r_ in range(hq) for c_ in range(hq)])
                    Str, Ste = SRC[:ntr].flatten(0, 1)[:, idx], SRC[ntr:].flatten(0, 1)[:, idx]; torch.manual_seed(0)
                    rq = _PosReader(SRC.size(-1), len(idx), nout=2).to(dev); opt = torch.optim.AdamW(rq.parameters(), 3e-4, weight_decay=0.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.read_steps)
                    for _ in range(a.read_steps):
                        bi = torch.randint(0, len(Str), (256,)); l = F.mse_loss(rq(Str[bi].to(dev).float()), ((yo_tr[bi] - mu2) / sd2).to(dev))
                        opt.zero_grad(); l.backward(); opt.step(); sch.step()
                    rq.eval()
                    with torch.no_grad(): pq = torch.cat([rq(Ste[i:i + 512].to(dev).float()).cpu() for i in range(0, len(Ste), 512)]) * sd2 + mu2
                    lo = torch.tensor([qx * 0.5, qy * 0.5]); dq = (torch.maximum(lo - yo_te, yo_te - (lo + 0.5)).clamp_min(0)).norm(dim=-1) * H     # distance de l'objet au quart vu (px ; 0 = dedans)
                    er = (pq - yo_te).norm(dim=-1) * H; ch = (yo_te - mu2).norm(dim=-1) * H                                                        # erreur du lecteur ; erreur de « toujours dire le milieu »
                    for kk, sel in (("dedans", dq == 0), ("à 0–8 px", (dq > 0) & (dq < 8)), ("LOIN (≥ 8 px)", dq >= 8)):
                        res.setdefault((nm_, kk), []).append((float(er[sel].mean()), float(ch[sel].mean()), int(sel.sum())))
                    print(f"   {nm_} | quart ({qx}, {qy}) : " + " | ".join(f"objet {kk} : erreur {res[(nm_, kk)][-1][0]:.1f} px (dire le milieu {res[(nm_, kk)][-1][1]:.1f}, n={res[(nm_, kk)][-1][2]})" for kk in ("dedans", "à 0–8 px", "LOIN (≥ 8 px)")) + f"  ({time.time() - t0:.0f}s)", flush=True)
        print("L'ŒIL RANGE-T-IL L'OBJET DANS SES CASES ? lecteur qui ne voit qu'un quart de l'image (16 cases), moyenne des 4 quarts — erreur sur la position de l'objet (px) :", flush=True)
        for nm_ in ("LATENTS de son œil", "PIXELS bruts (contrôle)"):
            print(f"   {nm_} : " + " | ".join(f"objet {kk} du quart vu : {np.mean([r_[0] for r_ in res[(nm_, kk)]]):.1f} px (dire le milieu : {np.mean([r_[1] for r_ in res[(nm_, kk)]]):.1f})" for kk in ("dedans", "à 0–8 px", "LOIN (≥ 8 px)")), flush=True)
        return
    # ---------- 1b SENS DU CORPS : lecteurs de la main dans le BRAS (proprioception) et du CONTACT dans le TOUCHER (instruments, latents de l'œil-cible)
    ia, ic = nv + 2 * T, nv + T                                          # premier indice du bras / du toucher
    rb = rt = None
    if a.hand_sense == "bras" or a.senses:
        assert a.read_level == "top", "audit des sens : --read_level top"
        Zs_ = []
        with torch.no_grad():
            for i in range(0, n, 50):
                tok, _ = to_tok0({k: x[i:i + 50] for k, x in b.items()}, st, v, P_, dev); ix = torch.arange(nv + 3 * T, device=dev).expand(len(tok), -1)
                Zs_.append(LN(tgt(tok, ix))[:, nv:].half().cpu())
        Zs_ = torch.cat(Zs_); Zaud, Ztch, Zarm = Zs_[:, :T].float(), Zs_[:, T:2 * T].float(), Zs_[:, 2 * T:].float()   # (n, T, d) ouïe, toucher, bras
        Yh_ = torch.from_numpy(w["HAND"][keep]).float(); Yc_ = torch.from_numpy((np.abs(w["TOUCH"][keep]).sum(-1) > 0).astype(np.float32))
        def fit(Zx, Yx, nout, bce=False, steps=3000):
            torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.GELU(), torch.nn.Linear(128, nout)).to(dev)
            mu_, sd_ = (torch.zeros(nout), torch.ones(nout)) if bce else (Yx.mean(0), Yx.std(0) + 1e-6)
            o_ = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
            for _ in range(steps):
                bi = torch.randint(0, len(Zx), (512,)); out = net(Zx[bi].to(dev)); yy = ((Yx[bi] - mu_) / sd_).to(dev)
                l = F.binary_cross_entropy_with_logits(out, yy) if bce else F.mse_loss(out, yy); o_.zero_grad(); l.backward(); o_.step()
            net.eval(); mu_, sd_ = mu_.to(dev), sd_.to(dev)
            return (lambda z: torch.sigmoid(net(z.float()))) if bce else (lambda z: net(z.float()) * sd_ + mu_)
        rb = fit(Zarm[:ntr].flatten(0, 1), Yh_[:ntr].flatten(0, 1).reshape(-1, 2), 2)
        rt = fit(Ztch[:ntr].flatten(0, 1), Yc_[:ntr].flatten(0, 1)[:, None], 1, bce=True)
        # OUÏE : ce qu'on ENTEND — un choc (contact), l'objet qui GLISSE (frottement), la vitesse de SA main (froissement)
        Po_ = torch.from_numpy(w["POS"][keep, :, 0]).float(); dP = torch.cat([torch.zeros_like(Po_[:, :1, 0]), (Po_[:, 1:] - Po_[:, :-1]).norm(dim=-1)], 1)
        Ym_ = (dP * 32 > 0.3).float(); Ys_ = torch.cat([torch.zeros_like(Yh_[:, :1, 0]), (Yh_[:, 1:] - Yh_[:, :-1]).norm(dim=-1)], 1) * 32
        ra_c = fit(Zaud[:ntr].flatten(0, 1), Yc_[:ntr].flatten(0, 1)[:, None], 1, bce=True)
        ra_m = fit(Zaud[:ntr].flatten(0, 1), Ym_[:ntr].flatten(0, 1)[:, None], 1, bce=True)
        ra_s = fit(Zaud[:ntr].flatten(0, 1), Ys_[:ntr].flatten(0, 1)[:, None], 1)
        with torch.no_grad():
            eb = (rb(Zarm[ntr:].flatten(0, 1).to(dev)).cpu() - Yh_[ntr:].flatten(0, 1)).norm(dim=-1) * 32
            pc = rt(Ztch[ntr:].flatten(0, 1).to(dev)).cpu()[:, 0]; yc = Yc_[ntr:].flatten(0, 1)
        acc = lambda p_, y_: float(((p_ > 0.5).float() == y_).float().mean())
        def auc(p_, y_):
            p_, y_ = p_.flatten(), y_.flatten(); pos, neg = p_[y_ > 0.5], p_[y_ < 0.5]
            if len(pos) == 0 or len(neg) == 0: return float("nan")
            if len(pos) * len(neg) > 4e7: pos, neg = pos[torch.randperm(len(pos))[:4000]], neg[torch.randperm(len(neg))[:10000]]
            return float((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean())
        r2 = lambda p_, y_: float(1 - ((p_.flatten() - y_.flatten()) ** 2).mean() / y_.flatten().var().clamp_min(1e-9))
        with torch.no_grad():
            za_ = Zaud[ntr:].flatten(0, 1).to(dev)
            print(f"1b OUÏE (lecteurs, vraies images) : choc/contact AUC {auc(ra_c(za_).cpu(), Yc_[ntr:]):.2f} | objet qui GLISSE AUC {auc(ra_m(za_).cpu(), Ym_[ntr:]):.2f} "
                  f"(objet en mouvement dans {float(Ym_.mean()):.0%} des images) | vitesse de SA main R² {r2(ra_s(za_).cpu(), Ys_[ntr:]):+.2f}", flush=True)
        print(f"1b SENS DU CORPS (lecteurs) : main lue dans le BRAS {eb.mean():.2f} px (dans la VUE {e[:, 1].mean():.2f} px) | contact lu dans le TOUCHER : "
              f"justesse {acc(pc, yc):.0%} (contact dans {float(yc.mean()):.0%} des images)", flush=True)
    dho = (Y[ntr:, :, :2] - Y[ntr:, :, 2:]).flatten(0, 1).norm(dim=-1); eo = e[:, 0]               # B0 : la PERCEPTION de l'objet selon la distance à la main
    bins = [(0, 0.2, "au contact (< 0.2)"), (0.2, 0.35, "proche (0.2–0.35)"), (0.35, 9, "loin (> 0.35)")]
    print("   B0 objet perçu selon la distance main–objet : " + " | ".join(f"{nm} {eo[(dho >= lo) & (dho < hi)].mean():.2f} px (n={int(((dho >= lo) & (dho < hi)).sum())})" for lo, hi, nm in bins), flush=True)
    pd_ = pt.view(-1, 4); bias = ((pd_[:, :2] - Y[ntr:].flatten(0, 1)[:, :2]) * F.normalize(Y[ntr:].flatten(0, 1)[:, 2:] - Y[ntr:].flatten(0, 1)[:, :2], dim=-1)).sum(-1) * 32
    print("   B0 erreur de l'objet perçu PROJETÉE vers la main (+ = tiré vers la main) : " + " | ".join(f"{nm} {bias[(dho >= lo) & (dho < hi)].mean():+.2f} px" for lo, hi, nm in bins), flush=True)
    # ---------- 2 IMAGINATION DÉCODÉE : contexte 0..7, futur 8..15
    te = slice(ntr, n); bt = {k: x[te] for k, x in b.items()}; Yt = Y[te]; cm, tm = fr < h, (fr >= h) & (fr < h + nf) & (md == 0)
    ci0, ti0 = torch.from_numpy(np.where(cm)[0]).to(dev), torch.from_numpy(np.where(tm)[0]).to(dev)
    def imagined(lie, body=None):
        """body (corps/monde seulement) : "vrai" = état du corps prédit avec SES gestes imposé au monde (même si on ment sur la commande) ;
        "faux" = état du corps d'une AUTRE séquence imposé au monde."""
        out = []
        with torch.no_grad():
            for i in range(0, len(bt["X"]), 50):
                tok, cmd = to_tok0({k: x[i:i + 50] for k, x in bt.items()}, st, v, P_, dev); B = len(tok)
                ci, ti = ci0.expand(B, -1), ti0.expand(B, -1)
                ctx = m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci); kw = {}
                if body is not None:
                    sb = m.pred.body(ctx, ci, cmd)[1]; kw = dict(body_real=sb if body == "vrai" else sb.roll(1, 0))
                if lie: cmd = cmd.roll(1, 0)
                zp = imagine(ctx, ti, cmd, ci, **kw).float()
                out.append(read(zp.view(B * nf, npf, dR)).view(B, nf, 4).cpu())
        return torch.cat(out)
    with torch.no_grad():
        Zt = Z[te]; true_r = torch.cat([read(Zt[:, h:h + nf].flatten(0, 1)[i:i + 512].to(dev)).cpu() for i in range(0, len(Zt) * nf, 512)]).view(-1, nf, 4)
        copy_r = read(Zt[:, h - 1].to(dev)).cpu()[:, None].expand(-1, nf, -1)
    im_t, im_l = imagined(False), imagined(True); tgt_y = Yt[:, h:h + nf]
    moved = (Yt[:, h + nf - 1, :2] - Yt[:, h - 1, :2]).norm(dim=-1) * 32 > 1.5                   # l'objet a bougé (poussé) entre 7 et 15
    def err(pr, sl, k): return float(((pr - tgt_y)[sl].view(-1, nf, 2, 2).norm(dim=-1)[..., k] * 32).mean())
    print(f"2 IMAGINATION DÉCODÉE (px, frames 8–15 ; {int(moved.sum())} séq. où l'objet est poussé) :")
    for nm, k in (("objet (poussé)", 0), ("main", 1)):
        sl = moved if k == 0 else slice(None)
        print(f"   {nm:>15s} | lecture du vrai futur {err(true_r, sl, k):5.2f} | COPIE {err(copy_r, sl, k):5.2f} | imaginé avec SES gestes {err(im_t, sl, k):5.2f} "
              f"| avec les gestes d'un AUTRE {err(im_l, sl, k):5.2f}", flush=True)
    if a.senses:                                # 2s AUDIT DES SENS : chaque sens IMAGINÉ dépend-il des gestes ?
        def imag_sense(i0, lie, bb=None):
            bb = bt if bb is None else bb; out = []; tq_ = torch.arange(i0 + h, i0 + h + nf, device=dev)
            with torch.no_grad():
                for i in range(0, len(bb["X"]), 50):
                    tok, cmd = to_tok0({k: x[i:i + 50] for k, x in bb.items()}, st, v, P_, dev); B = len(tok); ci = ci0.expand(B, -1)
                    if lie: cmd = cmd.roll(1, 0)
                    out.append(m.pred(m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci), tq_.expand(B, -1), cmd, ci).float().cpu())
            return torch.cat(out)                                         # (n_test, nf, d)
        Yh_t, Yc_t = Yh_[te][:, h:h + nf], Yc_[te][:, h:h + nf]
        with torch.no_grad():
            arm = {k: rb(imag_sense(ia, k).flatten(0, 1).to(dev)).cpu().view(-1, nf, 2) for k in (False, True)}
            arm_true = rb(Zarm[te][:, h:h + nf].flatten(0, 1).to(dev)).cpu().view(-1, nf, 2); arm_copy = rb(Zarm[te][:, h - 1].to(dev)).cpu()[:, None].expand(-1, nf, -1)
            tch = {k: rt(imag_sense(ic, k).flatten(0, 1).to(dev)).cpu().view(-1, nf) for k in (False, True)}
            tch_copy = rt(Ztch[te][:, h - 1].to(dev)).cpu()[:, None].expand(-1, nf, -1)[..., 0]
        pxh = lambda pr: float((pr - Yh_t).norm(dim=-1).mean() * 32)
        with torch.no_grad():
            aud = {k: imag_sense(nv, k).flatten(0, 1).to(dev) for k in (False, True)}; aud_copy = Zaud[te][:, h - 1:h].expand(-1, nf, -1).flatten(0, 1).to(dev)
            Ym_t, Ys_t = Ym_[te][:, h:h + nf], Ys_[te][:, h:h + nf]
            oA = lambda f_, y_: " | ".join(f"{nm} {f_(z_):.2f}" for nm, z_ in (("COPIE", aud_copy), ("imaginé avec SES gestes", aud[False]), ("avec les gestes d'un AUTRE", aud[True])))
        Dr = (Yh_t[:, -1] - Yh_[te][:, h - 1]); Di = (arm[False][:, -1] - Yh_[te][:, h - 1]); okm = Dr.norm(dim=-1) > 0.5 / 32
        cosb = float(F.cosine_similarity(Di[okm], Dr[okm], dim=-1).mean())
        print(f"2s AUDIT DES SENS (frames {h}–{h + nf - 1}, {len(Yh_t)} séq.) :")
        print(f"   MAIN dans le BRAS imaginé | lecture du vrai futur {pxh(arm_true):5.2f} px | COPIE {pxh(arm_copy):5.2f} | imaginé avec SES gestes {pxh(arm[False]):5.2f} "
              f"| avec les gestes d'un AUTRE {pxh(arm[True]):5.2f} | direction du déplacement (fin) cos {cosb:+.2f}", flush=True)
        print(f"   CONTACT dans le TOUCHER imaginé (AUC, 0.5 = hasard ; contact dans {float(Yc_t.mean()):.0%} des images) | COPIE {auc(tch_copy, Yc_t):.2f} "
              f"| imaginé avec SES gestes {auc(tch[False], Yc_t):.2f} | avec les gestes d'un AUTRE {auc(tch[True], Yc_t):.2f}", flush=True)
        with torch.no_grad():
            print(f"   OUÏE imaginée — CHOC (AUC) : " + oA(lambda z_: auc(ra_c(z_).cpu(), Yc_t), None), flush=True)
            print(f"   OUÏE imaginée — objet qui GLISSE (AUC) : " + oA(lambda z_: auc(ra_m(z_).cpu(), Ym_t), None), flush=True)
            print(f"   OUÏE imaginée — vitesse de SA main (R²) : " + oA(lambda z_: r2(ra_s(z_).cpu(), Ys_t), None), flush=True)
        # SONDES NEUVES entraînées sur l'IMAGINÉ (séquences d'entraînement), testées sur l'imaginé d'AUTRES séquences :
        # l'info est-elle dans l'imagination (sonde neuve haute) ou la sonde du réel lit-elle mal l'imaginé (sonde neuve >> sonde du réel) ?
        bb_tr = {k: x[:ntr] for k, x in b.items()}
        with torch.no_grad():
            Ia_tr, It_tr, Ib_tr = (imag_sense(i0_, False, bb_tr).flatten(0, 1) for i0_ in (nv, ic, ia))
            It_te, Ib_te = imag_sense(ic, False).flatten(0, 1).to(dev), imag_sense(ia, False).flatten(0, 1).to(dev)
        sl_ = lambda Y_: Y_[:ntr][:, h:h + nf].flatten(0, 1)
        na_c, na_m = fit(Ia_tr, sl_(Yc_)[:, None], 1, bce=True), fit(Ia_tr, sl_(Ym_)[:, None], 1, bce=True)
        na_s, nt_c = fit(Ia_tr, sl_(Ys_)[:, None], 1), fit(It_tr, sl_(Yc_)[:, None], 1, bce=True)
        nb_h = fit(Ib_tr, sl_(Yh_).reshape(-1, 2), 2)
        with torch.no_grad():
            print(f"   SONDES NEUVES sur l'IMAGINÉ ({ntr} séq. -> {len(Yh_t)} autres) : TOUCHER contact AUC {auc(nt_c(It_te).cpu(), Yc_t):.2f} "
                  f"(sonde du réel {auc(tch[False], Yc_t):.2f}) | OUÏE choc AUC {auc(na_c(aud[False]).cpu(), Yc_t):.2f} (réel {auc(ra_c(aud[False]).cpu(), Yc_t):.2f}) "
                  f"| OUÏE objet qui glisse AUC {auc(na_m(aud[False]).cpu(), Ym_t):.2f} (réel {auc(ra_m(aud[False]).cpu(), Ym_t):.2f}, copie {auc(ra_m(aud_copy).cpu(), Ym_t):.2f}) "
                  f"| OUÏE vitesse main R² {r2(na_s(aud[False]).cpu(), Ys_t):+.2f} | BRAS main {float((nb_h(Ib_te).cpu().view(-1, nf, 2) - Yh_t).norm(dim=-1).mean() * 32):.2f} px "
                  f"(réel {pxh(arm[False]):.2f})", flush=True)
    if cfg.get("split", 0):                     # 2d LE MONDE EST-IL EXTÉRIEUR AU CORPS ? (corps/monde séparés)
        dpx = lambda u, w, k: float(((u - w)[..., 2 * k:2 * k + 2].norm(dim=-1) * 32).mean())
        i_lie_v, i_fake = imagined(True, "vrai"), imagined(False, "faux")
        print(f"2d MONDE EXTÉRIEUR : mentir sur la COMMANDE déplace la main imaginée de {dpx(im_l, im_t, 1):.2f} px, l'objet de {dpx(im_l, im_t, 0):.2f} px ; "
              f"en GARDANT le vrai état du corps : main {dpx(i_lie_v, im_t, 1):.2f} px, objet {dpx(i_lie_v, im_t, 0):.2f} px (attendu ≈ 0) | "
              f"FAUX état du corps : main {dpx(i_fake, im_t, 1):.2f} px, objet {dpx(i_fake, im_t, 0):.2f} px", flush=True)
    if a.obj_diag:                              # 2b QUE FAIT L'IMAGINATION DE L'OBJET ? (positions lues, px ; départ = frame 7 lue)
        cos = lambda u, w: float((F.cosine_similarity(u, w, dim=-1)).mean())
        st0 = copy_r[:, 0]; Tdisp, Idisp = (Yt[:, h + nf - 1] - Yt[:, h - 1]) * 32, (im_t[:, -1] - st0) * 32
        still = (Yt[:, h:h + nf, :2] - Yt[:, h - 1:h, :2]).norm(dim=-1).amax(1) * 32 < 0.3
        print(f"2b L'OBJET DANS L'IMAGINATION (frames 7 -> 15) :")
        print(f"   objet POUSSÉ ({int(moved.sum())}) : déplacement réel {Tdisp[moved, :2].norm(dim=-1).mean():.2f} px | imaginé {Idisp[moved, :2].norm(dim=-1).mean():.2f} px "
              f"| cos(imaginé, réel) {cos(Idisp[moved, :2], Tdisp[moved, :2]):+.2f} | cos(objet imaginé, MAIN réelle) {cos(Idisp[moved, :2], Tdisp[moved, 2:]):+.2f} "
              f"| cos(objet réel, main réelle) {cos(Tdisp[moved, :2], Tdisp[moved, 2:]):+.2f}")
        di, dr = (im_t[:, -1, :2] - im_t[:, -1, 2:]).norm(dim=-1) * 32, (Yt[:, h + nf - 1, :2] - Yt[:, h + nf - 1, 2:]).norm(dim=-1) * 32
        print(f"   distance objet–main à la frame 15 : imaginée {di[moved].mean():.2f} px vs réelle {dr[moved].mean():.2f} px (poussé) ; "
              f"{di[still].mean():.2f} vs {dr[still].mean():.2f} (immobile)")
        print(f"   objet IMMOBILE ({int(still.sum())}) : dérive imaginée {Idisp[still, :2].norm(dim=-1).mean():.2f} px (réelle 0) "
              f"| erreur imaginée {err(im_t, still, 0):.2f} vs copie {err(copy_r, still, 0):.2f}")
        eh = lambda pr: ((pr - tgt_y)[moved].view(-1, nf, 2, 2).norm(dim=-1)[..., 0] * 32).mean(0)
        print("   objet poussé, erreur par horizon 1..8 : imaginé " + " ".join(f"{x:.1f}" for x in eh(im_t)) + " | copie " + " ".join(f"{x:.1f}" for x in eh(copy_r)))
        # 2b-bis PAR TYPE DE POUSSÉE (13 nov. 2026) : quand son imagination déplace-t-elle l'objet ? (positions vraies du monde pour TRIER, lecteur pour mesurer)
        ix_ = keep[ntr:n]; Pp = Yt[..., :2] * 32; Hd = Yt[..., 2:] * 32; tch_ = torch.from_numpy(np.abs(w["TOUCH"][ix_]).sum(-1) > 0)    # (nt, T, 2) px ; (nt, T) contact
        elan = (Pp[:, h - 1] - Pp[:, h - 3]).norm(dim=-1) > 0.5                                     # l'objet bougeait DÉJÀ à la fin du passé vu (élan : facile)
        tf_ = tch_[:, h:h + nf]; has_c = tf_.any(1); fc = torch.where(has_c, tf_.float().argmax(1), 0) + h   # 1er contact dans le futur
        ar_ = torch.arange(len(Pp)); vh_ = Hd[ar_, fc] - Hd[ar_, fc - 1]; uo_ = Pp[ar_, fc - 1] - Hd[ar_, fc - 1]; fr_c = F.cosine_similarity(vh_, uo_, dim=-1)   # geste VERS l'objet ?
        dreal = Tdisp[:, :2].norm(dim=-1); Ldisp = (im_l[:, -1] - st0) * 32; isT = torch.from_numpy(w["SHAPE"][ix_, 0] == 3)
        rest = moved & ~elan & has_c
        def line(nm, sel):
            if int(sel.sum()) < 8: return f"   {nm:>44s} | n={int(sel.sum()):4d} | trop peu"
            ei, ec = (((pr - tgt_y)[sel][:, -1, :2].norm(dim=-1) * 32) for pr in (im_t, copy_r))
            return (f"   {nm:>44s} | n={int(sel.sum()):4d} | réel {dreal[sel].mean():5.2f} px | imaginé {Idisp[sel, :2].norm(dim=-1).mean():5.2f} | gestes d'un AUTRE {Ldisp[sel, :2].norm(dim=-1).mean():5.2f} "
                    f"| cos(imaginé, réel) {cos(Idisp[sel, :2], Tdisp[sel, :2]):+.2f} | erreur finale imaginé {ei.mean():5.2f} vs copie {ec.mean():5.2f} | bat la copie {float((ei < ec).float().mean()):4.0%}")
        print("2b-bis PAR TYPE DE POUSSÉE (frames 7 -> 15 ; « au repos » = objet immobile à la fin du passé vu, contact dans le futur) :")
        for nm, sel in (("tous les objets poussés", moved), ("ÉLAN : l'objet bougeait déjà", moved & elan), ("AU REPOS puis poussé", rest),
                        ("au repos | geste FRANC vers l'objet (cos > 0.8)", rest & (fr_c > 0.8)), ("au repos | geste de biais (0.5–0.8)", rest & (fr_c > 0.5) & (fr_c <= 0.8)),
                        ("au repos | geste RASANT (cos < 0.5)", rest & (fr_c <= 0.5)),
                        ("au repos | petite poussée (< 4 px)", rest & (dreal < 4)), ("au repos | moyenne (4–8 px)", rest & (dreal >= 4) & (dreal < 8)), ("au repos | grande (> 8 px)", rest & (dreal >= 8)),
                        ("au repos | forme T", rest & isT), ("au repos | autres formes", rest & ~isT),
                        ("au repos | contact tôt (1er–3e pas)", rest & (fc <= h + 2)), ("au repos | contact tard (4e–8e pas)", rest & (fc > h + 2)),
                        ("au repos | franc ET grande", rest & (fr_c > 0.8) & (dreal >= 8)), ("objet jamais touché (immobile)", still)):
            print(line(nm, sel), flush=True)
        if a.obj_diag == 2: return                # 2 = s'arrêter ici (pas de lecteur neuf)
        # 2c L'OBJET EST-IL DANS L'IMAGINATION ? lecteur NEUF entraîné sur des latents IMAGINÉS (séquences d'entraînement),
        #    testé sur les imaginés tenus à l'écart : s'il lit bien l'objet -> l'info y est (décalage de distribution du lecteur) ;
        #    sinon -> l'imagination a vraiment perdu l'objet.
        def imag_lat(bb):
            out = []
            with torch.no_grad():
                for i in range(0, len(bb["X"]), 50):
                    tok, cmd = to_tok0({k: x[i:i + 50] for k, x in bb.items()}, st, v, P_, dev); B = len(tok); ci, ti = ci0.expand(B, -1), ti0.expand(B, -1)
                    out.append(imagine(m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci), ti, cmd, ci).float().view(B, nf, npf, dR).half().cpu())
            return torch.cat(out)
        Ztr_i = imag_lat({k: x[:ntr] for k, x in b.items()}).flatten(0, 1); Zte_i = imag_lat(bt).flatten(0, 1)
        Ytr_i, Yte_i = Y[:ntr, h:h + nf].flatten(0, 1), Yt[:, h:h + nf].flatten(0, 1)
        torch.manual_seed(0); r2_ = mk_reader(4, mu, sd); o2 = torch.optim.AdamW(r2_.parameters(), 3e-4, weight_decay=0.05)
        s2 = torch.optim.lr_scheduler.CosineAnnealingLR(o2, a.read_steps)
        for _ in range(a.read_steps):
            bi = torch.randint(0, len(Ztr_i), (256,)); l = F.mse_loss(r2_(Ztr_i[bi].to(dev).float()), ((Ytr_i[bi] - mu.cpu()) / sd.cpu()).to(dev))
            o2.zero_grad(); l.backward(); o2.step(); s2.step()
        r2_.eval()
        with torch.no_grad(): p2 = torch.cat([(r2_(Zte_i[i:i + 512].to(dev).float()) * sd + mu).cpu() for i in range(0, len(Zte_i), 512)]).view(-1, nf, 4)
        print(f"2c lecteur NEUF entraîné sur l'IMAGINATION : objet poussé {err(p2, moved, 0):.2f} px, objet immobile {err(p2, still, 0):.2f} px, "
              f"main {err(p2, slice(None), 1):.2f} px (copie : {err(copy_r, moved, 0):.2f} / {err(copy_r, still, 0):.2f} / {err(copy_r, slice(None), 1):.2f})", flush=True)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        idx = torch.where(moved)[0][:8].numpy(); fig, ax = plt.subplots(2, 4, figsize=(13, 6.8))
        for j, i in enumerate(idx):
            A_ = ax.flat[j]; A_.imshow(bt["X"][i, h + nf - 1].numpy(), extent=(0, 1, 1, 0), alpha=0.45)
            A_.plot(Yt[i, h - 1:h + nf, 0], Yt[i, h - 1:h + nf, 1], "w.-", lw=2, label="objet réel"); A_.plot(im_t[i, :, 0], im_t[i, :, 1], "r.-", label="objet imaginé")
            A_.plot(Yt[i, h - 1:h + nf, 2], Yt[i, h - 1:h + nf, 3], "c.-", label="main réelle"); A_.plot(im_t[i, :, 2], im_t[i, :, 3], "y.--", label="main imaginée")
            A_.plot(*Yt[i, h - 1, :2], "wo", ms=9, mfc="none"); A_.set_xlim(0, 1); A_.set_ylim(1, 0); A_.set_xticks([]); A_.set_yticks([])
        ax.flat[0].legend(fontsize=7, loc="lower left"); fig.suptitle("frames 7 -> 15 : l'objet poussé, réel (blanc) vs imaginé (rouge) ; la main, réelle (cyan) vs imaginée (jaune) ; image = frame 15")
        plt.tight_layout(); plt.savefig(a.obj_diag_fig, dpi=80); print(f"   figure -> {a.obj_diag_fig}  ({time.time() - t0:.0f}s)", flush=True)
        return
    if a.read_on == "imag":                                              # LECTEUR DE L'IMAGINATION : appris sur des latents IMAGINÉS (babillage)
        tq = time.time(); Zi_ = []
        with torch.no_grad():
            for i in range(0, n, 50):
                tok, cmd = to_tok0({k: x[i:i + 50] for k, x in b.items()}, st, v, P_, dev); B = len(tok); ci, ti = ci0.expand(B, -1), ti0.expand(B, -1)
                Zi_.append(imagine(m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci), ti, cmd, ci).float().view(B, nf, npf, dR).half().cpu())
        Zi_ = torch.cat(Zi_); Yi_ = Y[:, h:h + nf]; Zitr, Yitr = Zi_[:ntr].flatten(0, 1), Yi_[:ntr].flatten(0, 1)
        torch.manual_seed(0); ri_ = mk_reader(4, mu, sd); oi = torch.optim.AdamW(ri_.parameters(), 3e-4, weight_decay=0.05); si = torch.optim.lr_scheduler.CosineAnnealingLR(oi, a.read_steps)
        for _ in range(a.read_steps):
            bi = torch.randint(0, len(Zitr), (256,)); l = F.mse_loss(ri_(Zitr[bi].to(dev).float()), ((Yitr[bi] - mu.cpu()) / sd.cpu()).to(dev)); oi.zero_grad(); l.backward(); oi.step(); si.step()
        ri_.eval()
        with torch.no_grad():
            pi_ = torch.cat([(ri_(Zi_[ntr:].flatten(0, 1)[i:i + 512].to(dev).float()) * sd + mu).cpu() for i in range(0, (n - ntr) * nf, 512)])
            pr_ = torch.cat([read(Zi_[ntr:].flatten(0, 1)[i:i + 512].to(dev).float()).cpu() for i in range(0, (n - ntr) * nf, 512)])
        ei = (pi_ - Yi_[ntr:].flatten(0, 1)).view(-1, 2, 2).norm(dim=-1) * 32; er = (pr_ - Yi_[ntr:].flatten(0, 1)).view(-1, 2, 2).norm(dim=-1) * 32
        print(f"LECTEUR DE L'IMAGINATION (étage {a.read_level}, {ntr} séq. d'entraînement, futur {h}..{h + nf - 1}) : main {ei[:, 1].mean():.2f} px, objet {ei[:, 0].mean():.2f} px "
              f"| lecteur du RÉEL sur la même imagination : main {er[:, 1].mean():.2f} px, objet {er[:, 0].mean():.2f} px ({time.time() - tq:.0f}s)", flush=True)
        read = lambda z: ri_(z.float()) * sd + mu                        # l'imagination est lue par SON lecteur ; la perception garde read_now
    judge = None
    if a.judge in (1, 2):                                 # ---------- JUGE APPRIS sur son jeu libre (aux horizons que le planificateur utilisera)
        from av_judge import build_judge
        judge = build_judge(m, teachN, imagine, cfg, st, dev, dR, max(([int(x) for x in a.plan_hs.split(",")] if a.plan_hs else [a.plan_h]) + ([a.plan_h] if a.diag > 0 else [])), mode=a.judge,
                            plan_c=a.plan_c, n=a.judge_n, steps=a.judge_steps, seeds=a.judge_seeds, log=lambda s_: print(s_, flush=True))
    om = None
    if a.objimag:                               # ---------- IMAGINATION PAR OBJET (module sur l'œil gelé)
        from av_objimag import ObjImag
        if a.objimag == "self": assert hasattr(m, "oi"), "--objimag self : bébé v2 (imagination par objet dans le bébé)"; om = m.oi.eval(); cko = dict(it=ck["state"]["it"])   # bébé v2 : elle fait partie du bébé
        else: cko = torch.load(a.objimag, map_location=dev, weights_only=False); om = ObjImag(d, nP, T, **{k_: cko["cfg"].get(k_, 0) for k_ in ("gate", "audio", "senses", "anchor", "blur", "move", "head", "self_hand")}).to(dev); om.load_state_dict(cko["m"]); om.eval()   # toutes ses options de construction (9 déc. 2026 : flou, ancrage, main sentie étaient ignorés ici) ; ⚠ du 9 déc. 19:10 (c79c412) au 11 déc. le chargement des poids était resté DANS ce commentaire : module jamais chargé (poids au hasard) dans tous les essais « imagination » de ces deux jours
        assert a.goal_img and a.read_level == "top", "--objimag : avec --goal_img (but en image) et l'étage du haut"
        print(f"IMAGINATION PAR OBJET : {a.objimag} (pas {cko['it']}) à la place de l'ancienne imagination pour le coût | poids chargés : somme des valeurs absolues {sum(float(q.abs().sum()) for q in om.parameters()):.1f} (fichier : {sum(float(x.float().abs().sum()) for k_, x in cko.get('m', {}).items() if k_ in dict(om.named_parameters())):.1f})", flush=True)
    jd3 = None
    if a.judge in (3, 4):                            # ---------- JUGE QUI LIT L'IMAGINÉ (av_judge3.py, 10 déc. 2026) : appris sur le jeu libre, cible = ce que son œil dirait de la vraie scène
        assert om is not None and a.goal_hand == 2 and a.gh_mode == 1, "--judge 3 : avec --objimag, --goal_hand 2 et --gh_mode 1"
        from av_judge3 import build_judge3, build_judge4
        if a.judge == 4 and not (a.judge_file and os.path.exists(a.judge_file)): jd3 = build_judge4(Push0, tgt, om, cfg, st, dev, n=a.judge_n, steps=a.judge_steps, seeds=a.judge_seeds, file=a.judge_file, log=lambda s_: print(s_, flush=True))   # 4 : appris à COMPARER les suites d'une même scène (monde sans T)
        else: jd3 = build_judge3(tgt, om, cfg, st, dev, n=a.judge_n, steps=a.judge_steps, seeds=a.judge_seeds, file=a.judge_file, log=lambda s_: print(s_, flush=True))
    sens_rd = None
    if a.sens_reader:                           # ---------- ÉTAPE 7 : petit lecteur de ses sens IMAGINÉS, appris sur son jeu libre (cible = son vrai toucher)
        assert om is not None and getattr(om, "senses", 0), "--sens_reader : avec une imagination par objet à TOUS LES SENS (--objimag self, bébé v2)"
        from sklearn.metrics import roc_auc_score
        tq = time.time(); kr = max(([int(x) for x in a.plan_hs.split(",")] if a.plan_hs else [a.plan_h])); FE, YY, NR, MV, DD, T0, JJ = [], [], [], [], [], [], []; rg_ = np.random.default_rng(5)
        wkr = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
        for c0 in range(0, a.sens_reader, 500):
            w = gen_world0(min(500, a.sens_reader - c0), "0e", T, H, seed=4242 + c0 // 500, **wkr); bw = to_torch(to_np([w]))
            hd_ = torch.from_numpy(w["HAND"]).float(); ps_ = torch.from_numpy(w["POS"]).float()                       # (instruments : main, objets)
            for i in range(0, len(hd_), 50):
                bi = {k: x[i:i + 50] for k, x in bw.items()}; t_ = int(rg_.integers(a.plan_c, T - 2)); k_ = min(kr, T - 1 - t_)
                with torch.no_grad():
                    tok, cmd = to_tok0(bi, st, v, P_, dev); B_ = len(tok); zv = LN(tgt(tok[:, :nv], torch.arange(nv, device=dev).expand(B_, -1))).view(B_, T, npf, d)[:, t_]
                    zf = LN(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B_, -1))); sn0 = torch.stack([zf[:, nv + t_], zf[:, ic + t_], zf[:, ia + t_]], 1)
                    SN = om.roll(zv, cmd.float(), tok[:, nv + 2 * T:, :4].float(), tok[:, nv + T:nv + 2 * T, :8].float(), t_, k_, sens=sn0)[3][2]
                FE.append(torch.stack(SN, 1)[:, :, :2].flatten(2).flatten(0, 1).cpu()); YY.append((bi["TOUCH"][:, t_ + 1:t_ + k_ + 1].float().abs().sum(-1) > 1e-6).flatten())
                dd_ = (hd_[i:i + 50, t_, None] - ps_[i:i + 50, t_]).norm(dim=-1).amin(1) * H; NR.append((dd_ < 10)[:, None].expand(-1, k_).flatten())
                DD.append(dd_[:, None].expand(-1, k_).flatten()); T0.append((bi["TOUCH"][:, t_].float().abs().sum(-1) > 1e-6)[:, None].expand(-1, k_).flatten()); JJ.append(torch.arange(1, k_ + 1)[None].expand(len(dd_), -1).flatten())
                MV.append(((ps_[i:i + 50, t_ + 1:t_ + k_ + 1] - ps_[i:i + 50, t_:t_ + k_]).norm(dim=-1).amax(-1) * H > 0.05).flatten())
        FE, YY, NR, MV = torch.cat(FE), torch.cat(YY).float(), torch.cat(NR).numpy(), torch.cat(MV).numpy(); ntr_ = int(0.8 * len(FE)); fm_, fs_ = FE[:ntr_].mean(0).to(dev), FE[:ntr_].std(0).to(dev) + 1e-6
        torch.manual_seed(0); net_ = torch.nn.Sequential(torch.nn.Linear(2 * d, 128), torch.nn.GELU(), torch.nn.Linear(128, 1)).to(dev); op_ = torch.optim.AdamW(net_.parameters(), 1e-3, weight_decay=1e-2)
        Ftr, Ytr_ = FE[:ntr_].to(dev), YY[:ntr_].to(dev); pw_ = ((1 - Ytr_.mean()) / Ytr_.mean().clamp_min(1e-3)).clamp(1, 20)
        for _ in range(a.sens_steps):
            ix_ = torch.randint(0, ntr_, (1024,), device=dev); l_ = F.binary_cross_entropy_with_logits(net_((Ftr[ix_] - fm_) / fs_).squeeze(-1), Ytr_[ix_], pos_weight=pw_); op_.zero_grad(); l_.backward(); op_.step()
        net_.eval(); sens_rd = lambda x: torch.sigmoid(net_((x.float() - fm_) / fs_).squeeze(-1))                     # (…, 2d) ouïe + toucher imaginés -> P(je sens un contact)
        with torch.no_grad(): pe_ = sens_rd(FE[ntr_:].to(dev)).cpu().numpy()
        ye_, ne_, me_ = YY[ntr_:].numpy() > 0, NR[ntr_:], MV[ntr_:]; au_ = lambda y_, q_: roc_auc_score(y_, q_) if 0 < y_.sum() < len(y_) else float("nan")
        print(f"PETIT LECTEUR DE SES SENS IMAGINÉS (jeu libre, {a.sens_reader} séquences, horizons 1..{kr}, cible = son vrai toucher ; contact senti dans {YY.mean():.0%} des pas) — sur des scènes jamais vues : "
              f"« je sentirai un contact » AUC {au_(ye_, pe_):.2f} (main près d'un objet {au_(ye_[ne_], pe_[ne_]):.2f}) | instrument : dit-il aussi « un objet bouge à ce pas » ? AUC {au_(me_, pe_):.2f} "
              f"(main près {au_(me_[ne_], pe_[ne_]):.2f}) | {time.time() - tq:.0f}s", flush=True)
        if a.sens_diag:                         # contact À VENIR : il ne touche rien à t ; par distance (centres) main–objet le plus proche à t et par horizon
            de_, t0e, je_ = torch.cat(DD).numpy()[ntr_:], torch.cat(T0).numpy()[ntr_:], torch.cat(JJ).numpy()[ntr_:]
            print(f"   DIAG — déjà en contact à t ({t0e.mean():.0%} des pas) : AUC {au_(ye_[t0e], pe_[t0e]):.2f} | PAS de contact à t : AUC {au_(ye_[~t0e], pe_[~t0e]):.2f} (contact à venir dans {ye_[~t0e].mean():.0%} des pas)", flush=True)
            print("   DIAG — contact À VENIR (pas de contact à t) : distance main–objet à t (centres, px) | pas | contact à venir | AUC tous horizons | horizon 1–2 | 3–5 | 6+ | P(contact) dite : s'il y aura contact / sinon", flush=True)
            for lo_, hi_ in ((0, 8), (8, 12), (12, 16), (16, 99)):
                q_ = ~t0e & (de_ >= lo_) & (de_ < hi_)
                if q_.sum() < 50: continue
                hz = " | ".join(f"{au_(ye_[q_ & (je_ >= j0) & (je_ <= j1)], pe_[q_ & (je_ >= j0) & (je_ <= j1)]):.2f}" for j0, j1 in ((1, 2), (3, 5), (6, 99)))
                print(f"      {lo_:>2d}–{hi_:<2d} px | {int(q_.sum()):6d} | {ye_[q_].mean():4.0%} | {au_(ye_[q_], pe_[q_]):.2f} | {hz} | {pe_[q_ & ye_].mean() if (q_ & ye_).any() else float('nan'):.2f} / {pe_[q_ & ~ye_].mean():.2f}", flush=True)
    # ---------- 3 & 4 : épisodes
    def imag_cost(env, Hh):
        Hh = min(Hh, T - 1)                                                # PLAN PLUS LONG QUE LA FENÊTRE (--real_wm) : ici Hh = ce qui tient dans la fenêtre ; le plan entier est joué, son œil en voit les T dernières images
        s0 = max(0, env.t + Hh - (T - 1)) if a.slide else 0                # FENÊTRE : ses T dernières images, avec la place pour imaginer Hh images
        t = env.t - s0; b1 = env.batch(s0, nohand=not a.see_hand); tok, cmd0 = to_tok0(b1, st, v, P_, dev); EX = env.X if a.see_hand else env.XN   # ce qu'il VOIT
        ci = torch.from_numpy(np.where(fr <= t)[0]).to(dev)[None]
        tis = torch.stack([torch.from_numpy(np.where((fr == t + hh) & (md == 0))[0]) for hh in range(1, Hh + 1)]).to(dev); ti = tis[-1:]
        vi = torch.from_numpy(np.where((fr <= t) & (md == 0))[0]).to(dev)[None]
        with torch.no_grad():
            ctx = m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci)
            zt = teachN(torch.gather(tok, 1, vi.unsqueeze(-1).expand(-1, -1, tok.size(-1))), vi)[:, -npf:]
            now = read_now(zt)[0]                                            # objet x,y, main x,y PERÇUS maintenant (perception, pas imagination)
            if rb is not None and a.hand_sense == "bras":                  # PROPRIOCEPTION : la main SENTIE maintenant (bras), pas vue
                ai_ = torch.arange(ia, ia + t + 1, device=dev)[None]
                now = now.clone(); now[2:] = rb(LN(tgt(torch.gather(tok, 1, ai_.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ai_))[:, -1])[0]
        tib = torch.arange(ia + t + 1, ia + t + Hh + 1, device=dev)[:, None]      # bras imaginé à t+1 .. t+Hh (une requête par horizon)
        def arm_hand(K, cmd, all_h):              # (K, Hh ou 1, 2) : la main lue dans le BRAS imaginé
            if all_h: return rb(imagine(ctx.expand(K * Hh, -1, -1), tib.repeat(K, 1), cmd.repeat_interleave(Hh, 0), ci.expand(K * Hh, -1))[:, 0]).view(K, Hh, 2)
            return rb(imagine(ctx.expand(K, -1, -1), tib[-1:].expand(K, -1), cmd, ci.expand(K, -1))[:, 0])[:, None]
        gt = torch.from_numpy(env.g).to(dev)
        if a.task in ("toucher", "bouger", "direction"): gt = now[:2]   # où est l'objet MAINTENANT
        phase, sub = 0, None                                             # SOUS-BUTS (le bébé décompose : d'abord la main, ensuite l'objet)
        if a.subgoal and a.task in ("objet", "bouger", "pusht"):
            ob, hd = now[:2], now[2:]
            if a.task == "bouger": phase, sub = (1, ob) if float((hd - ob).norm()) > a.reach else (2, None)
            else:
                dg = gt - ob; u = dg / (dg.norm() + 1e-6); perp = torch.stack([-u[1], u[0]]); behind = ob - u * a.behind; rel = hd - ob
                dbh = float((hd - behind).norm()); env.ph2 = getattr(env, "ph2", False) and dbh < 2.5 * a.sg_tol or dbh <= a.sg_tol   # hystérésis : la perception de l'objet tremble
                if not env.ph2:
                    phase = 1                                            # se placer DERRIÈRE (en contournant si la main est du mauvais côté)
                    if float(rel @ u) > -0.5 * a.behind: s_ = perp if float(rel @ perp) > 0 else -perp; sub = ob + s_ * (a.behind + 0.04) - u * 0.05
                    else: sub = behind
                else: phase = 2
        if a.goal_img:                          # BUT = IMAGE : la suite « le monde saute au but et y reste » encodée par l'œil-cible (comme une cible d'entraînement)
            Xg = EX[s0:s0 + T].copy(); gf = env.frame(env.g, env.Hp, env.g_ang, hand=bool(a.goal_hand)); Xg[t + 1:] = gf   # (sans main par défaut : le but = le monde, pas moi)
            bg = dict(b1); bg["X"] = torch.from_numpy((Xg * 255).round().astype(np.uint8))[None]
            with torch.no_grad():
                tkg, _ = to_tok0(bg, st, v, P_, dev); ixg = torch.arange(nv, device=dev)[None]
                zg_all = teachN(tkg[:, :nv], ixg).view(T, npf, dR)
            dpx = np.abs(gf - (env.XN if a.mask_hand else EX)[env.t]).max(-1).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1)        # où la scène doit changer
            gmask = torch.from_numpy(dpx > 0.15).to(dev)
            if not bool(gmask.any()): gmask = torch.ones(npf, dtype=torch.bool, device=dev)
        za_g = sdir = sref = tdir = tref = None
        if (a.snd_goal or a.snd_diag) and a.goal_img:   # BUT SONORE : une suite voulue (images + son du T qui glisse), entendue par son œil-cible -> latents d'ouïe à t+1 .. t+Hh
            dg_ = env.g - env.P; dn_ = float(np.linalg.norm(dg_)) + 1e-9; da_ = (env.g_ang - env.ang + math.pi) % (2 * math.pi) - math.pi; jj = np.arange(T)
            def heard_seq(Pq, Aq):                # la suite (objet en Pq, tourné de Aq) vue et ENTENDUE par son œil-cible -> ouïe (Hh, d), jetons
                Xs = EX[s0:s0 + T].copy()
                for j in range(t + 1, T): Xs[j] = env.frame(Pq[j], env.Hp, float(Aq[j]), hand=bool(a.goal_hand))
                rs_ = env.rng.bit_generator.state; bs = env.batch(s0, nohand=not a.see_hand, pos=Pq, vfut=a.snd_hand); env.rng.bit_generator.state = rs_   # (le hasard du monde n'est pas consommé)
                bs["X"] = torch.from_numpy((Xs * 255).round().astype(np.uint8))[None]
                with torch.no_grad():
                    tks, _ = to_tok0(bs, st, v, P_, dev); return LN(tgt(tks, torch.arange(tks.size(1), device=dev)[None]))[0, nv + t + 1:nv + t + Hh + 1], tks
            if a.snd_goal in (1, 2):
                if a.snd_goal == 1: fq = np.clip((jj - t) * a.snd_v / dn_, 0, 1)                              # 1 : il glisse d'ici vers le but, puis se tait
                else: fq = 1 - np.clip(t + Hh - jj, 0, 2) * min(a.snd_v, dn_ / 2) / dn_                         # 2 : posé juste avant le but, il y ARRIVE en glissant (3 images)
                Pq = (env.P[None] + fq[:, None] * dg_[None]).astype(np.float32); Aq = env.ang + fq * da_
                if a.snd_goal == 1: Pq[:t + 1] = env.POS[s0:s0 + t + 1]
                za_g, tks = heard_seq(Pq, Aq)
                if a.snd_goal == 2:
                    with torch.no_grad(): zg_all = teachN(tks[:, :nv], torch.arange(nv, device=dev)[None]).view(T, npf, dR)
            if a.snd_goal == 3 or a.snd_diag:     # 3 : la DIRECTION « ça glisse » dans SES latents d'ouïe : la même suite entendue avec l'objet qui glisse − avec l'objet immobile (aucun entraînement)
                u_ = dg_ / dn_ if dn_ > 0.02 else (0.5 - env.P) / (float(np.linalg.norm(0.5 - env.P)) + 1e-9)
                Ps = np.clip(env.P[None] + np.clip(jj - t, 0, None)[:, None] * a.snd_v * u_[None], env.rc, 1 - env.rc).astype(np.float32); Ps[:t + 1] = env.POS[s0:s0 + t + 1]
                Pi = Ps.copy(); Pi[t + 1:] = env.P; A_ = np.full(T, env.ang)
                sref = heard_seq(Pi, A_)[0]; sdir = F.normalize(heard_seq(Ps, A_)[0] - sref, dim=-1)
            if a.snd_diag:                        # TOUCHER : la direction « je sens un contact » dans SES latents de toucher (la même suite sentie avec un contact − sans), moyenne des 4 côtés
                rs_ = env.rng.bit_generator.state; bt_ = env.batch(s0, nohand=not a.see_hand); env.rng.bit_generator.state = rs_; zz = []
                for sd_ in (-1, 0, 1, 2, 3):
                    b2 = dict(bt_); b2["TOUCH"] = bt_["TOUCH"].clone(); b2["TOUCH"][0, t + 1:] = 0
                    if sd_ >= 0: b2["TOUCH"][0, t + 1:, 2 * sd_] = 0.05; b2["TOUCH"][0, t + 1:, 2 * sd_ + 1] = env.m / (1 + env.m)
                    with torch.no_grad(): tk2, _ = to_tok0(b2, st, v, P_, dev); zz.append(LN(tgt(tk2, torch.arange(tk2.size(1), device=dev)[None]))[0, ic + t + 1:ic + t + Hh + 1])
                tref = zz[0]; tdir = F.normalize(torch.stack(zz[1:]).mean(0) - tref, dim=-1)
        tia = torch.arange(nv + t + 1, nv + t + Hh + 1, device=dev)[:, None]       # ouïe imaginée à t+1 .. t+Hh (une requête par horizon)
        fidx = [torch.from_numpy(np.where(fr == t + hh)[0]).to(dev) for hh in range(1, Hh + 1)]   # TOUS les jetons de l'image t+hh (vue d'abord)
        cs_, cm_ = ctx.float().std(-1).mean(), ctx.float().mean(-1).mean()   # échelle des latents de CONTEXTE (l'imaginé est à l'échelle normalisée)
        def chain(K, cmd):                      # --chain : IMAGINER PAS À PAS (idée user) — image t+1 depuis le vrai passé, puis t+2 en repartant de t+1
            cx, cid, out = ctx.expand(K, -1, -1), ci.expand(K, -1), []   # IMAGINÉE (tous les sens), etc. -> [(K, npf, dR) vue à t+1 .. t+Hh]
            for hh in range(1, Hh + 1):
                o = imagine(cx, fidx[hh - 1][None].expand(K, -1), cmd, cid); out.append(o[:, :npf])
                if hh < Hh: cx = torch.cat([cx, (o.float() * cs_ + cm_).to(cx.dtype)], 1); cid = torch.cat([cid, fidx[hh - 1][None].expand(K, -1)], 1)
            return out
        cxy = (torch.stack(torch.meshgrid(torch.arange(nP), torch.arange(nP), indexing="ij"), -1).reshape(npf, 2).flip(-1).float().to(dev) + 0.5) / nP   # centres des cases (x, y)
        ir_c = {}
        def imag_ref():                         # --imag_ref : l'écart de FOND entre ce qu'il imagine et ce qu'il voit, mesuré sur le plan « rester » (il imagine que rien ne bouge / son œil voit la dernière image répétée) -> (1, npf, d)
            if "d" not in ir_c:
                with torch.no_grad():
                    c0_ = cmd0.clone(); c0_[:, t + 1:] = 0; bS = {k_: x_.clone() for k_, x_ in b1.items()}; bS["X"][:, t + 1:] = bS["X"][:, t:t + 1]
                    au_ = LN(tgt(tok, torch.arange(tok.size(1), device=dev)[None]))[:, nv + t] if om.audio else None
                    zs_ = om.roll(zt.float(), c0_, tok[:, nv + 2 * T:, :4], tok[:, nv + T:nv + 2 * T, :8], t, Hh, aud=au_, sens=sens_now(1))[0][-1].float()
                    vr_ = torch.from_numpy(np.where((fr <= t + Hh) & (md == 0))[0]).to(dev)[None]; tS, _ = to_tok0(bS, st, v, P_, dev)
                    ir_c["d"] = zs_ - teachN(torch.gather(tS, 1, vr_.unsqueeze(-1).expand(-1, -1, tS.size(-1))), vr_)[:, -npf:].float()
            return ir_c["d"]
        def gcost(zi, hh, cand=None):           # zi (K, npf, dR) imaginé à t+hh -> écart au but, sur les cases qui doivent changer
            if a.goal_hand == 2 and cand is not None:   # BUT AVEC MA MAIN LÀ OÙ ELLE SERA (10 déc. 2026) : image-but redessinée par plan, la main (sentie par le bras + gestes du plan) suit le trajet du plan -> la main s'annule, reste le T
                K_ = len(zi); cu_ = np.cumsum(cand.cpu().numpy(), 1); h0_ = env.PROP[env.t, :2]; Xg_ = np.repeat(EX[s0:s0 + T][None], K_, 0).copy()
                ov_ = max(0, t + cu_.shape[1] - (T - 1))                       # plan plus long que la fenêtre : la fenêtre du but glisse pareil
                n_ = cu_.shape[1]; cu_ = a.gh_alpha * cu_                        # --gh_alpha : la main du but ne fait qu'une PART du trajet commandé (si son imagination la transporte moins loin)
                if a.gh_arm and rb is not None:                                 # --gh_arm : la main du but là où SON BRAS IMAGINÉ la sent à la fin du plan (trajet droit jusque-là)
                    cm_ = cmd0.expand(K_, -1, -1).clone(); cm_[:, t + 1:] = 0; cm_[:, t + 1:t + 1 + Hh] = cand[:, :Hh] / 0.05
                    with torch.no_grad(): ae_ = arm_hand(K_, cm_, False)[:, 0].float().cpu().numpy()
                    cu_ = (ae_ - h0_)[:, None] * (np.arange(1, n_ + 1)[None, :, None] / n_)
                if getattr(a, "_gh_end", None) is not None: cu_ = (a._gh_end - h0_)[:, None] * (np.arange(1, n_ + 1)[None, :, None] / n_)   # (--where_diag)
                for k_ in range(K_):
                    for i_ in range(T):
                        q_ = i_ + ov_
                        if q_ > t and getattr(a, "_gh_end", None) is not None:   # (--where_diag) le T va PEU À PEU à sa place, comme dans la vraie suite (sinon il saute dès la 1re image et l'œil, qui voit toute la suite, ne reconnaît pas la vraie scène)
                            f_ = min(q_ - t, n_) / n_; Xg_[k_, i_] = env.frame(env.P + f_ * (env.g - env.P), np.clip(h0_ + cu_[k_, min(q_ - t, cu_.shape[1]) - 1], env.Rh, 1 - env.Rh), env.ang + f_ * (env.g_ang - env.ang))
                        elif q_ > t: Xg_[k_, i_] = env.frame(env.g, np.clip(h0_ + cu_[k_, min(q_ - t, cu_.shape[1]) - 1], env.Rh, 1 - env.Rh), env.g_ang)
                        elif ov_: Xg_[k_, i_] = EX[s0 + q_]
                bg_ = {k_: x_.expand(K_, *x_.shape[1:]).clone() for k_, x_ in b1.items()}; bg_["X"] = torch.from_numpy((Xg_ * 255).round().astype(np.uint8))
                vr_ = torch.from_numpy(np.where((fr <= min(t + hh, T - 1)) & (md == 0))[0]).to(dev)[None].expand(K_, -1)
                with torch.no_grad():
                    tg_, _ = to_tok0(bg_, st, v, P_, dev); zga_ = teachN(torch.gather(tg_, 1, vr_.unsqueeze(-1).expand(-1, -1, tg_.size(-1))), vr_)
                if zi.dim() == 4:                 # --gh_mode 2 : TOUTES les cases, à CHAQUE pas du plan (arriver tôt vaut mieux qu'arriver tard ; jeter l'objet hors des cases « à changer » ne paie plus)
                    return ((zi.float() - zga_[:, -zi.size(1) * npf:].reshape(K_, zi.size(1), npf, -1).float()) ** 2).sum(-1).mean((1, 2))
                if a.imag_ref and om is not None and not a.real_wm and zi.dim() == 3: zi = zi.float() - imag_ref()   # imaginé ramené au « grain » du vu (l'écart de fond s'annule)
                if jd3 is not None and not a.real_wm:
                    with torch.no_grad(): return jd3(zi, zga_[:, -npf:])   # JUGE QUI LIT L'IMAGINÉ (la vraie scène, elle, garde l'écart de l'œil)
                e_ = ((zi.float() - zga_[:, -npf:].float()) ** 2).sum(-1); a._cells = e_
                return e_.mean(-1) if a.gh_mode == 1 else e_[:, gmask].mean(-1)
            if judge is not None: return judge(zi, zg_all[t + hh][None].expand(len(zi), -1, -1))   # JUGE APPRIS : gestes qui séparent la scène imaginée du but
            e_ = ((zi.float() - zg_all[t + hh][None]) ** 2).sum(-1)
            if a.thing_cost and om is not None and cand is not None:      # --thing_cost : comparer là où il y a une CHOSE (imaginée ou voulue), pas tout le décor
                pr_ = tok[:, nv + 2 * T + t, :4]; zg_ = zg_all[t + hh][None].float(); zn_ = zt.float() - om.clock[t] + om.clock[t + hh]      # scène actuelle remise à la date de t+hh
                o_g, o_n, o_i = om.things(zg_, pr_), om.things(zn_, pr_), om.things(zi.float(), pr_.expand(len(zi), -1)); e0 = ((zn_ - zg_) ** 2).sum(-1)
                h0_ = torch.from_numpy(env.PROP[env.t, :2].copy() if a.thing_cost == 2 else env.Hp).float().to(dev)[None]   # (2 : main SENTIE par le bras, pas la position du monde)
                hp = (h0_ + cand[:, :hh].sum(1)).clamp(env.Rh, 1 - env.Rh)
                hid = (cxy[None] - hp[:, None]).abs().amax(-1) < 0.5 / nP + 0.85 * env.Rh                               # cases où sera sa main : monde supposé inchangé
                if a.thing_cost == 2:               # 2 : SA MAIN NE PÈSE JAMAIS (10 déc. 2026 : le module voit sa main 7× plus « chose » que le T -> poser la main côté but valait une poussée)
                    now_ = (cxy[None] - h0_[:, None]).abs().amax(-1) < 0.5 / nP + 0.85 * env.Rh
                    w_ = torch.maximum(o_g.expand(len(zi), -1), torch.where(hid | now_, torch.zeros_like(o_i), o_i)); ee = torch.where(hid, e0.expand(len(zi), -1), e_)
                    return (w_ * ee).sum(-1) / w_.sum(-1).clamp_min(1e-6)
                w_ = torch.where(hid, torch.maximum(o_g, o_n).expand(len(zi), -1), torch.maximum(o_g.expand(len(zi), -1), o_i)); ee = torch.where(hid, e0.expand(len(zi), -1), e_)
                return (w_ * ee).sum(-1) / w_.sum(-1).clamp_min(1e-3)
            if a.mask_hand and cand is not None:  # --mask_hand : les cases où sera SA MAIN (bras : main sentie + gestes du plan) ne comptent pas
                hp = (torch.from_numpy(env.Hp).to(dev)[None] + cand[:, :hh].sum(1)).clamp(env.Rh, 1 - env.Rh)
                keep = gmask[None] & ~((cxy[None] - hp[:, None]).abs().amax(-1) < 0.5 / nP + 0.85 * env.Rh)
                if a.mask_hand == 2:              # 2 : SOUS sa main le monde est supposé INCHANGÉ (écart de la scène actuelle) — sinon cacher une case avec sa main efface son erreur
                    e0 = ((zt[0].float() - zg_all[t + hh]) ** 2).sum(-1)[None]; hid = gmask[None] & ~keep
                    return ((e_ * keep).sum(-1) + (e0 * hid).sum(-1)) / gmask.sum().clamp_min(1)
                return (e_ * keep).sum(-1) / keep.sum(-1).clamp_min(1)
            return e_[:, gmask].mean(-1)
        def cost(cand, raw=False):              # cand (K, Hh, 2) gestes bruts -> distance objet–cible IMAGINÉE à t+Hh
            K = len(cand); cmd = cmd0.expand(K, -1, -1).clone(); cmd[:, t + 1:] = 0; cmd[:, t + 1:t + 1 + Hh] = cand[:, :Hh] / 0.05
            if a.real_wm and a.goal_img and phase != 1 and not raw:   # --real_wm : le plan est JOUÉ (copies du monde), son œil voit la vraie scène à t+Hh, son juge la note
                Xk = env.X; env.X = np.zeros(0, np.float32); Xf = []    # (copies légères : les images du passé ne sont pas recopiées)
                try:
                    for cc in cand.cpu().numpy():
                        e2 = copy.deepcopy(env); f_ = []
                        for ac in cc: e2.step(ac, render=False); f_.append(e2.frame(e2.P, e2.Hp))
                        Xf.append(f_)
                finally: env.X = Xk
                bK = {k: x.expand(K, *x.shape[1:]).clone() for k, x in b1.items()}
                Xf = torch.from_numpy((np.array(Xf) * 255).round().astype(np.uint8))
                if Xf.size(1) > Hh: bK["X"] = torch.cat([bK["X"][:, :t + 1], Xf.to(bK["X"].device)], 1)[:, -T:]   # plan plus long que la fenêtre : les T dernières images (passé récent + futur joué), sans trou
                else: bK["X"][:, t + 1:t + 1 + Hh] = Xf
                vr = torch.from_numpy(np.where((fr <= t + Hh) & (md == 0))[0]).to(dev)[None].expand(K, -1)
                with torch.no_grad():
                    tkr, _ = to_tok0(bK, st, v, P_, dev)
                    zr_ = teachN(torch.gather(tkr, 1, vr.unsqueeze(-1).expand(-1, -1, tkr.size(-1))), vr)
                    if a.goal_hand == 2 and a.gh_mode == 2: return gcost(zr_[:, -Hh * npf:].reshape(K, Hh, npf, -1), Hh, cand)
                    return gcost(zr_[:, -npf:], Hh, cand)   # (cand : le MÊME coût qu'avec l'imagination, --thing_cost compris)
            with torch.no_grad():
                if a.cost_all and not raw:                               # coût à CHAQUE pas du plan (arriver tôt, pas « plus tard ») : (K, Hh, 4)
                    r_ = read(imagine(ctx.expand(K * Hh, -1, -1), tis.repeat(K, 1), cmd.repeat_interleave(Hh, 0), ci.expand(K * Hh, -1))).view(K, Hh, 4)
                elif a.chain: r_ = read(chain(K, cmd)[-1])[:, None]
                else: r_ = read(imagine(ctx.expand(K, -1, -1), ti.expand(K, -1), cmd, ci.expand(K, -1)))[:, None]
                if rb is not None and a.hand_sense == "bras": r_ = r_.clone(); r_[..., 2:4] = arm_hand(K, cmd, a.cost_all and not raw)
            if raw: return r_[:, -1]                                     # positions imaginées (objet x,y, main x,y) à t+Hh
            if om is not None and a.goal_img and phase != 1:   # IMAGINATION PAR OBJET : Hh pas d'une image, chacun avec son geste, depuis la dernière image VUE
                with torch.no_grad():
                    au_ = LN(tgt(tok, torch.arange(tok.size(1), device=dev)[None]))[:, nv + t].expand(K, -1) if om.audio else None      # ce qu'il ENTEND maintenant (latent d'ouïe)
                    pl, _, _, (AF, AB, SNp) = om.roll(zt.float().expand(K, -1, -1), cmd, tok[:, nv + 2 * T:, :4].expand(K, -1, -1), tok[:, nv + T:nv + 2 * T, :8].expand(K, -1, -1), t, Hh, aud=au_, sens=sens_now(K))
                    c_ = gcost(torch.stack(pl, 1) if (a.goal_hand == 2 and a.gh_mode == 2 and len(pl) == Hh) else pl[-1], Hh, cand)
                    if a.sound_w > 0 and om.audio:   # ENVIE DE FAIRE DU BRUIT AVEC QUELQUE CHOSE : son imaginé avec la scène − son que ferait son corps seul, sommé sur le plan
                        e_ = torch.stack([(x - y).abs().mean(-1) for x, y in zip(AF, AB)]).sum(0)
                        c_ = (c_ - c_.mean()) / (c_.std() + 1e-6) - a.sound_w * (e_ - e_.mean()) / (e_.std() + 1e-6)
                    if sens_rd is not None:          # ÉTAPE 7 : ses sens imaginés donnent le CHEMIN — part des pas du plan où il sent qu'il touchera quelque chose
                        e_ = sens_rd(torch.stack(SNp, 1)[:, :, :2].flatten(2)).mean(1); cost.sens, cost.img = e_, c_
                        c_ = (c_ - c_.mean()) / (c_.std() + 1e-6) - a.sens_w * (e_ - e_.mean()) / (e_.std() + 0.05)
                    if za_g is not None:             # BUT SONORE : SON ouïe imaginée (le bébé, pas le module) le long du plan, face au son voulu
                        ah = imagine(ctx.expand(K * Hh, -1, -1), tia.repeat(K, 1), cmd.repeat_interleave(Hh, 0), ci.expand(K * Hh, -1))[:, 0].float().view(K, Hh, -1)[..., :d]
                        e_ = ((ah - za_g[None]) ** 2).mean(-1)[:, 0 if a.snd_goal == 1 else Hh - 2:].mean(1)
                        c_ = (c_ - c_.mean()) / (c_.std() + 1e-6) + a.snd_w * (e_ - e_.mean()) / (e_.std() + 1e-6)
                    if a.snd_goal == 3:               # CRITÈRE DE CHEMIN : son ouïe imaginée va-t-elle dans la direction « ça glisse » ? (à côté de l'image-but)
                        e_ = ((heard(cand) - sref[None]) * sdir[None]).sum(-1).mean(1)
                        c_ = (c_ - c_.mean()) / (c_.std() + 1e-6) - a.snd_w * (e_ - e_.mean()) / (e_.std() + 1e-6)
                    return c_
            if a.goal_img and phase != 1:       # (avec --subgoal : d'abord AMENER LA MAIN derrière l'objet — l'image-but ne guide pas une main loin du T)
                with torch.no_grad(): return gcost((chain(K, cmd)[-1] if a.chain else imagine(ctx.expand(K, -1, -1), ti.expand(K, -1), cmd, ci.expand(K, -1))).view(K, npf, dR), Hh, cand)
            if phase == 1: c_ = (r_[..., 2:4] - sub).norm(dim=-1)                              # sous-but : la MAIN au point
            elif a.task == "bouger": c_ = -(r_[..., :2] - gt).norm(dim=-1)                     # imaginer l'objet DÉPLACÉ
            elif a.task == "direction": c_ = -((r_[..., :2] - gt) @ torch.from_numpy(env.u).to(dev))   # …dans la direction demandée
            else: c_ = (r_[..., slice(0, 2) if a.task in ("objet", "pusht") else slice(2, 4)] - gt).norm(dim=-1)   # objet (pousser) ou MAIN (atteindre, toucher)
            return c_.mean(1)
        def traj(plan):                         # plan (Hh, 2) -> positions IMAGINÉES (Hh, 4) à t+1 .. t+Hh (une requête par horizon)
            cmd = cmd0.expand(Hh, -1, -1).clone(); cmd[:, t + 1:] = 0; cmd[:, t + 1:t + 1 + Hh] = plan[None, :Hh] / 0.05
            with torch.no_grad():
                r_ = torch.cat([read(z_) for z_ in chain(1, cmd[:1])]) if a.chain else read(imagine(ctx.expand(Hh, -1, -1), tis, cmd, ci.expand(Hh, -1)))
                if rb is not None and a.hand_sense == "bras": r_ = r_.clone(); r_[:, 2:4] = rb(imagine(ctx.expand(Hh, -1, -1), tib, cmd, ci.expand(Hh, -1))[:, 0])
                return r_
        def sens_now(K):                        # ce qu'il entend, sent et son bras MAINTENANT (latents de son œil-cible) : (K, 3, d)
            if om is None or not getattr(om, "senses", 0): return None
            if "z" not in sn_c:
                with torch.no_grad():
                    if a.sens_past:                 # SENS DU PRÉSENT SUR LE PASSÉ SEUL (28 nov. 2026, av_gest_diag) : l'œil-cible ne reçoit que les jetons ≤ t, pas le futur rempli « immobile »
                        cp = torch.cat([torch.arange((t + 1) * npf), nv + torch.arange(t + 1), ic + torch.arange(t + 1), ia + torch.arange(t + 1)]).to(dev); zp = LN(tgt(tok[:, cp], cp[None]))[0]; q = (t + 1) * npf
                        sn_c["z"] = torch.stack([zp[q + t], zp[q + (t + 1) + t], zp[q + 2 * (t + 1) + t]])
                    else: zf = LN(tgt(tok, torch.arange(tok.size(1), device=dev)[None]))[0]; sn_c["z"] = torch.stack([zf[nv + t], zf[ic + t], zf[ia + t]])
            return sn_c["z"][None].expand(K, -1, -1)
        sn_c = {}
        def heard(cand, i0=nv):                 # SON ouïe imaginée (le bébé) à t+1 .. t+Hh pour chaque plan : (K, Hh, d) ; i0 = ic : son TOUCHER imaginé
            if om is not None and getattr(om, "senses", 0):                 # module à TOUS LES SENS : l'ouïe / le toucher imaginés viennent de la scène imaginée pas à pas
                K = len(cand); cmd = cmd0.expand(K, -1, -1).clone(); cmd[:, t + 1:] = 0; cmd[:, t + 1:t + 1 + Hh] = cand[:, :Hh] / 0.05
                with torch.no_grad():
                    SN = om.roll(zt.float().expand(K, -1, -1), cmd, tok[:, nv + 2 * T:, :4].expand(K, -1, -1), tok[:, nv + T:nv + 2 * T, :8].expand(K, -1, -1), t, Hh, sens=sens_now(K))[3][2]
                return torch.stack(SN, 1)[:, :, 0 if i0 == nv else 1]
            K = len(cand); tia = torch.arange(i0 + t + 1, i0 + t + Hh + 1, device=dev)[:, None]; cmd = cmd0.expand(K, -1, -1).clone(); cmd[:, t + 1:] = 0; cmd[:, t + 1:t + 1 + Hh] = cand[:, :Hh] / 0.05
            with torch.no_grad(): return imagine(ctx.expand(K * Hh, -1, -1), tia.repeat(K, 1), cmd.repeat_interleave(Hh, 0), ci.expand(K * Hh, -1))[:, 0].float().view(K, Hh, -1)[..., :d]
        cost.heard, cost.s0, cost.sdir, cost.sref, cost.tdir, cost.tref = heard, s0, sdir, sref, tdir, tref
        cost.traj, cost.now, cost.phase, cost.sub, cost.gt = traj, now, phase, sub, gt
        return cost
    Kp_ = (a.propose_k or m.goal.kmax) if a.propose else 0
    if a.propose: assert hasattr(m, "goal"), "--propose : bébé entraîné avec --goal_w (tête GESTES MANQUANTS)"; assert a.task in ("objet", "pusht"), "--propose : objet / pusht"
    def propose(env):                                                    # GESTES MANQUANTS : maintenant + image-but Kp plus loin (vus ENSEMBLE) -> Kp gestes bruts
        s0p = max(0, env.t + Kp_ - (T - 1)); tp = env.t - s0p; b1 = env.batch(s0p)
        Xg = env.X[s0p:s0p + T].copy(); Xg[tp + Kp_] = env.frame(env.g, env.Hp, getattr(env, "g_ang", None), hand=not cfg.get("goal_nohand", 1))   # le BUT (objet seul)
        bg = dict(b1); bg["X"] = torch.from_numpy((Xg * 255).round().astype(np.uint8))[None]
        tok, _ = to_tok0(b1, st, v, P_, dev); tkg, _ = to_tok0(bg, st, v, P_, dev)
        with torch.no_grad():
            zn, zg, za = goal_encode(m.enc, tok, tkg, tp, Kp_, nv, npf, T, fr)
            pr = m.goal(zn, zg, za, Kp_)[0, :Kp_].float() * 0.05      # commandes normalisées -> gestes bruts (cmd = geste / 0.05)
        return pr.clamp(-VMAX, VMAX)
    PUSH_ = []; RANK_ = []; WHERE_ = []; WFIG_ = []; CELL_ = []; RANKV = (("main du but là où ses gestes l'emmènent (actuel)", 2, 1.0, 0), ("main du but aux 3/4 du trajet", 2, 0.75, 0), ("main du but à la moitié du trajet", 2, 0.5, 0), ("main du but au quart du trajet", 2, 0.25, 0),
                         ("main du but immobile", 2, 0.0, 0), ("main du but là où son bras imaginé la sent", 2, 1.0, 1), ("but sans main, cases à changer", 0, 1.0, 0))
    def real_cost(env, cand):
        out = []
        for cc in cand.cpu().numpy():
            e2 = copy.deepcopy(env)
            for ac in cc: e2.step(ac, render=False)
            out.append(e2.dist())
        return np.array(out)
    def oracle_real(env, Hh=6, pop=48, iters=3, K=2):
        """ORACLE PUSH-T : le même planificateur (CEM) mais qui essaie ses gestes dans le VRAI monde (copies) = plafond d'un modèle parfait."""
        Hh = min(Hh, env.L - 1 - env.t); rep_ = -(-Hh // K); mu_, sd_ = np.zeros((K, 2)), np.full((K, 2), 0.06); rg = np.random.default_rng(env.t)
        for _ in range(iters):
            seg = np.clip(mu_ + sd_ * rg.normal(size=(pop, K, 2)), -VMAX, VMAX); cand = np.repeat(seg, rep_, 1)[:, :Hh]
            el = seg[np.argsort(real_cost(env, torch.from_numpy(cand)))[:max(4, pop // 8)]]; mu_, sd_ = el.mean(0), el.std(0) + 0.01
        return mu_[0].astype(np.float32)
    has_obj = not a.task.startswith("main")
    def qty(p4, ref):                           # la quantité visée par la tâche (pour le film) : distance au but / déplacement
        if a.task in ("objet", "bol", "pusht"): return float(np.linalg.norm(p4[:2] - ref))
        if a.task in ("bouger", "direction"): return float(np.linalg.norm(p4[:2] - ref))
        return float(np.linalg.norm(p4[2:] - ref))
    def run(ep, policy, rec=None, stats=None, film=None):
        torch.manual_seed(50_000 + ep)          # graine fixe par épisode (9 déc. 2026 : deux lancements identiques différaient de 10 points)
        env = Push0(ep, task=a.task, blocks=bool(a.blocks), damp=wk_.get("damp", 0.0), echo=wk_.get("echo", 0.0), shape_phys=bool(wk_.get("shape_phys", False)), L=EL + (max(a.plan_h, Kp_) if a.slide else 0), obj_scale=a.task_scale or wk_.get("obj_scale", 1.0)); rng = np.random.default_rng(30_000 + ep); d0 = env.dist()
        for _ in range(a.plan_c): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
        lax_now = lambda: float(np.linalg.norm(env.P - env.g)) < 0.06 and env.ang_err() < math.radians(20)   # PUSH-T ancienne règle (laxiste)
        def ok_now():
            if a.task == "pusht": return env.coverage() >= a.cov if a.cov > 0 else lax_now()
            return env.touched if a.task == "toucher" else (env.dist() <= 0 if a.task in ("bouger", "direction") else env.dist() < succ)
        cmax, lax_hit = 0.0, False                                       # PUSH-T : couverture MAX atteinte, ancienne règle atteinte à un moment
        torch.manual_seed(7000 + ep); PL = []                            # tirages du planificateur FIXÉS par épisode (deux lancements = mêmes plans) ; PL : relevé de JEU par geste
        while env.t < min(EL - 1, a.plan_c + a.plan_steps):         # même nombre de gestes quelle que soit T
            if a.task == "pusht": cmax, lax_hit = max(cmax, env.coverage()), lax_hit or lax_now()
            if a.stop_success and ok_now(): break                    # réussi : l'épisode s'arrête (règle du vrai Push-T)
            Hh = a.plan_h if a.slide else min(a.plan_h, T - 1 - env.t)
            if policy == "diag":
                from scipy.stats import spearmanr
                cost = imag_cost(env, Hh); torch.manual_seed(ep); K = 48
                cem = (torch.randn(K, Hh, 2, device=dev) * 0.06).clamp(-VMAX, VMAX)
                an = torch.rand(K, 1, device=dev) * 2 * math.pi; spd = 0.03 + 0.07 * torch.rand(K, 1, device=dev)
                bb = (spd * torch.cat([an.cos(), an.sin()], -1)).unsqueeze(1).expand(K, Hh, 2).contiguous()
                res = {}
                for fam, cand in (("CEM", cem), ("bébé", bb), ("tous", torch.cat([cem, bb]))):
                    ci_, cr_ = cost(cand).cpu().numpy(), real_cost(env, cand)
                    res[fam] = (spearmanr(ci_, cr_).correlation if cr_.std() > 1e-6 else np.nan, cr_[ci_.argmin()], cr_.min(), np.median(cr_), (cr_ < env.dist() - 0.01).mean())
                return res
            if policy == "hasard": act = rng.uniform(-VMAX, VMAX, 2)
            elif policy == "oracle": act = oracle_real(env) if a.task == "pusht" else oracle(env)
            elif a.propose == 2: act = propose(env)[0].cpu().numpy()        # INTUITION seule : le 1er geste proposé, sans imaginer
            elif a.plan_commit > 1 and getattr(env, "_cq", None): act = env._cq.pop(0)   # --plan_commit : il va au bout de ce qu'il a décidé (suite du plan choisi, sans rechercher)
            else:
                cost = imag_cost(env, Hh); K = a.plan_seg if a.plan_seg > 0 else Hh; rep = -(-Hh // K)
                mu_, sd_ = torch.zeros(K, 2, device=dev), torch.full((K, 2), 0.06, device=dev)
                if a.propose == 1:                                   # la recherche PART de la proposition (moyenne par segment), plus resserrée
                    pr_ = propose(env); pr_ = torch.cat([pr_, pr_[-1:].expand(max(0, Hh - len(pr_)), -1)])[:Hh]
                    mu_ = torch.stack([pr_[i * rep:(i + 1) * rep].mean(0) for i in range(K)]); sd_ = torch.full((K, 2), 0.04, device=dev)
                kp_ = getattr(env, "_keep", None) if a.plan_best else None; bc_, bp_ = float("inf"), None   # --plan_best : il garde son meilleur plan d'un geste à l'autre
                if kp_ is not None:
                    kp_ = torch.cat([kp_[1:], kp_[-1:].expand(max(1, Hh - len(kp_) + 1), -1)])[:Hh]; mu_ = torch.stack([kp_[i * rep:(i + 1) * rep].mean(0) for i in range(K)])
                for it_ in range(a.iters):
                    seg = (mu_ + sd_ * torch.randn(a.pop, K, 2, device=dev)).clamp(-VMAX, VMAX)
                    if a.propose == 1 and it_ == 0: seg[0] = mu_                 # la proposition elle-même est jugée
                    cand = seg.repeat_interleave(rep, 1)[:, :Hh]
                    if kp_ is not None and it_ == 0: cand = cand.clone(); cand[0] = kp_; seg[0] = mu_   # la suite de son plan précédent est rejugée telle quelle
                    c_ = cost(cand)
                    if a.plan_best and float(c_.min()) < bc_: bc_ = float(c_.min()); bp_ = cand[c_.argmin()].clone()
                    if a.plan_avg == 2: AC_ = (AC_ if it_ else []) + [cand.clone()]; AV_ = (AV_ if it_ else []) + [c_.float()]
                    if a.reach_diag and it_ == 0 and (env.t - a.plan_c) % 5 == 0:    # PORTÉE : parmi les plans du 1er tirage, combien toucheraient VRAIMENT l'objet ? son coût le voit-il ?
                        tc_ = []
                        Xk = env.X, env.XN; env.X = env.XN = np.zeros(0, np.float32)
                        try:
                            for cc in cand.cpu().numpy():
                                e2 = copy.deepcopy(env)
                                for ac in cc: e2.step(ac, render=False)
                                tc_.append(float(np.linalg.norm(e2.P - env.P)) > 1e-4)
                        finally: env.X, env.XN = Xk
                        tc_ = np.array(tc_); cn = c_.float().cpu().numpy(); gap = (float(np.linalg.norm(env.P - env.Hp)) - env.rc - env.Rh) * H
                        if a.sens_diag and sens_rd is not None and hasattr(cost, "sens"):   # ses sens imaginés / son coût image, plan par plan ; où finit la main (0–3 : coins haut-gauche, haut-droite, bas-gauche, bas-droite ; 4 : ailleurs)
                            he_ = np.clip(env.Hp[None] + cand.cpu().numpy().sum(1), env.Rh, 1 - env.Rh); zx, zy = he_[:, 0], he_[:, 1]
                            zn_ = np.where(((zx < 0.3) | (zx > 0.7)) & ((zy < 0.3) | (zy > 0.7)), (zx > 0.5) + 2 * (zy > 0.5), 4)
                            sens_log.append((np.full(len(tc_), gap), tc_, cost.sens.float().cpu().numpy(), cost.img.float().cpu().numpy(), zn_))
                        reach_log.append((env.t - a.plan_c, gap, tc_.mean(), cn.std(), (cn[tc_].mean() - cn[~tc_].mean()) if tc_.any() and (~tc_).any() else np.nan, cn.mean()))
                    if a.snd_diag and it_ == 0 and (env.t - a.plan_c) % 5 == 0:      # OUÏE IMAGINÉE : chaque plan joué pour de vrai — l'objet glisse-t-il, et qu'entend-il vraiment ?
                        mv_, bs_ = [], []
                        for cc in cand.cpu().numpy():
                            e2 = copy.deepcopy(env)
                            for ac in cc: e2.step(ac)
                            mv_.append(float(np.linalg.norm(e2.P - env.P)) * H); bs_.append(e2.batch(cost.s0, nohand=not a.see_hand))
                        with torch.no_grad():
                            tkr, _ = to_tok0({k: torch.cat([b[k] for b in bs_]) for k in bs_[0]}, st, v, P_, dev); t_ = env.t - cost.s0
                            zr_ = LN(tgt(tkr, torch.arange(tkr.size(1), device=dev)[None].expand(len(tkr), -1))); ar_ = zr_[:, nv + t_ + 1:nv + t_ + Hh + 1]; tr_ = zr_[:, ic + t_ + 1:ic + t_ + Hh + 1]
                        ah_ = cost.heard(cand); th_ = cost.heard(cand, ic)
                        snd_log.append(dict(th=th_.half().cpu().numpy(), tr=tr_.half().cpu().numpy(), t0=cost.heard(torch.zeros_like(cand[:1]), ic).half().cpu().numpy(),
                                            tpj=((th_ - cost.tref[None]) * cost.tdir[None]).sum(-1).cpu().numpy(), tpjr=((tr_ - cost.tref[None]) * cost.tdir[None]).sum(-1).cpu().numpy(), ep=ep, mv=np.array(mv_), ah=ah_.half().cpu().numpy(), pj=((ah_ - cost.sref[None]) * cost.sdir[None]).sum(-1).cpu().numpy(), pjr=((ar_ - cost.sref[None]) * cost.sdir[None]).sum(-1).cpu().numpy(), ar=ar_.half().cpu().numpy(), a0=cost.heard(torch.zeros_like(cand[:1])).half().cpu().numpy(),
                                            cand=cand.cpu().numpy(), rel=(env.P - env.Hp).astype(np.float32), gap=(float(np.linalg.norm(env.P - env.Hp)) - env.rc - env.Rh) * H))
                    el = seg[c_.argsort()[:max(4, a.pop // 8)]]; mu_, sd_ = el.mean(0), el.std(0) + 0.01
                if a.autopsy and (env.t - a.plan_c) % a.autopsy == 0:    # AUTOPSIE (10 déc. 2026) : SON coût pour des plans connus, et leur effet réel (l'oracle = instrument, il ne joue pas)
                    Xk = env.X, env.XN; env.X = env.XN = np.zeros(0, np.float32)
                    if a.rank_diag:                                             # CLASSEMENT (10 déc. 2026) : sur 128 plans au hasard, SON coût imaginé (plusieurs façons de traiter la main) classe-t-il comme le coût VU dans le vrai monde ?
                        from scipy.stats import spearmanr
                        cr0_ = torch.cat([torch.zeros(1, K, 2, device=dev), (0.06 * torch.randn(127, K, 2, device=dev)).clamp(-VMAX, VMAX)]).repeat_interleave(rep, 1)[:, :Hh]
                        sv_ = (a.real_wm, a.goal_hand, a.gh_alpha, a.gh_arm); a.real_wm, a.goal_hand, a.gh_alpha, a.gh_arm = 1, 2, 1.0, 0
                        try:
                            tr_ = cost(cr0_).float().cpu().numpy(); a.real_wm = 0; row_ = []
                            for nm_, gh_, al_, ar_ in RANKV:
                                a.goal_hand, a.gh_alpha, a.gh_arm = gh_, al_, ar_; ci_ = cost(cr0_).float().cpu().numpy(); k_ = int(ci_.argmin())
                                row_.append((spearmanr(ci_, tr_).correlation, float((tr_ < tr_[k_]).mean()), float(tr_[k_] < tr_[0]), float(tr_[k_] / tr_[0])))
                        finally: a.real_wm, a.goal_hand, a.gh_alpha, a.gh_arm = sv_
                        RANK_.append(row_); rk_ = np.nanmean(np.array(RANK_), 0)
                        hv_ = env.P - env.Hp; dn_ = float(np.linalg.norm(hv_)) + 1e-9; rg_ = np.random.default_rng(1000 * ep + env.t)   # PLANS QUI POUSSENT : la main traverse l'endroit du T (angle et vitesse variés)
                        an_ = rg_.normal(0, 0.5, 127); sp_ = np.minimum(VMAX, (dn_ + rg_.uniform(0, 8.0 / H, 127)) / Hh); ca_, sa_ = np.cos(an_), np.sin(an_)
                        dr_ = np.stack([ca_ * hv_[0] - sa_ * hv_[1], sa_ * hv_[0] + ca_ * hv_[1]], 1) / dn_ * sp_[:, None]
                        cp_ = torch.cat([torch.zeros(1, Hh, 2, device=dev), torch.from_numpy(dr_).float().to(dev)[:, None].expand(-1, Hh, -1)]); mv_, dg_, EP_ = [], [], []
                        for cc in cp_.cpu().numpy():
                            e2 = copy.deepcopy(env)
                            for ac in cc: e2.step(ac, render=False)
                            mv_.append(float(np.linalg.norm(e2.P - env.P)) * H); dg_.append(-e2.coverage()); EP_.append((e2.P.copy(), e2.ang, e2.Hp.copy()))   # repère = couverture réelle après le plan (signe : petit = bon)
                        mv_, dg_ = np.array(mv_), np.array(dg_); sl_ = mv_ >= 1.5
                        if a.where_diag:                                        # (sans --judge) OÙ SON IMAGINATION MET-ELLE LE T ?
                            AL_ = np.array([-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]); ks_ = list(rg_.permutation(np.where(sl_)[0])[:10]); kn_ = list(rg_.permutation(np.where(mv_[1:] < 0.2)[0] + 1)[:3])
                            sv_ = (a.real_wm, a.goal_hand, a.gh_mode, a.imag_ref, env.g.copy(), env.g_ang); a.goal_hand, a.gh_mode, a.imag_ref = 2, 1, 0
                            try:
                                for k_ in ks_ + kn_:
                                    psh_ = k_ in ks_; P1_, A1_ = EP_[k_][:2] if psh_ else (env.P + 4.0 / H * dr_[k_ - 1] / (np.linalg.norm(dr_[k_ - 1]) + 1e-9), env.ang); ci_, cr_ = [], []; a._gh_end = EP_[k_][2][None]   # la main des scènes comparées = là où elle finit VRAIMENT (bloquée par le T), pas là où le geste la commande
                                    for al_ in AL_:
                                        env.g = np.clip(env.P + al_ * (P1_ - env.P), env.rc, 1 - env.rc).astype(np.float32); env.g_ang = float(env.ang + al_ * (A1_ - env.ang))
                                        a.real_wm = 0; ci_.append(float(cost(cp_[k_:k_ + 1])[0])); ce_ = a._cells[0].float().cpu().numpy()
                                        if al_ == 0.0: c0_ = ce_
                                        if al_ == 1.0: c1_ = ce_
                                        a.real_wm = 1; cr_.append(float(cost(cp_[k_:k_ + 1])[0]))
                                    if a.where_fig and psh_ and k_ == ks_[0] and mv_[k_] >= 2.5 and len(WFIG_) < 14:   # une image par situation (trajet réel ≥ 2.5 px)
                                        as_ = AL_[int(np.argmin(ci_))]; hp_ = EP_[k_][2]
                                        WFIG_.append((env.frame(env.P, env.Hp), env.frame(P1_, hp_, A1_), env.frame(np.clip(env.P + as_ * (P1_ - env.P), env.rc, 1 - env.rc), hp_, env.ang + as_ * (A1_ - env.ang)), (c0_ - c1_).reshape(nP, nP), as_, mv_[k_]))
                                        from PIL import Image, ImageDraw
                                        Z_ = 5; S_ = Image.new("RGB", (4 * (H * Z_ + 6) + 6, len(WFIG_) * (H * Z_ + 20) + 22), (30, 30, 30)); dw_ = ImageDraw.Draw(S_)
                                        for c_i, tx_ in enumerate(("depart", "VRAI apres %d gestes" % Hh, "vraie scene la + proche de l'IMAGINE", "vert: imagine = vrai / rouge: = pas bouge")): dw_.text((6 + c_i * (H * Z_ + 6), 4), tx_, fill=(255, 255, 255))
                                        for r_i, (x0_, x1_, x2_, dm_, a_s, m_v) in enumerate(WFIG_):
                                            y_ = 22 + r_i * (H * Z_ + 20); g_ = np.repeat((0.35 * x0_.mean(-1, keepdims=True)), 3, -1); mx_ = float(np.abs(dm_).max()) + 1e-9
                                            for cy_ in range(nP):
                                                for cx_ in range(nP):
                                                    w_ = abs(dm_[cy_, cx_]) / mx_
                                                    if w_ > 0.08: g_[cy_ * P_:(cy_ + 1) * P_, cx_ * P_:(cx_ + 1) * P_] = (1 - w_) * g_[cy_ * P_:(cy_ + 1) * P_, cx_ * P_:(cx_ + 1) * P_] + w_ * np.array([0.1, 1.0, 0.1] if dm_[cy_, cx_] > 0 else [1.0, 0.1, 0.1])
                                            for c_i, im_ in enumerate((x0_, x1_, x2_, g_)): S_.paste(Image.fromarray((np.clip(im_, 0, 1) * 255).astype(np.uint8)).resize((H * Z_, H * Z_), Image.NEAREST), (6 + c_i * (H * Z_ + 6), y_))
                                            dw_.text((6, y_ + H * Z_ + 3), "trajet reel %.1f px | l'imagine ressemble a : T a %.0f %% de son vrai trajet" % (m_v, 100 * a_s), fill=(255, 255, 0))
                                        S_.save(a.where_fig)
                                    WHERE_.append((float(psh_), mv_[k_], abs(A1_ - env.ang) * 180 / math.pi, AL_[int(np.argmin(ci_))], AL_[int(np.argmin(cr_))]))
                            finally: a.real_wm, a.goal_hand, a.gh_mode, a.imag_ref, env.g, env.g_ang = sv_; a._gh_end = None
                            W_ = np.array(WHERE_); wp_ = W_[W_[:, 0] > 0]; wn_ = W_[W_[:, 0] == 0]
                            if len(wp_) and len(wn_):
                                ln_ = lambda x_: f"α moyen {x_[:, 3].mean():+.2f} | ≤ 0 (pas bougé ou à l'envers) {float((x_[:, 3] <= 0).mean()):.0%} | 0.25–0.5 {float(((x_[:, 3] > 0) & (x_[:, 3] < 0.75)).mean()):.0%} | ≥ 0.75 {float((x_[:, 3] >= 0.75).mean()):.0%}"
                                print(f"   OÙ SON IMAGINATION MET LE T, horizon {Hh} — {len(wp_)} plans qui poussent (vrai trajet médian {np.median(wp_[:, 1]):.1f} px, rotation médiane {np.median(wp_[:, 2]):.0f}°) : {ln_(wp_)} || contrôle vraie scène : α moyen {wp_[:, 4].mean():+.2f}, = 1 dans {float((wp_[:, 4] == 1).mean()):.0%}", flush=True)
                                for lo_, hi_ in ((1.5, 3), (3, 6), (6, 99)):
                                    b_ = wp_[(wp_[:, 1] >= lo_) & (wp_[:, 1] < hi_)]
                                    if len(b_): print(f"      trajet réel {lo_}–{hi_} px ({len(b_)}) : {ln_(b_)}", flush=True)
                                print(f"      plans qui NE TOUCHENT PAS ({len(wn_)}, faux trajet de 4 px) : α moyen {wn_[:, 3].mean():+.2f} | = 0 dans {float((wn_[:, 3] == 0).mean()):.0%} || contrôle vraie scène : = 0 dans {float((wn_[:, 4] == 0).mean()):.0%}", flush=True)
                        if a.cell_diag and sl_.sum() >= 8:                    # D'OÙ VIENT SON COÛT, CASE PAR CASE ? (positions du monde = instruments)
                            sv_ = (a.real_wm, a.goal_hand, a.gh_mode, a.imag_ref); a.goal_hand, a.gh_mode, a.imag_ref = 2, 1, 0
                            try:
                                a._cells = None; a.real_wm = 0; cost(cp_); Ei_ = a._cells; a._cells = None; a.real_wm = 1; cost(cp_); Er_ = a._cells
                            finally: a.real_wm, a.goal_hand, a.gh_mode, a.imag_ref = sv_
                            if Ei_ is not None and Er_ is not None and len(Ei_) == len(cp_) == len(Er_):
                                Ei_, Er_ = Ei_.float().cpu().numpy(), Er_.float().cpu().numpy(); cx_ = (np.stack(np.meshgrid(np.arange(nP), np.arange(nP), indexing="ij"), -1).reshape(npf, 2)[:, ::-1] + 0.5) / nP; cu_ = np.cumsum(cp_.cpu().numpy(), 1)
                                pool_ = lambda P__, A__: shape_alpha(env.kind, env.sz, A__, P__[0], P__[1], env.xx, env.yy, H).reshape(nP, P_, nP, P_).max((1, 3)).reshape(-1) > 0.05
                                box_ = lambda h__: np.abs(cx_ - h__[None]).max(-1) < 0.5 / nP + 0.85 * env.Rh
                                t0_ = pool_(env.P, env.ang); gl_ = pool_(env.g, env.g_ang); CL_ = np.zeros((len(cp_), npf), np.int64)   # 0 fond, 1 main, 2 T, 3 but seul
                                for k_ in range(len(cp_)):
                                    hm_ = box_(env.Hp) | box_(EP_[k_][2]) | box_(np.clip(env.Hp + cu_[k_, -1], env.Rh, 1 - env.Rh))
                                    for qq_ in range(len(cu_[k_])): hm_ |= box_(np.clip(env.Hp + cu_[k_, qq_], env.Rh, 1 - env.Rh))
                                    tm_ = t0_ | pool_(EP_[k_][0], EP_[k_][1]); CL_[k_, gl_] = 3; CL_[k_, tm_] = 2; CL_[k_, hm_] = 1
                                row_ = []
                                for E_ in (Ei_, Er_):
                                    S_ = np.stack([(E_ * (CL_ == c_)).sum(1) / npf for c_ in range(4)], 1); tot_ = S_.sum(1); vv_ = float(tot_[sl_].var()) + 1e-12
                                    row_ += [float(np.cov(S_[sl_, c_], tot_[sl_])[0, 1] * (sl_.sum() - 1) / sl_.sum() / vv_) for c_ in range(4)]                       # part des différences de coût entre plans (somme = 1)
                                    row_ += [float(S_[sl_, c_].mean() / (tot_[sl_].mean() + 1e-12)) for c_ in range(4)]                                               # part du niveau du coût
                                    row_ += [spearmanr(x_[sl_], dg_[sl_]).correlation for x_ in (tot_, S_[:, 1], S_[:, 2] + S_[:, 3], S_[:, 0], tot_ - S_[:, 1])]     # accord avec la couverture réelle : tout, main seule, T + but, fond, tout sauf la main
                                row_ += [float((CL_[sl_] == c_).mean()) for c_ in range(4)]; CELL_.append(row_); ck_ = np.nanmean(np.array(CELL_, dtype=np.float64), 0)
                                nm_ = ("fond", "sa main", "le T", "le but seul")
                                print(f"   D'OÙ VIENT SON COÛT, CASE PAR CASE (cumul {len(CELL_)} situations, horizon {Hh}, plans qui poussent) — part des cases : " + ", ".join(f"{nm_[c_]} {ck_[26 + c_]:.0%}" for c_ in range(4)), flush=True)
                                for o_, tx_ in ((0, "IMAGINÉ"), (13, "VRAIE SCÈNE (contrôle)")):
                                    print(f"      {tx_} : part des DIFFÉRENCES de coût entre plans : " + ", ".join(f"{nm_[c_]} {ck_[o_ + c_]:+.0%}" for c_ in (1, 2, 3, 0)) + " | part du NIVEAU du coût : " + ", ".join(f"{nm_[c_]} {ck_[o_ + 4 + c_]:.0%}" for c_ in (1, 2, 3, 0))
                                          + f" | accord avec la couverture réelle : coût entier {ck_[o_ + 8]:+.2f}, cases de sa main seules {ck_[o_ + 9]:+.2f}, cases du T et du but seules {ck_[o_ + 10]:+.2f}, fond seul {ck_[o_ + 11]:+.2f}, tout sauf sa main {ck_[o_ + 12]:+.2f}", flush=True)
                        if sl_.sum() >= 8 and float(np.linalg.norm(env.P - env.g)) * H <= 6.0:   # T à 6 px du but au plus (au-delà son coût est presque plat)
                            sv_ = (a.real_wm, a.goal_hand); a.real_wm, a.goal_hand = 1, 2
                            try:
                                tp_ = cost(cp_).float().cpu().numpy(); a.real_wm = 0; ip_ = cost(cp_).float().cpu().numpy(); a.goal_hand = 0; in_ = cost(cp_).float().cpu().numpy()
                            finally: a.real_wm, a.goal_hand = sv_
                            sr_ = lambda x_, y_: spearmanr(x_[sl_], y_[sl_]).correlation
                            PUSH_.append((sl_.sum(), sr_(tp_, dg_), sr_(ip_, tp_), sr_(ip_, dg_), sr_(in_, dg_), float((ip_[sl_] < ip_[0]).mean()), float((tp_[sl_] < tp_[0]).mean()), float((dg_[sl_] < dg_[0]).mean())))
                            pk_ = np.nanmean(np.array(PUSH_), 0)
                            print(f"   PLANS QUI POUSSENT VRAIMENT le T (≥ 1.5 px ; cumul {len(PUSH_)} situations, {pk_[0]:.0f} plans chacune) — T à 6 px du but au plus — accord avec la COUVERTURE réelle après le plan : coût VU dans le vrai monde {pk_[1]:+.2f} | coût IMAGINÉ {pk_[3]:+.2f} | imaginé, but sans main {pk_[4]:+.2f} || imaginé ↔ vu {pk_[2]:+.2f} || poussées jugées meilleures que rester : imaginé {pk_[5]:.0%}, vu {pk_[6]:.0%}, en vrai (couverture) {pk_[7]:.0%}", flush=True)
                        print(f"   CLASSEMENT (cumul sur {len(RANK_)} situations) — accord avec le vrai monde / rang réel du plan qu'il préfère (0 % = le meilleur) / ce plan fait-il mieux que rester / son coût réel ÷ rester :")
                        for (nm_, *_), r_ in zip(RANKV, rk_): print(f"      {nm_:>46s} | accord {r_[0]:+.2f} | rang {r_[1]:4.0%} | mieux que rester {r_[2]:4.0%} | {r_[3]:.2f}", flush=True)
                    try:
                        def play_(pl, more=0):
                            e2 = copy.deepcopy(env); out = []
                            for ac in pl: e2.step(ac, render=False)
                            out.append((e2.coverage(), e2.dist(), float(np.linalg.norm(e2.P - env.P)) * H, float(np.linalg.norm(e2.P - e2.g)) * H))
                            for j in range(more):
                                if e2.t >= e2.L - 1: break
                                e2.step(oracle(e2), render=False)
                                if (j + 1) % Hh == 0: out.append((e2.coverage(), e2.dist(), float(np.linalg.norm(e2.P - env.P)) * H, float(np.linalg.norm(e2.P - e2.g)) * H))
                            return out
                        e2 = copy.deepcopy(env); orc = []
                        for _ in range(Hh): ac = oracle(e2); orc.append(ac); e2.step(ac, render=False)
                        ch_ = mu_.repeat_interleave(rep, 0)[:Hh].cpu().numpy(); u_ = (env.g - env.P) / (np.linalg.norm(env.g - env.P) + 1e-6); hd_ = (env.P - env.Hp) / (np.linalg.norm(env.P - env.Hp) + 1e-6)
                        APL_ = {"rester": np.zeros((Hh, 2), np.float32), "son plan choisi": ch_, "oracle (contourner, pousser)": np.array(orc, np.float32),
                              "main droit sur le T": np.tile(hd_ * 0.03, (Hh, 1)).astype(np.float32), "main qui s'éloigne du T": np.tile(-hd_ * 0.03, (Hh, 1)).astype(np.float32),
                              "main vers le but": np.tile(np.clip((env.g - env.Hp) / Hh, -VMAX, VMAX), (Hh, 1)).astype(np.float32)}
                    finally: env.X, env.XN = Xk
                    cs_ = cost(torch.from_numpy(np.stack(list(APL_.values()))).float().to(dev)).float().cpu().numpy(); c1_ = c_.float().cpu().numpy()
                    print(f"   AUTOPSIE geste {env.t - a.plan_c} | couverture {env.coverage():.0%}, T à {np.linalg.norm(env.P - env.g) * H:.1f} px du but, bord de main à {(np.linalg.norm(env.P - env.Hp) - env.rc - env.Rh) * H:.1f} px du T, main à {np.linalg.norm(env.Hp - env.g) * H:.1f} px du centre du but, côté {'but' if (env.Hp - env.P) @ u_ > 0 else 'opposé au but'} | ses {len(c1_)} derniers plans essayés : coût min {c1_.min():.4f} médiane {np.median(c1_):.4f}", flush=True)
                    Xk = env.X, env.XN; env.X = env.XN = np.zeros(0, np.float32)
                    try:
                        for (k_, pl), cc in zip(APL_.items(), cs_):
                            r_ = play_(pl, 2 * Hh if k_.startswith("oracle") else 0)
                            print(f"      {k_:>30s} | SON coût {cc:.4f} ({cc / cs_[0]:5.2f} × rester) | pour de vrai après {Hh} gestes : couverture {r_[0][0]:.0%}, T déplacé de {r_[0][2]:.1f} px, à {r_[0][3]:.1f} px du but" + ("".join(f" ; après {(i + 1) * Hh} gestes : {x[0]:.0%}, à {x[3]:.1f} px" for i, x in enumerate(r_) if i > 0)), flush=True)
                    finally: env.X, env.XN = Xk
                if a.plan_avg == 1 and a.plan_best: bp_ = mu_.repeat_interleave(rep, 0)[:Hh].clone()   # --plan_avg 1 : le chemin MOYEN des meilleurs plans (idée user : la moyenne gomme le flou des plans longs)
                elif a.plan_avg == 2 and a.plan_best:                                                  # --plan_avg 2 : moyenne de TOUS les plans essayés, pondérée par leur note de fin
                    ca_, cv_ = torch.cat(AC_), torch.cat(AV_); w_ = torch.softmax(-(cv_ - cv_.min()) / (cv_.std() * a.avg_t + 1e-9), 0); bp_ = (w_[:, None, None] * ca_.float()).sum(0).to(ca_.dtype)
                elif a.plan_avg == 3 and a.plan_best and bp_ is not None and K > 1:                    # --plan_avg 3 : chaque PREMIER morceau est noté par la MOYENNE des notes de fin de ses suites (mêmes suites pour tous) — idée user
                    nf_, nm_ = a.avg_f, a.avg_m; bs_ = torch.stack([bp_[i * rep:(i + 1) * rep].mean(0) for i in range(K)])
                    f1_ = (mu_[0] + 0.06 * torch.randn(nf_, 2, device=dev)).clamp(-VMAX, VMAX); f1_[0] = bs_[0]; f1_[1] = mu_[0]; f1_[2] = 0
                    su_ = (mu_[1:] + torch.maximum(sd_[1:], torch.full_like(sd_[1:], 0.04)) * torch.randn(nm_, K - 1, 2, device=dev)).clamp(-VMAX, VMAX); su_[0] = bs_[1:]
                    sg_ = torch.cat([f1_[:, None, None].expand(-1, nm_, -1, -1), su_[None].expand(nf_, -1, -1, -1)], 2).reshape(nf_ * nm_, K, 2)
                    cd_ = sg_.repeat_interleave(rep, 1)[:, :Hh]; cv_ = torch.cat([cost(cd_[i:i + a.pop]).float() for i in range(0, len(cd_), a.pop)]).view(nf_, nm_)
                    fi_ = int(cv_.mean(1).argmin()); bp_ = cd_.view(nf_, nm_, Hh, 2)[fi_, int(cv_[fi_].argmin())].clone()
                act = mu_[0].cpu().numpy()
                if a.plan_best and bp_ is not None and a.plan_commit > 1:
                    nc_ = min(rep if a.plan_avg == 3 else a.plan_commit, len(bp_)); env._cq = [bp_[i].cpu().numpy() for i in range(1, nc_)]
                    act = bp_[0].cpu().numpy(); env._keep = bp_[nc_ - 1:]
                elif a.plan_best and bp_ is not None: act = bp_[0].cpu().numpy(); env._keep = bp_   # il joue le 1er geste du MEILLEUR plan trouvé (pas de la moyenne des meilleurs)
                if rec is not None:                                      # ANIMATION : où le bébé IMAGINE que tout sera à la fin de son plan
                    plan = mu_.repeat_interleave(rep, 0)[:Hh]; gh = cost(plan[None], raw=True)[0].cpu().numpy()
                    imt = cost.traj(plan).cpu().numpy(); e3 = copy.deepcopy(env); ret = []           # le plan : IMAGINÉ pas à pas vs EXÉCUTÉ (copie du monde)
                    for ac in plan.cpu().numpy(): e3.step(ac, render=False); ret.append([float(x) for x in np.concatenate([e3.P, e3.Hp])])
                    rec.append(dict(t=int(env.t), act=[float(x) for x in act], ghost=[float(x) for x in gh], Hh=int(Hh),
                                    now=[float(x) for x in cost.now.cpu().numpy()], imag=imt.round(4).tolist(), real=ret))
                if stats is not None or film is not None:                # le plan ENTIER : imaginé pas à pas vs exécuté pour de vrai (copie du monde)
                    plan = mu_.repeat_interleave(rep, 0)[:Hh]; im = cost.traj(plan).cpu().numpy(); now = cost.now.cpu().numpy()
                    e2 = copy.deepcopy(env); re = []
                    for ac in plan.cpu().numpy(): e2.step(ac, render=False); re.append(np.concatenate([e2.P, e2.Hp]))
                    re = np.array(re, np.float32)
                    if stats is not None:
                        for hh in range(min(Hh, len(im))):
                            mv = float(np.linalg.norm(re[hh, :2] - env.P)) > 0.01
                            stats.append((hh + 1, np.linalg.norm(im[hh, :2] - re[hh, :2]), np.linalg.norm(im[hh, 2:] - re[hh, 2:]),
                                          np.linalg.norm(now[:2] - re[hh, :2]), np.linalg.norm(now[2:] - re[hh, 2:]), mv, cost.phase))
                    if film is not None:
                        ref = cost.gt.cpu().numpy()
                        film.append(dict(t=int(env.t), X=env.X[env.t].copy(), P=env.P.copy(), Hp=env.Hp.copy(), now=now, im=im, re=re, act=np.asarray(act),
                                         phase=cost.phase, sub=None if cost.sub is None else cost.sub.cpu().numpy(), g=ref,
                                         qi=qty(im[-1], ref), qr=qty(re[-1], env.P if a.task in ("bouger", "direction") else ref)))
            P0_, a0_ = env.P.copy(), env.ang; env.step(np.asarray(act, np.float32)); rel_ = env.Hp - env.P
            PL.append((float(np.linalg.norm(env.P - P0_)) > 1e-4 or abs(env.ang - a0_) > 1e-4, (float(np.linalg.norm(rel_)) - env.rc - env.Rh) * H, int(((math.degrees(math.atan2(rel_[1], rel_[0])) + 45) % 360) // 90), env.dist()))
        ok = ok_now()                                                    # PUSH-T : couverture (ou ancienne règle si --cov 0)
        cv = env.coverage() if a.task == "pusht" else np.nan
        if a.task == "pusht": cmax, lax_hit = max(cmax, cv), lax_hit or lax_now()
        if a.gif and ep < a.gif:                                         # (texte SANS accents : la police par défaut de PIL ne les a pas)
            save_gif(env, a.plan_c, f"{a.film_dir}/{a.gif_tag}_{a.task}_{'bebe' if policy == 'MPC' else policy}_ep{ep}.gif",
                     f"{a.task} | {'bebe' if policy == 'MPC' else policy} | ep. {ep} | {'REUSSI' if ok else 'rate'}" + (f" | couv. max {cmax:.0%}" if a.task == "pusht" else ""),
                     cov=a.task == "pusht", max_frames=a.gif_frames)
        if a.stop_success: steps_used.append(env.t - a.plan_c if ok else -1)
        PL = np.array(PL, float) if len(PL) else np.zeros((1, 4)); pu = np.nonzero(PL[:, 0] > 0)[0]; bo = np.split(pu, np.nonzero(np.diff(pu) > 3)[0] + 1) if len(pu) else []   # poussées = suites de gestes où l'objet bouge
        good = np.mean([PL[b_[-1], 3] < PL[max(b_[0] - 1, 0), 3] for b_ in bo]) if bo else np.nan
        return (d0, env.dist(), float(ok), cv, cmax if a.task == "pusht" else np.nan, float(lax_hit),
                float(PL[:, 0].mean()), float(len(bo)), float(len({int(PL[b_[0], 2]) for b_ in bo})), float(np.mean(PL[:, 1] < 3)), good, float(pu.max() if len(pu) else -1))
    steps_used = []                                                     # --stop_success : gestes utilisés par épisode réussi
    snd_log = []                                                        # --snd_diag : un relevé = les plans du 1er tirage (ouïe imaginée, son vraiment entendu, déplacement réel de l'objet)
    sens_log = []                                                       # --sens_diag : (écart, touche vraiment, P(contact) imaginée, coût image, zone où finit la main) par plan
    reach_log = []                                                      # --reach_diag : (geste, écart main–objet px, part des plans qui toucheraient, écart-type du coût, coût touchent − ne touchent pas, coût moyen)
    def cov_line(res):                                                  # PUSH-T : couverture (finale, MAX = mesure de Diffusion Policy), seuils, ancienne règle
        if a.task != "pusht": return
        cf, cm = res[:, 3], res[:, 4]
        print(f"   {'':>10s}   couverture du T-but : finale {cf.mean():.0%} | MAX atteinte {cm.mean():.0%} (médiane {np.median(cm):.0%}) | MAX ≥ 50 % : {np.mean(cm >= 0.5):.0%}, "
              f"≥ 80 % : {np.mean(cm >= 0.8):.0%}, ≥ 95 % : {np.mean(cm >= 0.95):.0%} | ancienne règle (< 0.06 et < 20°) atteinte : {np.mean(res[:, 5]):.0%}", flush=True)
    def play_line(res):                                                 # JEU (critère user du 14 nov. 2026) : joue-t-il avec l'objet, y revient-il, change-t-il de côté ?
        if res.shape[1] < 12 or not has_obj: return
        print(f"   {'':>10s}   JEU avec l'objet : gestes où il le fait bouger {res[:, 6].mean():.1%} | poussées distinctes par épisode {res[:, 7].mean():.1f} | côtés différents d'où il pousse {res[:, 8].mean():.1f} "
              f"(≥ 2 côtés dans {np.mean(res[:, 8] >= 2):.0%} des épisodes) | bord de main à moins de 3 px de l'objet {res[:, 9].mean():.0%} du temps | poussées qui RAPPROCHENT du but {np.nanmean(res[:, 10]):.0%} "
              f"| dernier geste où il le touche (médiane) {int(np.median(res[:, 11]))}", flush=True)
    EL = a.plan_c + a.plan_steps + 1 if a.slide else T                  # durée d'un épisode (fenêtre qui glisse si > T)
    succ = 0.04 if a.task.startswith("main") else 0.06
    near = 3.0 / H                                                       # critère « PRÈS » (bébé de 4–6 mois : arrive près puis corrige) : à moins de 3 px
    if a.instr > 0:                                                      # ---------- MESURE DE L'INSTRUMENT (lecteur) vs IMAGINATION
        tp = time.time(); Hh = a.plan_h; K = 16; fams = ("babillage", "CEM", "extrêmes", "plans"); rows = {f: [] for f in fams}
        nvv = T * npf
        for ep in range(a.instr):
            env = Push0(1000 + ep, task="main"); rng = np.random.default_rng(40_000 + ep)
            for _ in range(a.plan_c + int(rng.integers(0, 4))): env.step(np.clip(rng.normal(0, 0.03, 2), -VMAX, VMAX))
            Hh_ = min(Hh, T - 1 - env.t); cost = imag_cost(env, Hh_); t0 = env.t
            an = torch.rand(K, 1, device=dev) * 2 * math.pi; spd = 0.03 + 0.07 * torch.rand(K, 1, device=dev)
            cands = {"babillage": (spd * torch.cat([an.cos(), an.sin()], -1)).unsqueeze(1).expand(K, Hh_, 2).contiguous(),
                     "CEM": (torch.randn(K, 2, 2, device=dev) * 0.06).clamp(-VMAX, VMAX).repeat_interleave(-(-Hh_ // 2), 1)[:, :Hh_],
                     "extrêmes": (VMAX * torch.sign(torch.randn(K, 2, 2, device=dev))).repeat_interleave(-(-Hh_ // 2), 1)[:, :Hh_]}
            pl = []
            for _ in range(K // 4):                                     # les plans que le PLANIFICATEUR choisit vraiment (CEM complet)
                Kc = a.plan_seg if a.plan_seg > 0 else Hh_; rep = -(-Hh_ // Kc)
                mu_, sd_ = torch.zeros(Kc, 2, device=dev), torch.full((Kc, 2), 0.06, device=dev)
                for _ in range(a.iters):
                    seg = (mu_ + sd_ * torch.randn(a.pop, Kc, 2, device=dev)).clamp(-VMAX, VMAX); cand = seg.repeat_interleave(rep, 1)[:, :Hh_]
                    el = seg[cost(cand).argsort()[:max(4, a.pop // 8)]]; mu_, sd_ = el.mean(0), el.std(0) + 0.01
                pl.append(mu_.repeat_interleave(rep, 0)[:Hh_])
            cands["plans"] = torch.stack(pl)
            for f in fams:
                for plan in cands[f]:
                    with torch.no_grad():
                        b1 = env.batch(); tok, cmd0 = to_tok0(b1, st, v, P_, dev)
                        ci = torch.from_numpy(np.where(fr <= t0)[0]).to(dev)[None]
                        tis = torch.stack([torch.from_numpy(np.where((fr == t0 + hh) & (md == 0))[0]) for hh in range(1, Hh_ + 1)]).to(dev)
                        ctx = m.context(torch.gather(tok, 1, ci.unsqueeze(-1).expand(-1, -1, tok.size(-1))), ci)
                        cmd = cmd0.expand(Hh_, -1, -1).clone(); cmd[:, t0 + 1:] = 0; cmd[:, t0 + 1:t0 + 1 + Hh_] = plan[None] / 0.05
                        zi = imagine(ctx.expand(Hh_, -1, -1), tis, cmd, ci.expand(Hh_, -1)).float()          # (Hh, npf, d) IMAGINÉ
                        e2 = copy.deepcopy(env)
                        for ac in plan.cpu().numpy(): e2.step(ac)
                        tk2, _ = to_tok0(e2.batch(), st, v, P_, dev); ix = torch.arange(nvv, device=dev)[None]
                        zr = teachN(tk2[:, :nvv], ix).view(T, npf, dR)[t0 + 1:t0 + 1 + Hh_]   # VRAIES images
                        ri, rr = read(zi)[:, 2:4].cpu().numpy(), read_now(zr)[:, 2:4].cpu().numpy()
                        if rb is not None and a.hand_sense == "bras":       # la main du BRAS : imaginée vs sentie pour de vrai
                            tib_ = torch.arange(ia + t0 + 1, ia + t0 + Hh_ + 1, device=dev)[:, None]
                            ri = rb(imagine(ctx.expand(Hh_, -1, -1), tib_, cmd, ci.expand(Hh_, -1))[:, 0]).cpu().numpy()
                            rr = rb(LN(tgt(tk2[:, ia:ia + T], torch.arange(ia, ia + T, device=dev)[None]))[0, t0 + 1:t0 + 1 + Hh_]).cpu().numpy()
                    tru = e2.HAND[t0 + 1:t0 + 1 + Hh_]
                    rows[f].append(dict(ep=ep, zi=zi.half().cpu(), zr=zr.half().cpu(), tru=tru.copy(), ri=ri, rr=rr, h0=env.HAND[t0].copy()))
        print(f"MESURE DE L'INSTRUMENT ({a.instr} épisodes « main », {K} gestes par famille, horizon {Hh}) | {time.time() - tp:.0f}s", flush=True)
        print(f"   {'famille':>10s} | {'lecteur sur VRAIES images':>25s} | {'lecteur sur IMAGINATION':>23s} | {'lecteur NEUF sur imagination':>28s} | {'écart latent imag./vrai':>23s} | {'imaginé vs vrai (lecteur)':>25s}")
        for f in fams:
            R_ = rows[f]; tru = np.concatenate([r["tru"] for r in R_]); ri = np.concatenate([r["ri"] for r in R_]); rr = np.concatenate([r["rr"] for r in R_])
            Zi = torch.cat([r["zi"] for r in R_]).float(); Zr = torch.cat([r["zr"] for r in R_]).float(); eps_ = np.concatenate([[r["ep"]] * len(r["tru"]) for r in R_])
            tr_, te_ = eps_ < a.instr // 2, eps_ >= a.instr // 2               # lecteur NEUF : moitié des épisodes pour apprendre, l'autre pour tester
            Y = torch.from_numpy(tru).float(); mu2, sd2 = Y[tr_].mean(0), Y[tr_].std(0) + 1e-6; torch.manual_seed(0)
            r2 = mk_reader(2, mu2, sd2); o2 = torch.optim.AdamW(r2.parameters(), 3e-4, weight_decay=0.05); Ztr, Ytr = Zi[tr_], ((Y[tr_] - mu2) / sd2)
            for _ in range(1500):
                bi = torch.randint(0, len(Ztr), (128,)); l = F.mse_loss(r2(Ztr[bi].to(dev)), Ytr[bi].to(dev)); o2.zero_grad(); l.backward(); o2.step()
            with torch.no_grad(): pn = (r2(Zi[te_].to(dev)).cpu() * sd2 + mu2).numpy()
            px = lambda u, w: float(np.linalg.norm(u - w, axis=-1).mean() * 32)
            dl = float(((Zi - Zr).norm(dim=-1) / Zr.norm(dim=-1).clamp_min(1e-6)).mean())
            print(f"   {f:>10s} | {px(rr, tru):22.2f} px | {px(ri, tru):20.2f} px | {px(pn, tru[te_]):25.2f} px | {dl:20.2f}    | {px(ri, rr):22.2f} px", flush=True)
            cal = []                                                     # CALIBRATION : le déplacement imaginé de la main va-t-il dans le bon sens, de la bonne longueur ?
            for k in (0, len(R_[0]["tru"]) - 1):
                Dr = np.stack([r["tru"][k] - r["h0"] for r in R_]); Di = np.stack([r["ri"][k] - r["h0"] for r in R_]); ok_ = np.linalg.norm(Dr, axis=1) > 0.5 / 32
                cos_ = (Dr * Di).sum(1)[ok_] / (np.linalg.norm(Dr, axis=1)[ok_] * np.linalg.norm(Di, axis=1)[ok_] + 1e-9)
                cal.append(f"h={k + 1} : direction cos {cos_.mean():+.2f}, longueur imaginée/réelle {np.median(np.linalg.norm(Di, axis=1)[ok_] / np.linalg.norm(Dr, axis=1)[ok_]):.2f}")
            print(f"   {'':>10s}   calibration du déplacement de la main : " + " | ".join(cal), flush=True)
        return
    if a.diag > 0:
        tp = time.time(); R = [run(e, "diag") for e in range(a.diag)]
        print(f"3 DIAG (c) {a.diag} situations, 48 gestes par famille, horizon {a.plan_h} : l'imagination classe-t-elle comme la réalité ? ({time.time() - tp:.0f}s)")
        print(f"   {'famille':>7s} | {'corr. rang':>10s} | {'réel du choix':>13s} | {'meilleur réel':>13s} | {'médiane réelle':>14s} | {'gestes qui rapprochent':>22s}")
        for fam in ("CEM", "bébé", "tous"):
            x = np.array([r[fam] for r in R], dtype=np.float64)
            print(f"   {fam:>7s} | {np.nanmean(x[:, 0]):+10.2f} | {x[:, 1].mean():13.3f} | {x[:, 2].mean():13.3f} | {x[:, 3].mean():14.3f} | {x[:, 4].mean():22.0%}", flush=True)
    if a.episodes <= 0: print(f"total {time.time() - t0:.0f}s"); return   # diag seulement
    titre = {"main": "amener SA MAIN sur un point (pièce vide, 0.15–0.35)", "main_loin": "amener SA MAIN sur un point LOINTAIN (0.35–0.6)",
             "toucher": "TOUCHER un objet immobile (départ à 0.25–0.45)", "objet": "pousser l'objet sur une cible à 0.12–0.22",
             "bouger": "FAIRE BOUGER l'objet (≥ 0.05)", "bol": "pousser le BLOC dans le BOL (cible à 0.12–0.22, réussite < 0.06)" + (" — BUT DONNÉ EN IMAGE" if a.goal_img else " — but lu par le lecteur supervisé"), "direction": "le POUSSER dans une direction donnée (≥ 0.05 vers gauche/droite/haut/bas)",
             "pusht": "PUSH-T : amener le T sur une position ET une orientation cibles (réussite : " + (f"COUVERTURE du T-but ≥ {a.cov:.0%}, règle du vrai Push-T)" if a.cov > 0 else "< 0.06 et < 20°, ancienne règle laxiste)") + (" — BUT DONNÉ EN IMAGE" + (", jugé par le JUGE APPRIS sur son jeu" if a.judge else "") if a.goal_img else " — but lu par le lecteur (position seulement !)")}[a.task]
    print(f"4 PLANIFICATION : {titre} ({a.episodes} épisodes, {min(EL - 1, a.plan_c + a.plan_steps) - a.plan_c} gestes{' (ÉPISODE LONG, fenêtre qui glisse)' if a.slide else ''}, CEM {a.pop}×{a.iters}, horizon {a.plan_h}, segments {a.plan_seg})")
    print(f"   {'politique':>10s} | {'distance finale':>15s} | {('contact atteint' if a.task == 'toucher' else 'objet déplacé' if a.task in ('bouger', 'direction') else (f'réussite (≥ {a.cov:.0%} couv.)' if a.task == 'pusht' and a.cov > 0 else 'réussite (< ' + str(succ) + ')')):>17s} | {'progrès moyen':>13s} | {'près (< 3 px)':>13s}")
    for pol in [x for x in a.pols.split(",") if x]:
        steps_used.clear(); tp = time.time(); res = np.array([run(e, pol) for e in range(a.episodes)])
        print(f"   {pol:>10s} | {res[:, 1].mean():15.3f} | {np.mean(res[:, 2]):17.0%} | {np.mean(res[:, 0] - res[:, 1]):+13.3f} | {np.mean(res[:, 1] < near):13.0%}  ({time.time() - tp:.0f}s)", flush=True)
        if a.stop_success and steps_used: su_ = [x for x in steps_used if x >= 0]; print(f"   {'':>10s}   gestes jusqu'à la réussite : " + (f"médiane {int(np.median(su_))}, min {min(su_)}, max {max(su_)} ({len(su_)} réussites)" if su_ else "aucune réussite"), flush=True)
        cov_line(res); play_line(res)
    hs = [int(x) for x in a.plan_hs.split(",")] if a.plan_hs else [a.plan_h]
    sgs = [int(x) for x in a.subgoals.split(",")] if a.subgoals else [a.subgoal]
    cas = [int(x) for x in a.cost_alls.split(",")] if a.cost_alls else [a.cost_all]
    for h_, sg, ca in [(h_, sg, ca) for h_ in hs for sg in sgs for ca in cas]:
        if True:
            a.plan_h, a.subgoal, a.cost_all = h_, sg, ca; nm = ("INTUITION seule" if a.propose == 2 else f"MPC h={h_}" + (" +ss-buts CODÉS" if sg else "") + (" +coût-tous-pas" if ca else "") + (" +proposé" if a.propose == 1 else ""))
            recs = [[] for _ in range(a.dump_n)]; films = [[] for _ in range(a.film)]; S = []
            steps_used.clear(); tp = time.time(); res = np.array([run(e, "MPC", recs[e] if e < a.dump_n else None, S, films[e] if e < a.film else None) for e in range(a.episodes)])
            print(f"   {nm:>10s} | {res[:, 1].mean():15.3f} | {np.mean(res[:, 2]):17.0%} | {np.mean(res[:, 0] - res[:, 1]):+13.3f} | {np.mean(res[:, 1] < near):13.0%}  ({time.time() - tp:.0f}s)", flush=True)
            if a.stop_success and steps_used: su_ = [x for x in steps_used if x >= 0]; print(f"   {'':>10s}   gestes jusqu'à la réussite : " + (f"médiane {int(np.median(su_))}, min {min(su_)}, max {max(su_)} ({len(su_)} réussites)" if su_ else "aucune réussite"), flush=True)
            cov_line(res); play_line(res)
            if a.sens_diag and sens_log:        # ses sens imaginés séparent-ils les plans qui touchent VRAIMENT ? (plans du 1er tirage joués dans des copies du monde)
                from sklearn.metrics import roc_auc_score
                g_, y_, se_, im_, zn_ = (np.concatenate([x[i] for x in sens_log]) for i in range(5)); y_ = y_.astype(bool); au2 = lambda yy, qq: roc_auc_score(yy, qq) if 0 < yy.sum() < len(yy) else float("nan")
                print("      DIAG SENS (Push-T, plans joués pour de vrai) : écart main–objet | plans | touchent | AUC « touchera » : SES SENS imaginés | son coût IMAGE (bas = bon) dit-il que toucher est bon ? | P(contact) dite : touchent / ne touchent pas", flush=True)
                for lo_, hi_, nm_ in ((-99, 1, "< 1 px"), (1, 3, "1–3 px"), (3, 6, "3–6 px"), (6, 10, "6–10 px"), (10, 99, "> 10 px")):
                    q_ = (g_ >= lo_) & (g_ < hi_)
                    if q_.sum() < 64: continue
                    print(f"        {nm_:>8s} | {int(q_.sum()):6d} | {y_[q_].mean():4.0%} | {au2(y_[q_], se_[q_]):.2f} | {au2(y_[q_], -im_[q_]):.2f} | {se_[q_ & y_].mean() if (q_ & y_).any() else float('nan'):.2f} / {se_[q_ & ~y_].mean():.2f}", flush=True)
                print("        P(contact) dite pour les plans qui NE touchent PAS, selon l'endroit où finirait la main : " + " | ".join(f"{nm_} {se_[~y_ & (zn_ == i)].mean():.2f} (n={int((~y_ & (zn_ == i)).sum())})" for i, nm_ in enumerate(("coin haut-gauche", "coin haut-droite", "coin bas-gauche", "coin bas-droite", "ailleurs")) if (~y_ & (zn_ == i)).any()), flush=True)
                print("        son coût IMAGE moyen pour ces mêmes plans : " + " | ".join(f"{nm_} {im_[~y_ & (zn_ == i)].mean():.2f}" for i, nm_ in enumerate(("coin haut-gauche", "coin haut-droite", "coin bas-gauche", "coin bas-droite", "ailleurs")) if (~y_ & (zn_ == i)).any()), flush=True)
            if a.reach_diag and reach_log:      # PORTÉE : le coût reçoit-il un signal de l'objet quand la main est loin ?
                RL = np.array(reach_log, float); reach_log.clear()
                print(f"      PORTÉE ({len(RL)} relevés, horizon {h_}, {a.pop} plans du 1er tirage joués pour de vrai) — écart = distance entre le bord de sa main et celui de l'objet", flush=True)
                print("        écart main–objet | relevés | plans qui TOUCHERAIENT l'objet | relevés où AUCUN plan ne le touche | écart-type de SON coût entre les plans | son coût : plans qui touchent − les autres")
                for lo, hi in ((-9, 1), (1, 3), (3, 6), (6, 10), (10, 99)):
                    r_ = RL[(RL[:, 1] >= lo) & (RL[:, 1] < hi)]
                    if len(r_): print(f"        {('< 1 px (contact)' if hi == 1 else f'{lo}–{hi} px' if hi < 99 else '> 10 px'):>16s} | {len(r_):7d} | {r_[:, 2].mean():30.0%} | {np.mean(r_[:, 2] == 0):33.0%} | {r_[:, 3].mean():38.4f} | {np.nanmean(r_[:, 4]):+.4f}", flush=True)
                print("        selon le moment : " + " | ".join(f"gestes {lo}–{hi} : écart {RL[(RL[:, 0] >= lo) & (RL[:, 0] < hi), 1].mean():.1f} px, plans qui toucheraient {RL[(RL[:, 0] >= lo) & (RL[:, 0] < hi), 2].mean():.0%}"
                                                         for lo, hi in ((0, 10), (10, 40), (40, 100), (100, 300)) if ((RL[:, 0] >= lo) & (RL[:, 0] < hi)).any()), flush=True)
            if a.snd_diag and snd_log:
                snd_report(snd_log, h_, lambda s_: print(s_, flush=True)); snd_report(snd_log, h_, lambda s_: print(s_, flush=True), ks=("th", "tr", "t0", "tpj", "tpjr"), nom="TOUCHER"); snd_log.clear()
            S = np.array(S, dtype=np.float64)                             # (h, err objet, err main, copie objet, copie main, l'objet bouge, phase)
            if S.ndim < 2 or not len(S): continue                         # --propose 2 : rien d'imaginé, pas de dérive à mesurer
            print(f"      DÉRIVE de l'imagination (plan entier exécuté pour de vrai, px) : h | objet qui BOUGE imaginé / copie (n) "
                  f"| objet IMMOBILE imaginé / copie | main imaginée / copie")
            for hh in sorted(set(S[:, 0].astype(int))):
                r = S[S[:, 0] == hh]; mv = r[:, 5] > 0; f_ = lambda x: f"{x.mean() * 32:5.1f}" if len(x) else "  —  "
                print(f"      {hh} | " + (f"{f_(r[mv, 1])} / {f_(r[mv, 3])} ({int(mv.sum()):4d}) | {f_(r[~mv, 1])} / {f_(r[~mv, 3])} | " if has_obj else "")
                      + f"{f_(r[:, 2])} / {f_(r[:, 4])}", flush=True)
            if a.subgoal: print(f"      gestes en phase « main au sous-but » {np.mean(S[S[:, 0] == 1, 6] == 1):.0%}, « pousser » {np.mean(S[S[:, 0] == 1, 6] == 2):.0%}")
            if a.dump_n > 0:
                import json; print("DUMP_JSON " + json.dumps(dict(task=a.task, plan_c=a.plan_c, h=h_, subgoal=sg, cost_all=ca, episodes=[dict(ep=e, steps=r_) for e, r_ in enumerate(recs)])))
            if a.film > 0:
                import pickle; out = f"{a.film_dir}/film_{a.task}_h{h_}{'_ss' if sg else ''}{'_ca' if ca else ''}"
                pickle.dump(dict(films=films, has_obj=has_obj, res=res[:a.film]), open(out + ".pkl", "wb"))
                for i, fl in enumerate(films):
                    film_fig([fl], f"{out}_ep{i}.png", f"{titre} — {nm} — épisode {i} : {'RÉUSSI' if res[i, 2] else 'raté'} (distance finale {res[i, 1]:.2f})", has_obj,
                             {"objet": "objet→cible", "pusht": "T→cible", "bouger": "déplacement objet", "direction": "déplacement objet"}.get(a.task, "main→but"))
                print(f"      films -> {out}_ep*.png", flush=True)
    print(f"total {time.time() - t0:.0f}s")

def save_gif(env, t0, path, label, scale=4, max_frames=160, cov=False):
    """GIF animé d'un épisode : à gauche les images vécues (t0 .. env.t), à droite le BUT (objet seul) ; texte = politique, résultat, geste
    (+ couverture du T-but à chaque image si cov) ; le but est aussi dessiné EN POINTILLÉS VERTS sur l'image vécue."""
    from PIL import Image, ImageDraw
    up = lambda x: Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((x.shape[1] * scale, x.shape[0] * scale), Image.NEAREST)
    goal = up(env.frame(env.g, env.Hp, getattr(env, "g_ang", None), hand=False)); W, Hh_ = goal.size
    dash = None                                                          # le BUT EN POINTILLÉS sur l'image vécue (demande user) : contour de l'objet à sa place voulue
    if env.task in ("pusht", "objet", "bol"):
        X, Y = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(Hh_) + 0.5) / Hh_)
        sd_ = shape_sdf(env.kind, env.sz, env.g_ang, env.g[0], env.g[1], X, Y); px_ = 1.0 / W
        edge = np.abs(sd_) < 1.2 * px_                                    # contour épais de ~2–3 px (image agrandie)
        dash = edge & ((np.arange(W)[None] // 6 + np.arange(Hh_)[:, None] // 6) % 2 == 0)   # damier de 6 px : pointillés dans toutes les directions
    ts = list(range(t0, env.t + 1)); k = max(1, -(-len(ts) // max_frames)); ts = ts[::k] + ([env.t] if ts[::k][-1] != env.t else [])
    frames = []
    for t in ts:
        im = Image.new("RGB", (2 * W + 6, Hh_ + 30), (20, 20, 20)); fr_ = up(env.X[t])
        if dash is not None: a_ = np.array(fr_); a_[dash] = (80, 255, 120); fr_ = Image.fromarray(a_)
        im.paste(fr_, (0, 30)); im.paste(goal, (W + 6, 30))
        d = ImageDraw.Draw(im); d.text((3, 2), label, fill=(255, 255, 255)); d.text((3, 15), f"geste {t - t0}" + (f" | couv. {env.coverage(env.POS[t], env.ANG[t]):.0%}" if cov else "") + "   |   but ->", fill=(200, 200, 200))
        frames.append(im)
    frames += [frames[-1]] * 8                                           # pause sur la fin
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0)

def film_fig(films, path, title, has_obj, qlab="fin du plan"):
    """une case par geste planifié : image vue AVANT le geste ; pointillés = le plan IMAGINÉ (rouge objet, jaune main),
    traits pleins = le MÊME plan exécuté pour de vrai (orange objet, cyan main) ; flèche blanche = le geste joué ;
    croix verte = but, x magenta = sous-but. Titre : quantité visée imaginée vs réelle à la fin du plan."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    wrap = 6; nc = max(len(f) for f in films); rows_per = -(-nc // wrap); ne = len(films) * rows_per
    fig, ax = plt.subplots(ne, wrap, figsize=(2.6 * wrap, 2.85 * ne + 0.7), squeeze=False)
    for i, fl in enumerate(films):
        for j in range(rows_per * wrap):
            A_ = ax[i * rows_per + j // wrap, j % wrap]; A_.set_xticks([]); A_.set_yticks([])
            if j >= len(fl): A_.axis("off"); continue
            s = fl[j]; A_.imshow(s["X"], extent=(0, 1, 1, 0), interpolation="nearest"); im, re = s["im"], s["re"]
            if has_obj:
                A_.plot(np.r_[s["P"][0], re[:, 0]], np.r_[s["P"][1], re[:, 1]], "-", c="orange", lw=1.3)
                A_.plot(np.r_[s["now"][0], im[:, 0]], np.r_[s["now"][1], im[:, 1]], ":", c="red", lw=1.6, marker=".", ms=3)
            A_.plot(np.r_[s["Hp"][0], re[:, 2]], np.r_[s["Hp"][1], re[:, 3]], "-", c="cyan", lw=1.1)
            A_.plot(np.r_[s["now"][2], im[:, 2]], np.r_[s["now"][3], im[:, 3]], ":", c="yellow", lw=1.6, marker=".", ms=3)
            A_.arrow(s["Hp"][0], s["Hp"][1], 1.5 * s["act"][0], 1.5 * s["act"][1], color="w", width=0.008, head_width=0.04, length_includes_head=True)
            A_.plot(*s["g"], "+", c="lime", ms=9, mew=2)
            if s["sub"] is not None: A_.plot(*s["sub"], "x", c="magenta", ms=7, mew=2)
            ph = {0: "", 1: " · main→ss-but", 2: " · pousse"}[s["phase"]]
            A_.set_title(f"t={s['t']}{ph}\n{qlab} : imaginé {s['qi']:.2f} | réel {s['qr']:.2f}", fontsize=8); A_.set_xlim(0, 1); A_.set_ylim(1, 0)
    fig.suptitle(title + "\npointillés = plan IMAGINÉ (rouge objet, jaune main) · plein = même plan RÉEL (orange objet, cyan main) · flèche = geste joué · + but · x sous-but", fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close(fig)

if __name__ == "__main__":
    main()
