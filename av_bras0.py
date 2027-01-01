"""
MONDE « MON BRAS » (25 déc. 2026, décisions user ; conception_bras.md) — le bébé a un VRAI BRAS : visible, articulé, senti, commandé par les ANGLES.
Remplace la main qui flotte d'av_world0 (qui reste intact pour comparer). Même table vue de dessus, mêmes objets (formes, masses, frottement, physique de forme).
  CORPS    : épaule FIXE sous le bas de l'image ; bras (épaule -> coude) ; avant-bras (coude -> main) ; main au bout. Longueurs tirées par film (portée 70–90 %
             de la table, comme avant). Le coude ne plie que d'UN côté (bras droit ou gauche, tiré par film), entre presque tendu et presque replié.
  VOLONTÉ  : CMD = (vitesse de rotation voulue de l'épaule, du coude), bornée pour que la main n'aille pas plus vite qu'avant (vmax). Volonté ≠ mouvement réel aux
             butées et contre un objet qui résiste.
  CONTACTS : TOUT le bras pousse (main, avant-bras, bras). Chaque segment = une file de disques ; chaque disque contre la vraie forme de l'objet (av_shape.contact,
             la même loi que la main d'avant). Un objet lourd (ou coincé contre le bord) FREINE le geste : le bras avance moins que voulu, jamais plus.
  VUE      : bras couleur peau, main blanche au bout (carré qui tourne avec l'avant-bras), par-dessus les objets. La partie hors champ n'est pas vue.
  SENS DU BRAS : PROP = (angle de l'épaule, angle du coude, leurs vitesses RÉELLES), bruités. PLUS de position de la main : il doit la déduire.
  TOUCHER  : 8 zones × (choc, appui) dans le repère du CORPS : main (bout, arrière, côté gauche, côté droit), avant-bras (2 côtés), bras (2 côtés). Rémanence gardée.
  OUÏE     : inchangée (froissement quand la main bouge, chocs, frottements).
  JEU      : LIBRE (idée user) — vitesses d'épaule et de coude tirées au hasard, SANS rapport avec les objets ni avec le toucher : gestes longs (6–16 images) qui
             tournent, rapides (1–3,2 px par image à la main) avec un quart de gestes lents (0,2–1 px) pour le dosage, sans pause. Seule réaction : à une butée
             d'articulation, il change de geste. Objets AU REPOS (ils ne bougent que poussés).
Étiquettes (HAND, ELBOW, Q, POS, PART, ...) = instruments de mesure seulement, jamais montrées au bébé.
  python av_bras0.py       # planche av_bras0.png
"""
import math
import numpy as np
from av_jepa import PAL, NB, SPF, SR, band_matrix, render_audio
from av_world5 import shape_alpha
from av_shape import contact as shape_contact
from av_world0 import SHOULDER, cont_sound, fric_sound, att_out

PEAU = np.array([0.85, 0.6, 0.45], np.float32)
Q1_LIM = (-math.pi + 0.05, -0.05)                      # le bras part de l'épaule vers le haut de l'image
Q2_LIM = (0.15, 2.7)                                   # coude : presque tendu .. presque replié (× côté)
NT = 16                                                # toucher : 8 zones × (choc, appui)


def gen_bras(n, T=16, H=32, seed=0, a_sub=2, hum=0.15, vmax=0.1, nobj=(4, 5), reach=(0.7, 0.9), hand=(0.07, 0.07), echo=0.5, damp=0.5, calm=0.3, lent=0.25,
             glen=(6, 16), p_turn=0.8, turn=0.15, obj_scale=1.0, mobile=False, force_mtype=None, force_tcut=None, mobile_delay=0, mob_size=0.10, within=False, nohand=False, sides=(0.5, 0.25, 0.25), sens=1, tron=4, nmain=4, pilot=None, init=None):
    """mobile : un MOBILE hors de portée relié au geste RÉEL de la main par un ruban invisible (comme l'étape 0c d'av_world0 : relié / autonome / coupé en route).
    sides : parts des films où le bras entre par le BAS, par la GAUCHE, par la DROITE de l'image (décision user du 25 déc. 2026). L'angle de l'épaule est mesuré
    DANS L'IMAGE (bas : autour de −π/2, gauche : autour de 0, droite : autour de −π) : le sens du bras dit donc d'où vient le bras, même les yeux fermés.
    sens=2 (29 déc. 2026, décisions user après av_sens_compte : « les sens ne disent plus OÙ ») : (1) TOUCHER PRÉCIS — 20 zones × (choc, appui) : main (4), puis
    avant-bras et bras découpés chacun en 4 tronçons × 2 côtés ; (2) UN SEUL CORPS — longueurs du bras et taille de la main FIXES, les mêmes dans tous les films et à
    toutes les étapes (reach ignoré, aucun tirage par film ; la main et l'épaisseur du bras suivent le MILIEU de la plage hand de l'étape : vus plus gros au début, sentis pareil) ; (3) SENS DU BRAS sans ambiguïté — PROP a 6 valeurs : les 4 d'avant + où est son corps
    par rapport à ce qu'il regarde (direction centre de l'image -> épaule, constante dans le film). sens=1 = le monde du premier bébé au bras, inchangé.
    within : objets posés À PORTÉE du bras. nohand : rend aussi XNH = l'image SANS son bras ni sa main (examens, image de fin du film à trou).
    MONDE JOUABLE (1er janv. 2027, av_bras_jeu.py) — la MÊME fabrique, pilotée de l'extérieur, aucune physique recopiée : init(C) peut déplacer les objets (C["P"], sur place) et
    rend la pose de départ q ; pilot(t, C) rend la volonté (vitesses d'épaule et de coude) qui mène à l'image t, en voyant tout ce qui a été vécu jusqu'à l'image t − 1 (tableaux de C).
    Sans init ni pilot : rien ne change (mêmes tirages, mêmes films)."""
    rng = np.random.default_rng(seed); K = max(6, int(nobj[1])); yy, xx = (np.mgrid[0:H, 0:H].astype(np.float32) + 0.5) / H
    X = np.zeros((n, T, H, H, 3), np.float32); A = np.zeros((n, T, a_sub * 2, NB), np.float32); nt = 2 * (nmain + 4 * tron) if sens == 2 else NT; TOUCH = np.zeros((n, T, nt), np.float32); PROP = np.zeros((n, T, 6 if sens == 2 else 4), np.float32)
    CMD = np.zeros((n, T, 2), np.float32); HAND = np.zeros((n, T, 2), np.float32); ELBOW = np.zeros((n, T, 2), np.float32); Q = np.zeros((n, T, 2), np.float32); RH = np.zeros(n, np.float32)
    POS = np.full((n, T, K, 2), np.nan, np.float32); ANG = np.full((n, T, K), np.nan, np.float32); SHAPE = -np.ones((n, K), np.int64); NOBJ = np.zeros(n, np.int64)
    IMP = np.zeros((n, T), bool); TSRC = np.zeros((n, T), np.int8); PART = np.zeros((n, T, K), np.int8); INVIEW = np.zeros((n, T), bool); LEN = np.zeros((n, 2), np.float32)
    SIDE = np.zeros(n, np.float32); BUTEE = np.zeros((n, T), bool); MOB = np.full((n, T, 2), np.nan, np.float32); LINK = np.zeros((n, T), bool); MTYPE = -np.ones(n, np.int64)
    XNH = np.zeros((n, T, H, H, 3), np.float32) if nohand else None
    win = np.hanning(SPF // a_sub).astype(np.float32); W = band_matrix(SPF // a_sub); tt_all = np.arange(T * SPF) / SR; S0 = SHOULDER.astype(np.float64)
    BASE = np.zeros(n, np.int8); SHO = np.zeros((n, 2), np.float32); ps = np.asarray(sides, float) / np.sum(sides)
    for i in range(n):
        base = int(rng.choice(3, p=ps)); BASE[i] = base; d0 = S0 - 0.5                                     # 0 bas, 1 gauche, 2 droite : le corps tourne d'un quart de tour autour du centre de l'image
        rot = (lambda v: np.array([v[0], v[1]])) if base == 0 else (lambda v: np.array([-v[1], v[0]])) if base == 1 else (lambda v: np.array([v[1], -v[0]]))
        S = 0.5 + rot(d0); SHO[i] = S; qc0 = (-math.pi / 2, 0.0, -math.pi)[base]; q1lo, q1hi = qc0 + Q1_LIM[0] + math.pi / 2, qc0 + Q1_LIM[1] + math.pi / 2
        Rh = float(rng.uniform(*hand)); RH[i] = Rh; hw = 0.5 * 0.85 * Rh; Lr = float(rng.uniform(*reach)); L1 = Lr * float(rng.uniform(0.47, 0.53)); L2 = Lr - L1; LEN[i] = (L1, L2)
        if sens == 2: Rh = 0.5 * (hand[0] + hand[1]); RH[i] = Rh; hw = 0.5 * 0.85 * Rh; Lr = 0.8; L1 = 0.4; L2 = 0.4; LEN[i] = (L1, L2)   # un seul corps PAR ÉTAPE (aucun tirage par film) : mêmes longueurs partout ; main et bras VUS plus gros au début (milieu de la plage de l'étape : 0,18 → 0,07, décision user du 29 déc. : comme l'ancien bébé, « de près on voit plus gros »), la SENSATION ne change pas (angles, zones en fractions du bras, secteurs de la main)
        corps = rot(d0) / float(np.linalg.norm(d0))
        side = float(rng.choice([-1.0, 1.0])); SIDE[i] = side; q2lo, q2hi = (Q2_LIM[0], Q2_LIM[1]) if side > 0 else (-Q2_LIM[1], -Q2_LIM[0])
        r1 = np.arange(hw, L1, 1.5 * hw); r2 = np.arange(0.0, max(L2 - Rh, 1e-3), 1.5 * hw)                 # files de disques : bras, avant-bras ; puis la main
        DPART = np.concatenate([np.zeros(len(r1), int), np.ones(len(r2), int), [2]]); DR = np.concatenate([r1, r2, [L2]]); DRAD = np.concatenate([np.full(len(r1) + len(r2), hw), [Rh]])

        def geom(q):
            u1 = np.array([math.cos(q[0]), math.sin(q[0])]); u12 = np.array([math.cos(q[0] + q[1]), math.sin(q[0] + q[1])]); e = S + L1 * u1; return u1, u12, e, e + L2 * u12

        def discs(q):
            u1, u12, e, _ = geom(q); return np.where((DPART == 0)[:, None], S + DR[:, None] * u1, e + DR[:, None] * u12)

        def jac(q, j):                                               # d(position du disque j) / d(épaule, coude)
            u1, u12, _, _ = geom(q); p1 = np.array([-u1[1], u1[0]]); p12 = np.array([-u12[1], u12[0]])
            if DPART[j] == 0: return np.stack([DR[j] * p1, np.zeros(2)], 1)
            return np.stack([L1 * p1 + DR[j] * p12, DR[j] * p12], 1)

        clipq = lambda q: np.array([np.clip(q[0], q1lo, q1hi), np.clip(q[1], q2lo, q2hi)])
        N = int(rng.integers(nobj[0], nobj[1] + 1)); NOBJ[i] = N; kind = rng.integers(0, 4, N); SHAPE[i, :N] = kind
        s = obj_scale * np.where(kind == 3, rng.uniform(0.12, 0.16, N), rng.uniform(0.08, 0.14, N)); rc = np.where(kind == 3, 0.95, 0.9) * s
        cols = np.clip(PAL[rng.choice(len(PAL), N, replace=False)] * rng.uniform(0.7, 1.0, (N, 1)) + rng.normal(0, 0.08, (N, 3)), 0.1, 0.95).astype(np.float32)
        m = np.exp(rng.uniform(np.log(1 / 3), np.log(3), N)); mat = rng.integers(0, 3, N); P = np.zeros((N, 2), np.float64)
        for k in range(N):
            for _ in range(200):
                P[k] = rng.uniform(rc[k], 1 - rc[k], 2)
                if all(np.linalg.norm(P[k] - P[j]) > rc[k] + rc[j] + 0.03 for j in range(k)) and (not within or np.linalg.norm(P[k] - S) < Lr - rc[k] - 0.03): break
        V = np.zeros((N, 2), np.float64); ang = rng.uniform(0, 2 * math.pi, N); om = np.zeros(N)
        fric = (0.008 if rng.random() < calm else float(rng.choice([0.0015, 0.004]))) if N else 0.0
        q = None
        for _ in range(300):                                         # pose de départ : main dans le champ, bras qui ne recouvre aucun objet
            ht = rng.uniform(0.08, 0.92, 2); dv = ht - S; d = float(np.linalg.norm(dv))
            if d > 0.98 * (L1 + L2) or d < abs(L1 - L2) + 0.02: continue
            q2 = side * math.acos(float(np.clip((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1))); q1 = math.atan2(dv[1], dv[0]) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
            q1 = (q1 - qc0 + math.pi) % (2 * math.pi) - math.pi + qc0; qc = np.array([q1, q2])
            if not (q1lo <= q1 <= q1hi and q2lo <= q2 <= q2hi): continue
            D0 = discs(qc)
            if N == 0 or all(np.all(np.linalg.norm(D0 - P[k], axis=1) > 1.15 * s[k] + DRAD + 0.01) for k in range(N)): q = qc; break
        if q is None: q = np.array([qc0 - side * 0.6, side * 1.2])
        C = None
        if pilot is not None or init is not None:
            C = dict(i=i, S=S, L1=L1, L2=L2, Rh=Rh, hw=hw, side=side, lim=(q1lo, q1hi, q2lo, q2hi), qc0=qc0, P=P, ang=ang, s=s, rc=rc, kind=kind, cols=cols, m=m, mat=mat, q=q, geom=geom, discs=discs, DRAD=DRAD,
                     xx=xx, yy=yy, X=X, XNH=XNH, TOUCH=TOUCH, PROP=PROP, CMD=CMD, HAND=HAND, Q=Q, POS=POS, ANG=ANG, W=W, win=win)
            if init is not None: q = np.asarray(init(C), np.float64)
        if mobile:
            mt = int(rng.choice(3, p=[0.55, 0.25, 0.20])); tcut = int(rng.integers(5, T - 4)); mt = mt if force_mtype is None else force_mtype
            tcut = (tcut if force_tcut is None else force_tcut) if mt == 2 else T; MTYPE[i] = mt; M0 = (0.5 + rot(np.array([rng.uniform(0.25, 0.75), rng.uniform(0.15, 0.3)]) - 0.5)).astype(np.float32)
            off = np.zeros(2, np.float32); mv = np.zeros(2, np.float32); mkind = int(rng.integers(0, 3)); mcol = PAL[rng.integers(len(PAL))]; mf0 = rng.uniform(850, 1150)
        vact = np.zeros((T, 2), np.float32); mspd = np.zeros(T, np.float32)
        ev = []; left = 0; om_cmd = np.zeros(2); phi = 0.0; spd = 0.0; tr = 0.0; stuck = 0; hv = np.zeros(T); dq_real = np.zeros(2)
        for t in range(T):
            if t > 0:
                if pilot is not None: C["ev"], C["hv"] = ev, hv; om_cmd = np.asarray(pilot(t, C), np.float64)   # MONDE JOUABLE : la volonté vient de l'extérieur
                else:
                    if left <= 0:                                    # JEU LIBRE : un nouveau geste, tiré au hasard (jamais d'après un objet ni d'après le toucher)
                        phi = float(rng.uniform(0, 2 * math.pi)); left = int(round(math.exp(rng.uniform(math.log(glen[0]), math.log(glen[1]))))); stuck = 0
                        spd = float(np.exp(rng.uniform(math.log(0.006), math.log(0.03)))) if rng.random() < lent else float(np.exp(rng.uniform(math.log(0.03), math.log(vmax))))
                        tr = float(rng.normal(0, turn)) if rng.random() < p_turn else 0.0
                    left -= 1; phi += tr
                    om_cmd = spd * np.array([math.cos(phi) / (L1 + L2), math.sin(phi) / L2]) + rng.normal(0, min(0.004, 0.2 * spd), 2) / (L1 + L2)
                vh_ = jac(q, len(DR) - 1) @ om_cmd; nv_ = float(np.linalg.norm(vh_))
                if nv_ > vmax: om_cmd = om_cmd * vmax / nv_          # la main ne va pas plus vite qu'avant
                CMD[i, t] = om_cmd; q0 = q.copy(); qn = clipq(q0 + om_cmd)
                if np.any(np.abs(qn - (q0 + om_cmd)) > 1e-9):         # butée d'une articulation : il le sent, il change de geste
                    BUTEE[i, t] = True; stuck += 1
                    if stuck >= 2: left = 0
                D0 = discs(q0); D1 = discs(qn); DV = D1 - D0; P0 = P.copy(); P = P + V; ang = ang + om
                for k in range(N):                                   # murs de la table (bord du champ)
                    lo_w, hi_w = rc[k], 1 - rc[k]
                    for dd in range(2):
                        if P[k, dd] < lo_w or P[k, dd] > hi_w:
                            wall = lo_w if P[k, dd] < lo_w else hi_w; fr_ = float(np.clip((wall - P0[k, dd]) / (V[k, dd] + 1e-9), 0, 0.999))
                            J = 2 * m[k] * abs(V[k, dd]); V[k, dd] = -V[k, dd]; om[k] += rng.normal(0, 0.05); P[k, dd] = 2 * lo_w - P[k, dd] if P[k, dd] < lo_w else 2 * hi_w - P[k, dd]
                            if J > 1e-4: ev.append((t - 1 + fr_, k, J, float(P[k, 0])))
                if echo > 0:                                         # RÉMANENCE : la sensation du contact s'éteint doucement
                    tr_ = TOUCH[i, t - 1]; TOUCH[i, t, 0::2] += np.where(echo * tr_[0::2] > 0.003, echo * tr_[0::2], 0)
                    TOUCH[i, t, 1::2] = np.maximum(TOUCH[i, t, 1::2], np.where(echo * tr_[1::2] > 0.05, echo * tr_[1::2], 0))
                frein = 0.0
                for k in range(N):                                   # bras <-> objet : le disque le plus enfoncé décide (un contact par objet et par image)
                    near = np.where(np.linalg.norm(D1 - P[k], axis=1) < 1.25 * s[k] + DRAD + 0.01)[0]; best = None
                    for j in near:
                        c_ = shape_contact(kind[k], s[k], ang[k], P[k], V[k], om[k], m[k], D1[j], DV[j], DRAD[j])
                        if c_ is not None and (best is None or c_["ov"] > best[1]["ov"]): best = (j, c_)
                    if best is None: continue
                    j, c_ = best; nv = np.asarray(c_["nv"], np.float64); ov = float(c_["ov"]); vh_n = float(DV[j] @ nv); vo_n = float(V[k] @ nv); J = 0.0
                    if c_["J"] > 0: J = float(c_["J"]); V[k], om[k] = np.asarray(c_["V"], np.float64), c_["om"]; ev.append((t - 0.5, k, J, float((P[k, 0] + D1[j, 0]) / 2)))
                    TSRC[i, t] = max(TSRC[i, t], 1 if vh_n >= -vo_n else 2); PART[i, t, k] = DPART[j] + 1
                    w_ = m[k] / (1 + m[k]); Pn = np.clip(P[k] + nv * ov * (1 - w_), rc[k], 1 - rc[k]); moved = float((Pn - P[k]) @ nv); P[k] = Pn
                    if vh_n > 1e-6: frein = max(frein, min(1.0, max(ov - moved, 0.0) / vh_n))   # l'objet RÉSISTE (lourd, ou coincé contre le bord) : il freine le geste en proportion de ce qui reste d'enfoncement ; le bras ne bouge jamais plus que voulu
                    u1, u12, _, _ = geom(qn)
                    if DPART[j] == 2:
                        a_, b_ = float(nv @ u12), float(-nv[0] * u12[1] + nv[1] * u12[0]); z = (0 if a_ > 0 else 1) if abs(a_) >= abs(b_) else (2 if b_ > 0 else 3)
                    if sens == 2 and DPART[j] == 2 and nmain != 4: z = int(((math.atan2(b_, a_) + math.pi / nmain) % (2 * math.pi)) / (2 * math.pi / nmain)) % nmain   # main en nmain secteurs (essai)
                    elif DPART[j] == 2: pass
                    elif sens == 2 and DPART[j] == 1: z = nmain + 2 * min(tron - 1, int(tron * DR[j] / max(L2 - Rh, 1e-3))) + (0 if (-nv[0] * u12[1] + nv[1] * u12[0]) > 0 else 1)   # 4 tronçons × 2 côtés
                    elif sens == 2: z = nmain + 2 * tron + 2 * min(tron - 1, int(tron * DR[j] / L1)) + (0 if (-nv[0] * u1[1] + nv[1] * u1[0]) > 0 else 1)
                    elif DPART[j] == 1: z = 4 if (-nv[0] * u12[1] + nv[1] * u12[0]) > 0 else 5
                    else: z = 6 if (-nv[0] * u1[1] + nv[1] * u1[0]) > 0 else 7
                    TOUCH[i, t, 2 * z] += J; TOUCH[i, t, 2 * z + 1] = max(TOUCH[i, t, 2 * z + 1], w_)
                q = clipq(q0 + (qn - q0) * (1 - frein)); dq_real = q - q0
                for k in range(N):                                   # objet <-> objet
                    for j in range(k + 1, N):
                        dv = P[k] - P[j]; dist = float(np.linalg.norm(dv))
                        if 1e-6 < dist < rc[k] + rc[j]:
                            nv = dv / dist; s_ = float((V[k] - V[j]) @ nv)
                            if s_ < 0:
                                J = -2 * s_ * m[k] * m[j] / (m[k] + m[j]); V[k] += J / m[k] * nv; V[j] -= J / m[j] * nv; om[k] += rng.normal(0, 0.1); om[j] += rng.normal(0, 0.1)
                                xc = float((P[k, 0] + P[j, 0]) / 2); ev += [(t - 0.5, k, J, xc), (t - 0.5, j, J, xc)]
                            sep_ = (rc[k] + rc[j] - dist) / 2; P[k] = np.clip(P[k] + sep_ * nv, rc[k], 1 - rc[k]); P[j] = np.clip(P[j] - sep_ * nv, rc[j], 1 - rc[j])
                if fric > 0: v_ = np.linalg.norm(V, axis=1, keepdims=True); V *= np.clip(1 - fric / (v_ + 1e-9), 0, 1); om *= 0.97 if fric < 0.003 else 0.9
                if damp > 0: V *= 1 - damp; om *= 1 - damp
            u1, u12, e, h = geom(q)
            if t > 0:
                vact[t] = h - HAND[i, t - 1]; hv[t] = float(np.linalg.norm(vact[t]))
                if mobile:                                           # le ruban : le mobile suit le geste RÉEL de la main (avec retard si test)
                    LINK[i, t] = mt == 0 or (mt == 2 and t < tcut)
                    if mt == 1: drive = rng.normal(0, 0.05, 2) if rng.random() < 0.4 else np.zeros(2)
                    elif LINK[i, t]: drive = 1.0 * vact[t - mobile_delay] if t - mobile_delay >= 1 else np.zeros(2)
                    else: drive = np.zeros(2)
                    mv = 0.75 * mv - 0.12 * off + drive; off = np.clip(off + mv, -0.15, 0.15); mspd[t] = float(np.linalg.norm(mv))
            PROP[i, t, :4] = np.array([(q[0] + math.pi) / math.pi, q[1] / math.pi, dq_real[0], dq_real[1]]) + np.concatenate([rng.normal(0, 0.005, 2), rng.normal(0, 0.003, 2)])
            if sens == 2: PROP[i, t, 4:] = corps
            img = np.zeros((H, H, 3), np.float32)
            for k in range(N): al = shape_alpha(kind[k], s[k], ang[k], P[k, 0], P[k, 1], xx, yy, H)[..., None]; img = img * (1 - al) + cols[k] * al
            if mobile: MOB[i, t] = M0 + off; al = shape_alpha(mkind, mob_size, 3.0 * off[0], *MOB[i, t], xx, yy, H)[..., None]; img = img * (1 - al) + mcol * al
            if nohand: XNH[i, t] = img
            for p0, p1 in ((S, e), (e, h)):                          # le bras, par-dessus les objets
                v = p1 - p0; s_ = np.clip(((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / float(v @ v), 0, 1); dist = np.hypot(xx - (p0[0] + s_ * v[0]), yy - (p0[1] + s_ * v[1]))
                al = np.clip((hw - dist) * H + 0.5, 0, 1)[..., None].astype(np.float32); img = img * (1 - al) + PEAU * al
            dx, dy = xx - h[0], yy - h[1]; a_ = dx * u12[0] + dy * u12[1]; b_ = -dx * u12[1] + dy * u12[0]
            hx = np.clip((Rh * 0.85 - np.maximum(abs(a_), abs(b_))) * H + 0.5, 0, 1)[..., None].astype(np.float32); X[i, t] = img * (1 - hx) + hx
            HAND[i, t] = h; ELBOW[i, t] = e; Q[i, t] = q; INVIEW[i, t] = bool(np.all((h > 0) & (h < 1))); POS[i, t, :N] = P; ANG[i, t, :N] = ang
        extra = cont_sound(2 * hum * hv / 0.08, np.clip(HAND[i, :, 0], 0, 1), T, rng, "froisse")
        if N > 0 and hum > 0: extra = extra + fric_sound(POS[i, :, :N], mat, m, T, hum)
        if mobile: extra = extra + cont_sound(2 * hum * mspd / 0.03, MOB[i, :, 0], T, rng, "tinte", mf0)
        A[i] = render_audio(ev, mat, m, T, a_sub, rng, W, win, tt_all, 1, IMP[i], extra)
    return dict(X=X, A=A, TOUCH=TOUCH, PROP=PROP, CMD=CMD, HAND=HAND, ELBOW=ELBOW, Q=Q, RH=RH, INVIEW=INVIEW, POS=POS, ANG=ANG, SHAPE=SHAPE, NOBJ=NOBJ, IMP=IMP, TSRC=TSRC,
                PART=PART, LEN=LEN, SIDE=SIDE, BUTEE=BUTEE, BASE=BASE, SHO=SHO, MOB=MOB, LINK=LINK, MTYPE=MTYPE, **({"XNH": XNH} if nohand else {}))


# ÉTAPES (même parcours que av_world0 : le corps avant les objets) — main et bras GRANDS au début (proches des yeux), puis qui rapetissent
STAGES_B = {"0a": dict(hand=(0.16, 0.20), reach=(0.8, 1.0), nobj=(0, 0)),                      # MON BRAS : rien d'autre, il gigote
            "0b": dict(hand=(0.12, 0.18), reach=(0.8, 1.0), nobj=(0, 0)),                      # il entre et sort du champ (on le sent encore)
            "0c": dict(hand=(0.10, 0.13), reach=(0.62, 0.68), nobj=(0, 0), mobile=True),       # CONTINGENCE : un mobile hors de portée relié au geste
            "0d": dict(hand=(0.08, 0.11), reach=(0.95, 1.0), nobj=(1, 2), within=True),        # JE TOUCHE : 1–2 objets à portée, au repos
            "0e": dict(hand=(0.07, 0.07), reach=(0.7, 0.9), nobj=(4, 5))}                      # JE JOUE : jeu libre, 4–5 objets (décision user)
PASS = ("echo", "damp", "calm", "mob_size", "force_mtype", "force_tcut", "mobile_delay", "obj_scale", "nohand", "lent", "nobj", "a_sub", "hum", "sides", "sens", "tron", "nmain", "pilot", "init")


def gen_bras_stage(n, stage="0e", T=16, H=32, seed=0, **kw):
    """même appel que gen_world0(n, étape, T, H, seed, **réglages) : les réglages qui ne concernent que l'ancien monde (visée d'objets, parent, hors champ...) sont ignorés."""
    cf = dict(STAGES_B[stage]); cf.update({k: x for k, x in kw.items() if k in PASS and (k != "mob_size" or stage == "0c") and (k not in ("force_mtype", "force_tcut", "mobile_delay") or stage == "0c")})
    return gen_bras(n, T, H, seed=seed, **cf)


if __name__ == "__main__":
    from PIL import Image
    w = gen_bras(8, seed=1); im = np.concatenate([np.concatenate(list(w["X"][i, ::3]), 1) for i in range(8)], 0)
    Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save("av_bras0.png"); print("av_bras0.png")
