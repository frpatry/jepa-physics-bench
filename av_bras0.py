"""
MONDE « MON BRAS » (25 déc. 2026, décisions user ; conception_bras.md) — le bébé a un VRAI BRAS : visible, articulé, senti, commandé par les ANGLES.
Remplace la main qui flotte d'av_world0 (qui reste intact pour comparer). Même table vue de dessus, mêmes objets (formes, masses, frottement, physique de forme).
  CORPS    : épaule FIXE sous le bas de l'image ; bras (épaule -> coude) ; avant-bras (coude -> main) ; main au bout. Longueurs tirées par film (portée 70–90 %
             de la table, comme avant). Le coude ne plie que d'UN côté (bras droit ou gauche, tiré par film), entre presque tendu et presque replié.
  VOLONTÉ  : CMD = (vitesse de rotation voulue de l'épaule, du coude), bornée pour que la main n'aille pas plus vite qu'avant (vmax). Volonté ≠ mouvement réel aux
             butées et contre un objet qui résiste.
  CONTACTS : TOUT le bras pousse (main, avant-bras, bras). Chaque segment = une file de disques ; chaque disque contre la vraie forme de l'objet (av_shape.contact,
             la même loi que la main d'avant). Un objet lourd repousse le bras : le recul est converti en angles (jacobienne du point touché).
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
             glen=(6, 16), p_turn=0.8, turn=0.15, obj_scale=1.0):
    rng = np.random.default_rng(seed); K = max(3, int(nobj[1])); yy, xx = (np.mgrid[0:H, 0:H].astype(np.float32) + 0.5) / H
    X = np.zeros((n, T, H, H, 3), np.float32); A = np.zeros((n, T, a_sub * 2, NB), np.float32); TOUCH = np.zeros((n, T, NT), np.float32); PROP = np.zeros((n, T, 4), np.float32)
    CMD = np.zeros((n, T, 2), np.float32); HAND = np.zeros((n, T, 2), np.float32); ELBOW = np.zeros((n, T, 2), np.float32); Q = np.zeros((n, T, 2), np.float32); RH = np.zeros(n, np.float32)
    POS = np.full((n, T, K, 2), np.nan, np.float32); ANG = np.full((n, T, K), np.nan, np.float32); SHAPE = -np.ones((n, K), np.int64); NOBJ = np.zeros(n, np.int64)
    IMP = np.zeros((n, T), bool); TSRC = np.zeros((n, T), np.int8); PART = np.zeros((n, T, K), np.int8); INVIEW = np.zeros((n, T), bool); LEN = np.zeros((n, 2), np.float32)
    SIDE = np.zeros(n, np.float32); BUTEE = np.zeros((n, T), bool)
    win = np.hanning(SPF // a_sub).astype(np.float32); W = band_matrix(SPF // a_sub); tt_all = np.arange(T * SPF) / SR; S = SHOULDER.astype(np.float64)
    for i in range(n):
        Rh = float(rng.uniform(*hand)); RH[i] = Rh; hw = 0.5 * 0.85 * Rh; Lr = float(rng.uniform(*reach)); L1 = Lr * float(rng.uniform(0.47, 0.53)); L2 = Lr - L1; LEN[i] = (L1, L2)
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

        clipq = lambda q: np.array([np.clip(q[0], *Q1_LIM), np.clip(q[1], q2lo, q2hi)])
        N = int(rng.integers(nobj[0], nobj[1] + 1)); NOBJ[i] = N; kind = rng.integers(0, 4, N); SHAPE[i, :N] = kind
        s = obj_scale * np.where(kind == 3, rng.uniform(0.12, 0.16, N), rng.uniform(0.08, 0.14, N)); rc = np.where(kind == 3, 0.95, 0.9) * s
        cols = np.clip(PAL[rng.choice(len(PAL), N, replace=False)] * rng.uniform(0.7, 1.0, (N, 1)) + rng.normal(0, 0.08, (N, 3)), 0.1, 0.95).astype(np.float32)
        m = np.exp(rng.uniform(np.log(1 / 3), np.log(3), N)); mat = rng.integers(0, 3, N); P = np.zeros((N, 2), np.float64)
        for k in range(N):
            for _ in range(200):
                P[k] = rng.uniform(rc[k], 1 - rc[k], 2)
                if all(np.linalg.norm(P[k] - P[j]) > rc[k] + rc[j] + 0.03 for j in range(k)): break
        V = np.zeros((N, 2), np.float64); ang = rng.uniform(0, 2 * math.pi, N); om = np.zeros(N)
        fric = (0.008 if rng.random() < calm else float(rng.choice([0.0015, 0.004]))) if N else 0.0
        q = None
        for _ in range(300):                                         # pose de départ : main dans le champ, bras qui ne recouvre aucun objet
            ht = rng.uniform(0.08, 0.92, 2); dv = ht - S; d = float(np.linalg.norm(dv))
            if d > 0.98 * (L1 + L2) or d < abs(L1 - L2) + 0.02: continue
            q2 = side * math.acos(float(np.clip((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1))); q1 = math.atan2(dv[1], dv[0]) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
            q1 = (q1 + math.pi) % (2 * math.pi) - math.pi; qc = np.array([q1, q2])
            if not (Q1_LIM[0] <= q1 <= Q1_LIM[1] and q2lo <= q2 <= q2hi): continue
            D0 = discs(qc)
            if N == 0 or all(np.all(np.linalg.norm(D0 - P[k], axis=1) > 1.15 * s[k] + DRAD + 0.01) for k in range(N)): q = qc; break
        if q is None: q = np.array([-math.pi / 2 - side * 0.6, side * 1.2])
        ev = []; left = 0; om_cmd = np.zeros(2); phi = 0.0; spd = 0.0; tr = 0.0; stuck = 0; hv = np.zeros(T); dq_real = np.zeros(2)
        for t in range(T):
            if t > 0:
                if left <= 0:                                        # JEU LIBRE : un nouveau geste, tiré au hasard (jamais d'après un objet ni d'après le toucher)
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
                dq_corr = np.zeros(2)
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
                    Jm = jac(qn, j); dq_corr += Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-3 * np.eye(2), -nv * max(ov - moved, 0.0))   # le reste de l'enfoncement repousse le bras (objet lourd, ou coincé contre le bord) ; moindres carrés amortis : pas de coup de fouet près du coude
                    u1, u12, _, _ = geom(qn)
                    if DPART[j] == 2:
                        a_, b_ = float(nv @ u12), float(-nv[0] * u12[1] + nv[1] * u12[0]); z = (0 if a_ > 0 else 1) if abs(a_) >= abs(b_) else (2 if b_ > 0 else 3)
                    elif DPART[j] == 1: z = 4 if (-nv[0] * u12[1] + nv[1] * u12[0]) > 0 else 5
                    else: z = 6 if (-nv[0] * u1[1] + nv[1] * u1[0]) > 0 else 7
                    TOUCH[i, t, 2 * z] += J; TOUCH[i, t, 2 * z + 1] = max(TOUCH[i, t, 2 * z + 1], w_)
                vh_ = jac(qn, len(DR) - 1) @ dq_corr; nv_ = float(np.linalg.norm(vh_))
                if nv_ > vmax: dq_corr = dq_corr * vmax / nv_        # le recul ne déplace pas la main plus vite qu'un geste
                q = clipq(qn + dq_corr); dq_real = q - q0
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
            if t > 0: hv[t] = float(np.linalg.norm(h - HAND[i, t - 1]))
            PROP[i, t] = np.array([(q[0] + math.pi) / math.pi, q[1] / math.pi, dq_real[0], dq_real[1]]) + np.concatenate([rng.normal(0, 0.005, 2), rng.normal(0, 0.003, 2)])
            img = np.zeros((H, H, 3), np.float32)
            for k in range(N): al = shape_alpha(kind[k], s[k], ang[k], P[k, 0], P[k, 1], xx, yy, H)[..., None]; img = img * (1 - al) + cols[k] * al
            for p0, p1 in ((S, e), (e, h)):                          # le bras, par-dessus les objets
                v = p1 - p0; s_ = np.clip(((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / float(v @ v), 0, 1); dist = np.hypot(xx - (p0[0] + s_ * v[0]), yy - (p0[1] + s_ * v[1]))
                al = np.clip((hw - dist) * H + 0.5, 0, 1)[..., None].astype(np.float32); img = img * (1 - al) + PEAU * al
            dx, dy = xx - h[0], yy - h[1]; a_ = dx * u12[0] + dy * u12[1]; b_ = -dx * u12[1] + dy * u12[0]
            hx = np.clip((Rh * 0.85 - np.maximum(abs(a_), abs(b_))) * H + 0.5, 0, 1)[..., None].astype(np.float32); X[i, t] = img * (1 - hx) + hx
            HAND[i, t] = h; ELBOW[i, t] = e; Q[i, t] = q; INVIEW[i, t] = bool(np.all((h > 0) & (h < 1))); POS[i, t, :N] = P; ANG[i, t, :N] = ang
        extra = cont_sound(2 * hum * hv / 0.08, np.clip(HAND[i, :, 0], 0, 1), T, rng, "froisse")
        if N > 0 and hum > 0: extra = extra + fric_sound(POS[i, :, :N], mat, m, T, hum)
        A[i] = render_audio(ev, mat, m, T, a_sub, rng, W, win, tt_all, 1, IMP[i], extra)
    return dict(X=X, A=A, TOUCH=TOUCH, PROP=PROP, CMD=CMD, HAND=HAND, ELBOW=ELBOW, Q=Q, RH=RH, INVIEW=INVIEW, POS=POS, ANG=ANG, SHAPE=SHAPE, NOBJ=NOBJ, IMP=IMP, TSRC=TSRC,
                PART=PART, LEN=LEN, SIDE=SIDE, BUTEE=BUTEE)


if __name__ == "__main__":
    from PIL import Image
    w = gen_bras(8, seed=1); im = np.concatenate([np.concatenate(list(w["X"][i, ::3]), 1) for i in range(8)], 0)
    Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save("av_bras0.png"); print("av_bras0.png")
