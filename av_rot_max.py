"""
PLAFOND DE LA PHYSIQUE : de combien un T peut-il tourner quand on pousse EXPRÈS son bout ? (14 déc. 2026 ; numpy seulement)
Instrument de mesure : on lit l'angle et la position du T, jamais donnés au bébé. Même boucle que av_world0 (main qui avance,
contact sur la vraie forme av_shape.contact, séparation, frottement fric puis damp), un T seul, loin des murs.
Trois façons de pousser le bout de la barre, pendant 4 et 15 gestes :
  - « droit »   : la main part sous le bout et avance tout droit (ce que fait un geste simple) ;
  - « suit »    : à chaque geste la main vise le bout là où il est maintenant et pousse en travers de la barre (le mieux qu'on puisse faire) ;
  - « centre »  : repère, la main pousse le milieu de la barre (ne devrait presque pas tourner).
python av_rot_max.py
"""
import math, numpy as np
from av_shape import contact

H, RH, DAMP = 32, 0.07, 0.5


def run(mode, s, m, sp, n, fric=0.004):
    P = np.array([0.5, 0.5], np.float32); V = np.zeros(2, np.float32); ang, om = 0.0, 0.0

    def tip(a):                                                    # bout de la barre (à 80 % de sa demi-longueur), face du dessous, et la direction « en travers »
        c, si = math.cos(a), math.sin(a); ex, ey = np.array([c, si]), np.array([-si, c])
        u = 0.0 if mode == "centre" else 0.8 * s
        return P + u * ex + (0.62 - 0.25) * s * ey, ey
    pt, ey = tip(ang); Hp = (pt - ey * (RH + 1e-3)).astype(np.float32); d0 = ey.copy(); cont = 0
    for t in range(n):
        H0 = Hp.copy()
        if mode == "suit":
            pt, ey = tip(ang); tgt = pt - ey * RH * 0.5; d_ = tgt + ey * sp - Hp; Hp = (Hp + d_ * min(1.0, sp / max(float(np.linalg.norm(d_)), 1e-9))).astype(np.float32)
        else: Hp = (Hp + d0 * sp).astype(np.float32)
        P = P + V; ang = ang + om; vh = Hp - H0
        c_ = contact(3, s, ang, P, V, om, m, Hp, vh, RH)
        if c_ is not None:
            cont += 1
            if c_["J"] > 0: V, om = c_["V"], c_["om"]
            w_ = m / (1 + m); Hp = (Hp - c_["nv"] * c_["ov"] * w_).astype(np.float32); P = (P + c_["nv"] * c_["ov"] * (1 - w_)).astype(np.float32)
        v_ = float(np.linalg.norm(V)); V = V * float(np.clip(1 - fric / (v_ + 1e-9), 0, 1)); om *= 0.97 if fric < 0.003 else 0.9
        V = V * (1 - DAMP); om *= 1 - DAMP
    return abs(ang) * 180 / math.pi, float(np.linalg.norm(P - 0.5)) * H, cont


for n in (4, 15):
    print(f"\n=== {n} gestes (T seul, loin des murs ; frottement comme dans ses films) : rotation | centre déplacé | gestes au contact")
    for mode in ("centre", "droit", "suit"):
        print(f"   pousser « {mode} »")
        for sp in (0.02, 0.04, 0.06, 0.08):
            R = [(m, s, *run(mode, s, m, sp, n)) for m in (1 / 3, 1.0, 3.0) for s in (0.12, 0.16)]
            a = np.array([r[2] for r in R]); d = np.array([r[3] for r in R]); c = np.array([r[4] for r in R])
            det = " ; ".join(f"masse {m_:.2f} : {np.mean([r[2] for r in R if r[0] == m_]):.0f}°" for m_ in (1 / 3, 1.0, 3.0))
            print(f"      geste de {sp * H:.1f} px : rotation {a.mean():5.1f}° (de {a.min():.0f} à {a.max():.0f}°) | centre déplacé de {d.mean():4.1f} px | au contact {c.mean():.1f} gestes sur {n} | {det}")
