"""
QUE COUVRE SON JEU ? (28 nov. 2026, question user ; SIMULATEUR SEUL — aucun modèle, tourne sans GPU)
« Si la main fait des gestes au hasard, quelle part touche un objet ? » et : son jeu couvre-t-il les contacts que le planificateur rencontre sur Push-T ?
JEUX comparés, N séquences de 16 images chacun :
  A   son JEU DE POUSSÉE actuel (gen_world0, réglages de run_bebe4.sh en fin d'étape 0e : 1 à 3 objets, table qui déborde, parent 3 %)
  A1  le même jeu dans le monde des jeux B–E (UN objet, table dans le champ, pas de parent) — la colonne à comparer à B–E
  B   gestes AU HASARD à chaque pas (uniforme ± VMAX), départ de la main au hasard            C   idem, départ PRÈS de l'objet (celui des tâches : centre à moins de 0.3)
  D   gestes FAÇON PLANIFICATEUR (candidats du CEM : 2 segments constants par fenêtre de 8 pas, randn × 0.06 bornés à VMAX), départ au hasard            E   idem, départ près
B–E : gen_world0 ne sait ni imposer les gestes ni le départ -> boucle pas à pas sur Push0 (av_plan0 : copie de la physique du monde 0e, un objet au repos, celle
des tâches et de --real_wm), même frottement de table, rémanence et physique de forme que son jeu.
Mesures : contact = pas où SA main touche un objet (A : TSRC > 0, l'objet touché = le plus proche de sa main ; B–E : contact de Push0) ; poussée = pas de contact
consécutifs sur le même objet (« trou toléré » : un pas sans contact au milieu ne coupe pas) ; côté = secteur (8 × 45°) de la main autour du centre de l'objet au
premier pas de la poussée, dans l'image et — pour le T — dans le REPÈRE DE L'OBJET ; vitesse = geste commandé au contact (px par pas).
  python av_couv_diag.py            (≈ 5 min sans GPU)
"""
import argparse, math, time
import numpy as np
import av_plan0
from av_plan0 import Push0, VMAX
from av_phase0 import T, H
from av_world0 import gen_world0
from av_objpos_diag import PUSH_WKW, FORMES

SECT = ("droite", "bas-droite", "bas", "bas-gauche", "gauche", "haut-gauche", "haut", "haut-droite")                 # où est la MAIN par rapport au centre de l'objet (image : y vers le bas)
SECT_T = ("flanc +", "coin barre +", "BARRE", "coin barre −", "flanc −", "pied côté −", "PIED", "pied côté +")       # repère du T (av_world5.shape_alpha : barre à v > 0, jambe vers v < 0)
VIT = (0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3.2, 1e9)
JEUX = (("A", "son JEU DE POUSSÉE (réglages de run_bebe4.sh)"), ("A1", "son jeu, UN objet, table dans le champ, sans parent"), ("B", "gestes AU HASARD, départ au hasard"),
        ("C", "gestes AU HASARD, départ PRÈS de l'objet"), ("D", "gestes FAÇON PLANIFICATEUR, départ au hasard"), ("E", "gestes FAÇON PLANIFICATEUR, départ PRÈS de l'objet"))


def sect(an): return int(((an + math.pi / 8) % (2 * math.pi)) // (math.pi / 4)) % 8


def vide(): return dict(seq=0, pas=0, contact=0, bouge_main=0, bouge=0, px_main=0.0, px=0.0, s_contact=0, s_pousse=0, s_2=0, s_cote=0, s_cote90=0, sect=np.zeros(8), sect_obj=np.zeros((4, 8)), vit=[], ps=[], pg=[])


def analyse(R, HAND, CMD, POS, ANG, kind, C, a):
    """une séquence : HAND (T, 2), CMD (T, 2), POS (T, K, 2), ANG (T, K), kind (K,), C (T,) contact de SA main à chaque pas -> cumule dans R."""
    Tn, K = POS.shape[:2]; R["seq"] += 1; R["pas"] += Tn - 1; C = np.array(C, bool); C[0] = False
    with np.errstate(invalid="ignore"):
        dh = np.linalg.norm(POS - HAND[:, None], axis=-1); dh = np.where(np.isfinite(dh), dh, np.inf)
        mv = np.zeros((Tn, K)); mv[1:] = np.nan_to_num(np.linalg.norm(POS[1:] - POS[:-1], axis=-1)) * H
    kc = np.where(C, dh.argmin(1), -1); ck = np.zeros((Tn, K), bool); ck[C, kc[C]] = True                              # l'objet touché = le plus proche de sa main
    rec = ck.copy(); rec[1:] |= ck[:-1]; rec[2:] |= ck[:-2]; bouge = mv > a.eps                                        # « à cause de la main » : touché à ce pas ou à l'un des 2 précédents
    R["contact"] += int(C.sum()); R["bouge_main"] += int((bouge & rec).any(1).sum()); R["bouge"] += int(bouge.any(1).sum()); R["px_main"] += float(mv[bouge & rec].sum()); R["px"] += float(mv[bouge].sum())
    cote = lambda t_, k_: math.atan2(float(HAND[t_, 1] - POS[t_, k_, 1]), float(HAND[t_, 0] - POS[t_, k_, 0]))
    for t in np.where(C)[0]:
        k = int(kc[t]); an = cote(t, k); R["sect"][sect(an)] += 1; R["sect_obj"][int(kind[k]), sect(an - float(ANG[t, k]))] += 1; R["vit"].append(float(np.linalg.norm(CMD[t])) * H)
    PS = []; t = 1                                                                                                     # poussées strictes [début, fin, objet]
    while t < Tn:
        if not C[t]: t += 1; continue
        k = int(kc[t]); e = t
        while e + 1 < Tn and C[e + 1] and kc[e + 1] == k: e += 1
        PS.append([t, e, k]); t = e + 1
    PG = []                                                                                                            # un pas sans contact au milieu ne coupe pas
    for q in PS:
        if PG and PG[-1][2] == q[2] and q[0] - PG[-1][1] <= 2: PG[-1][1] = q[1]
        else: PG.append(list(q))
    for nm, L in (("ps", PS), ("pg", PG)):                                                                             # (durée, forme, rotation °, déplacement px, coupée par la fin de la séquence)
        for t_, e, k in L: R[nm].append((e - t_ + 1, int(kind[k]), abs(float(ANG[e, k] - ANG[t_ - 1, k])) * 180 / math.pi, float(np.linalg.norm(POS[e, k] - POS[t_ - 1, k])) * H, float(e == Tn - 1)))
    sc = sc90 = False
    for k in set(q[2] for q in PG):
        ss = [sect(cote(q[0], k)) for q in PG if q[2] == k]; sc |= len(set(ss)) > 1; sc90 |= any(min((x - y) % 8, (y - x) % 8) >= 2 for x in ss for y in ss)
    R["s_contact"] += bool(PS); R["s_2"] += len(PG) >= 2; R["s_cote"] += sc; R["s_cote90"] += sc90
    R["s_pousse"] += any(float(np.linalg.norm(POS[e, k] - POS[t_ - 1, k])) * H > 0.5 for t_, e, k in PG)


def joue_gen(R, a, wk, n, seed0, **kw):
    for c0 in range(0, n, 250):
        w = gen_world0(min(250, n - c0), "0e", T, H, seed=seed0 + c0 // 250, **{**wk, **kw})
        for i in range(len(w["HAND"])):
            N = int(w["NOBJ"][i]); analyse(R, w["HAND"][i], w["CMD"][i], w["POS"][i, :, :N], w["ANG"][i, :, :N], w["SHAPE"][i, :N], w["TSRC"][i] > 0, a)


def joue_push0(R, a, plan, pres, n, seed0):
    """boucle pas à pas sur Push0 : gestes imposés (plan = 2 segments constants par fenêtre, sinon au hasard à chaque pas), départ près de l'objet (celui de Push0) ou au hasard."""
    rep = -(-a.fen // a.plan_seg)
    for ep in range(n):
        env = Push0(seed0 + ep, task=a.task, damp=a.damp, echo=a.echo, shape_phys=True, L=T); rng = np.random.default_rng(7_000_000 + seed0 + ep); C = np.zeros(T, bool)
        if not pres:                                                    # départ au hasard dans le champ (comme gen_world0 : pas sur l'objet)
            for _ in range(500):
                h = env.place(rng.uniform(env.Rh, 1 - env.Rh, 2))
                if np.linalg.norm(env.P - h) > env.rc + env.Rh + 0.02: break
            env.Hp = h; env.PROP[0] = np.concatenate([h, np.zeros(2, np.float32)]); env.record(0, render=False)
        g = np.zeros(2)
        for t in range(1, T):
            if not plan: g = rng.uniform(-VMAX, VMAX, 2)
            elif ((t - 1) % a.fen) % rep == 0: g = np.clip(rng.normal(0, a.plan_sd, 2), -VMAX, VMAX)
            env.touched = False; env.step(g, render=False); C[t] = env.touched
        analyse(R, env.HAND, env.CMD, env.POS[:, None], env.ANG[:, None], np.array([env.kind]), C, a)


def resume(R, a):
    """-> mesures (nom -> texte) pour la synthèse."""
    ps, pg = (np.array(R[k], float).reshape(-1, 5) for k in ("ps", "pg")); S = max(R["seq"], 1); pc = lambda x: f"{x:.1%}"; vit = np.array(R["vit"]); tt = pg[pg[:, 1] == 3]
    med = lambda x: f"{np.median(x):.1f}" if len(x) else "—"; part = lambda q: pc(q.mean()) if len(q) else "—"
    so = R["sect_obj"][3]; sw = R["sect"]
    return {
        "séquences avec au moins un contact": pc(R["s_contact"] / S),
        "séquences où un objet est déplacé de > 0.5 px par sa main": pc(R["s_pousse"] / S),
        "pas avec contact main–objet": pc(R["contact"] / max(R["pas"], 1)),
        "pas où un objet bouge à cause de sa main": pc(R["bouge_main"] / max(R["pas"], 1)),
        "mouvement des objets (px) dû à sa main": pc(R["px_main"] / max(R["px"], 1e-9)),
        "poussées par séquence (trou toléré)": f"{len(pg) / S:.2f}",
        "durée d'une poussée, médiane (pas ; stricte)": med(ps[:, 0]),
        "durée d'une poussée, médiane (pas ; trou toléré)": med(pg[:, 0]),
        "poussées de ≥ 4 pas (stricte)": part(ps[:, 0] >= 4), "poussées de ≥ 4 pas (trou toléré)": part(pg[:, 0] >= 4),
        "poussées de ≥ 8 pas (stricte)": part(ps[:, 0] >= 8), "poussées de ≥ 8 pas (trou toléré)": part(pg[:, 0] >= 8),
        "poussées coupées par la fin de la séquence": part(pg[:, 4] > 0),
        "déplacement de l'objet par poussée, médiane (px)": med(pg[:, 3]),
        f"poussées qui font TOURNER l'objet (> {a.rot:g}°)": part(pg[:, 2] > a.rot),
        "séquences avec ≥ 2 poussées": pc(R["s_2"] / S),
        "séquences avec changement de côté (autre secteur)": pc(R["s_cote"] / S),
        "séquences avec changement de côté (≥ 90° d'écart)": pc(R["s_cote90"] / S),
        "vitesse de la main au contact, médiane (px par pas)": f"{np.median(vit):.2f}" if len(vit) else "—",
        "contacts à moins de 1 px par pas": part(vit < 1),
        "secteurs touchés (≥ 5 % des contacts) sur 8, dans l'image": f"{int((sw / max(sw.sum(), 1) >= 0.05).sum())}",
        "T : poussées (trou toléré)": f"{len(tt)}",
        "T : durée médiane (pas)": med(tt[:, 0]), f"T : poussées qui le font tourner (> {a.rot:g}°)": part(tt[:, 2] > a.rot),
        "T : secteurs touchés (≥ 5 %) sur 8, repère du T": f"{int((so / max(so.sum(), 1) >= 0.05).sum())}",
        "T : secteur le moins touché, repère du T": f"{so.min() / max(so.sum(), 1):.1%}",
    }


def rapport(nom, titre, R, a, log):
    log(f"\n================ JEU {nom} : {titre} | {R['seq']} séquences, {R['pas']} pas"); M = resume(R, a)
    for k, x in M.items(): log(f"   {k:<60s} {x:>8s}")
    h = lambda c: " | ".join(f"{x:5.1%}" for x in c / max(c.sum(), 1))
    log(f"   CÔTÉ du contact (où est la main autour du centre de l'objet), part des pas de contact :\n      {'':<26s}" + " | ".join(f"{s_[:5]:>5s}" for s_ in SECT) + f"      ({' ; '.join(SECT)})")
    log(f"      {'dans l image, tous objets':<26s}" + h(R["sect"]))
    for k in (1, 2, 3):
        log(f"      {'repère de l objet : ' + FORMES[k]:<26s}" + h(R["sect_obj"][k]) + (f"      (T : {' ; '.join(SECT_T)})" if k == 3 else ""))
    vit = np.array(R["vit"]); hv = np.histogram(vit, VIT)[0] if len(vit) else np.zeros(len(VIT) - 1)
    log("   VITESSE de la main au contact (px par pas) : " + " | ".join(f"{('%g–%g' % (lo, hi)) if hi < 1e8 else ('> %g' % lo)} : {x:.0%}" for lo, hi, x in zip(VIT[:-1], VIT[1:], hv / max(hv.sum(), 1))))
    pg = np.array(R["pg"], float).reshape(-1, 5)
    log(f"   PAR FORME (poussées, trou toléré) : {'forme':<9s} {'n':>6s} | durée médiane | ≥ 4 pas | ≥ 8 pas | tourne > {a.rot:g}° | rotation médiane | déplacement médian")
    for k in range(4):
        q = pg[pg[:, 1] == k]
        if len(q) < 5: log(f"   {'':<36s}{FORMES[k]:<9s} {len(q):6d} | trop peu"); continue
        log(f"   {'':<36s}{FORMES[k]:<9s} {len(q):6d} | {np.median(q[:, 0]):13.1f} | {np.mean(q[:, 0] >= 4):7.0%} | {np.mean(q[:, 0] >= 8):7.0%} | {np.mean(q[:, 2] > a.rot):10.0%} | {np.median(q[:, 2]):14.1f}° | {np.median(q[:, 3]):15.2f} px")
    return M


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4000, help="séquences par jeu"); p.add_argument("--jeux", type=str, default="A,A1,B,C,D,E"); p.add_argument("--seed", type=int, default=330_000)
    p.add_argument("--calm", type=float, default=0.3); p.add_argument("--p_out", type=float, default=0.6, help="jeu A : réglages de la fin de l'étape 0e de run_bebe4.sh (--calm 2, --outside 1)")
    p.add_argument("--same_col", type=float, default=0.3, help="jeu A : --comove_samecol de run_bebe4.sh")
    p.add_argument("--damp", type=float, default=PUSH_WKW["damp"]); p.add_argument("--echo", type=float, default=PUSH_WKW["echo"], help="jeux B–E : frottement de table et rémanence du monde vécu")
    p.add_argument("--task", type=str, default="objet", choices=["objet", "pusht"], help="jeux B–E : objet = forme au hasard (un T sur 4) ; pusht = toujours un T")
    p.add_argument("--fen", type=int, default=8, help="façon planificateur : fenêtre (horizon du plan)"); p.add_argument("--plan_seg", type=int, default=2); p.add_argument("--plan_sd", type=float, default=0.06, help="écart-type du 1er tirage du CEM")
    p.add_argument("--rot", type=float, default=5.0, help="seuil « la poussée fait tourner l'objet » (degrés)"); p.add_argument("--eps", type=float, default=0.05, help="seuil « l'objet bouge » (px par pas)")
    a = p.parse_args(); t0 = time.time(); log = lambda s_: print(s_, flush=True); av_plan0.T = T
    wk = {**PUSH_WKW, "calm": a.calm}; jeux = [j.strip() for j in a.jeux.split(",")]; MS = {}
    log(f"QUE COUVRE SON JEU ? {a.n} séquences de {T} images par jeu, simulateur seul | monde de son jeu : {wk} (+ table qui déborde {a.p_out}, même couleur {a.same_col} pour A) | B–E : Push0 tâche « {a.task} », frottement {a.damp}, rémanence {a.echo}")
    for nom, titre in JEUX:
        if nom not in jeux: continue
        R = vide()
        if nom == "A": joue_gen(R, a, wk, a.n, a.seed, p_out=a.p_out, same_col=a.same_col)
        elif nom == "A1": joue_gen(R, a, wk, a.n, a.seed + 50_000, nobj=(1, 1), p_out=0.0, p_parent=0.0)
        else: joue_push0(R, a, plan=nom in ("D", "E"), pres=nom in ("C", "E"), n=a.n, seed0=1000)
        MS[nom] = rapport(nom, titre, R, a, log); log(f"   | {time.time() - t0:.0f}s")
    if MS:
        log("\n================ SYNTHÈSE (A = son jeu ; A1 = son jeu à un objet ; B, C = au hasard, départ au hasard / près ; D, E = façon planificateur, départ au hasard / près)")
        log(f"   {'':<60s}" + "".join(f"{j:>9s}" for j in MS))
        for k in next(iter(MS.values())): log(f"   {k:<60s}" + "".join(f"{MS[j][k]:>9s}" for j in MS))
        log("   (A compte tous les objets de la scène — 1 à 3 — et l'objet touché y est pris comme le plus proche de la main ; B–E : objet à portée et au repos, un seul)")
    log(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
