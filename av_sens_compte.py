import sys, numpy as np, time
sys.path.insert(0, ".")
import types
class _F(types.ModuleType):
    def __getattr__(s, k):
        if k.startswith("__"): raise AttributeError(k)
        if s.__name__ + "." + k in sys.modules: return sys.modules[s.__name__ + "." + k]
        return type(k, (), {"__init__": lambda self, *a, **kw: None, "__call__": lambda self, *a, **kw: (a[0] if a and callable(a[0]) else self)})
for nm in ("torch", "torch.nn", "torch.nn.functional", "torch.utils", "torch.utils.data", "lejepa", "torch.optim"): sys.modules[nm] = _F(nm)
from av_bras0 import gen_bras_stage
from av_world0 import gen_world0
H, T = 32, 16; N = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
OLD = {'p_obj': 0.5, 'mob_size': 0.16, 'p_parent': 0.03, 'pause': False, 'echo': 0.5, 'damp': 0.5, 'shape_phys': True, 'push': 1.0, 'p_out': 0.6, 'calm': 0.3}
def gen(f, **kw):
    ws = [f(200, "0e", T, H, seed=4242 + c, **kw) for c in range(N // 200)]; return {k: np.concatenate([w[k] for w in ws]) for k in ws[0] if isinstance(ws[0][k], np.ndarray)}
def lin(Xf, Y, m):   # lecteur des sens bruts (instrument) : régression sur traits + carrés, apprise sur la moitié, lue sur l'autre
    Xf = Xf[m]; Y = Y[m]; n = len(Xf); h = n // 2; mu, sd = Xf[:h].mean(0), Xf[:h].std(0) + 1e-6; Z = (Xf - mu) / sd
    F = np.concatenate([Z, Z ** 2, (Z[:, :, None] * Z[:, None, :]).reshape(n, -1)[:, ::3], np.ones((n, 1))], 1)
    W = np.linalg.solve(F[:h].T @ F[:h] + 1.0 * np.eye(F.shape[1]), F[:h].T @ Y[:h]); return float(np.linalg.norm(F[h:] @ W - Y[h:], axis=1).mean() * H), float(np.linalg.norm(Y[h:] - Y[:h].mean(0), axis=1).mean() * H), n
def lin2(Fe, Y, m):  # lecteur des sens bruts (instrument) : régression sur [posture, zone touchée × posture] — exact si l'objet est à un endroit fixe du corps par zone
    Fe, Y = Fe[m], Y[m]; h = len(Fe) // 2; W = np.linalg.solve(Fe[:h].T @ Fe[:h] + 1e-3 * np.eye(Fe.shape[1]), Fe[:h].T @ Y[:h]); return float(np.linalg.norm(Fe[h:] @ W - Y[h:], axis=1).mean() * H), len(Fe)
for nm, f, kw, nt in (("ANCIEN monde (main, jeu de poussée)", gen_world0, OLD, 8), ("BRAS du 1er bébé (sens=1)", gen_bras_stage, dict(echo=0.5, damp=0.5, calm=0.3), 16), ("BRAS, NOUVEAUX SENS (sens=2)", gen_bras_stage, dict(echo=0.5, damp=0.5, calm=0.3, sens=2), 40)) if len(sys.argv) < 3 else [(f"BRAS sens=2, {tr} tronçons par segment", gen_bras_stage, dict(echo=0.5, damp=0.5, calm=0.3, sens=2, tron=tr), 2 * (4 + 4 * tr)) for tr in (int(x) for x in sys.argv[2].split(","))]:
    t0 = time.time(); w = gen(f, **kw); n = len(w["X"]); POS, TCH, A, TS = w["POS"], w["TOUCH"], w["A"], w["TSRC"]
    dp = np.zeros(POS.shape[:3]); dp[:, 1:] = np.nan_to_num(np.linalg.norm(POS[:, 1:] - POS[:, :-1], axis=-1)) * H     # px par image, par objet
    mv = dp > 0.3; anymv = mv.any(-1); con = TS > 0; tot = np.nan_to_num(np.linalg.norm(POS[:, -1] - POS[:, 0], axis=-1)) * H
    print(f"\n===== {nm} : {n} films de {T} images ({time.time() - t0:.0f}s) | objets par film {w['NOBJ'].mean():.1f}")
    print(f"  CONTACT (main/bras contre objet) : {con.mean():.1%} des images, {con.any(1).mean():.0%} des films | images de contact par film {con.sum(1).mean():.1f}")
    print(f"  OBJET QUI BOUGE (> 0,3 px) : {anymv.mean():.1%} des images | objets en mouvement en même temps (quand ça bouge) {mv.sum(-1)[anymv].mean():.2f} | film avec un objet déplacé de > 2 px : {(tot > 2).any(1).mean():.0%} | déplacement médian des objets déplacés {np.median(tot[tot > 0.3]):.1f} px")
    ap = TCH[:, :, 1::2]; ch = TCH[:, :, 0::2]; za = (ap > 0.05) | (ch > 0.003); nz = za.sum(-1)
    print(f"  TOUCHER : quelque chose de senti dans {(nz > 0).mean():.1%} des images | zones actives en même temps (quand il sent) : 1 zone {(nz == 1).sum() / max((nz > 0).sum(), 1):.0%}, 2 zones {(nz == 2).sum() / max((nz > 0).sum(), 1):.0%}, 3+ {(nz >= 3).sum() / max((nz > 0).sum(), 1):.0%} | part de chaque zone : " + " ".join(f"{x:.0%}" for x in za.reshape(-1, nt // 2).sum(0) / max(za.sum(), 1)))
    if "PART" in w:
        pa = w["PART"]; nc = (pa > 0).sum(-1); print(f"  BRAS : objets touchés en même temps (images de contact) : 1 objet {(nc == 1).sum() / (nc > 0).sum():.0%}, 2 {(nc == 2).sum() / (nc > 0).sum():.0%}, 3+ {(nc >= 3).sum() / (nc > 0).sum():.0%} | qui touche : bras {(pa == 1).sum() / (pa > 0).sum():.0%}, avant-bras {(pa == 2).sum() / (pa > 0).sum():.0%}, main {(pa == 3).sum() / (pa > 0).sum():.0%}")
    # OUÏE : énergie du son par image selon ce qui se passe
    E = np.abs(A.astype(np.float32)).reshape(n, T, -1).mean(-1); hv = np.zeros((n, T)); hv[:, 1:] = np.linalg.norm(w["HAND"][:, 1:] - w["HAND"][:, :-1], axis=-1) * H
    q = lambda m: f"{E[m].mean():.3f} (n={int(m.sum())})"
    print(f"  OUÏE (énergie moyenne par image) : rien ne bouge sauf lui {q(~anymv & ~con)} | un objet glisse sans contact {q(anymv & ~con)} | contact {q(con)} | vitesse de sa main : médiane {np.median(hv[:, 1:]):.2f} px/image, immobile (< 0,2 px) {(hv[:, 1:] < 0.2).mean():.0%}")
    c1 = np.corrcoef(E[:, 1:].ravel(), dp.sum(-1)[:, 1:].ravel())[0, 1]; c2 = np.corrcoef(E[:, 1:].ravel(), hv[:, 1:].ravel())[0, 1]; print(f"     le son suit : le mouvement des objets r = {c1:+.2f} | le mouvement de sa main r = {c2:+.2f}")
    # LES SENS BRUTS (toucher + sens du bras) SITUENT-ILS la main, et l'objet touché ?
    S = np.concatenate([w["PROP"], TCH], -1).reshape(n * T, -1).astype(np.float64); S = np.concatenate([S, np.sin(3.14159 * S[:, :2]), np.cos(3.14159 * S[:, :2])], 1)
    inv = np.all((w["HAND"] > 0) & (w["HAND"] < 1), -1).ravel(); e, pl, k = lin(S, w["HAND"].reshape(-1, 2).astype(np.float64), inv); print(f"  SENS BRUTS -> sa MAIN : {e:.2f} px (plancher {pl:.1f}, {k} images)")
    idx = np.argmax(np.where(mv, dp, -1), -1); obj = np.take_along_axis(POS, idx[:, :, None, None].repeat(2, -1), 2)[:, :, 0]; m_ = (con & anymv).ravel() & np.isfinite(obj).all(-1).ravel()
    e, pl, k = lin(S, np.nan_to_num(obj).reshape(-1, 2).astype(np.float64), m_); print(f"  SENS BRUTS -> l'OBJET qu'il pousse (images de contact où un objet bouge) : {e:.2f} px (plancher {pl:.1f}, {k} images)")
    d = np.linalg.norm(np.nan_to_num(obj) - w["HAND"], axis=-1).ravel()[m_] * H; print(f"     distance main–objet poussé : médiane {np.median(d):.1f} px, 9 fois sur 10 sous {np.quantile(d, 0.9):.1f} px")
    # instrument plus fort et sans forme imposée : plus proches voisins (10) sur les seuls ANGLES sentis -> main
    def knn(Fe, Y, m, k=10):
        Fe, Y = Fe[m], Y[m]; h = len(Fe) // 2; out = []
        for i in range(h, len(Fe), 500):
            d2 = ((Fe[i:i + 500, None] - Fe[None, :h]) ** 2).sum(-1); ii = np.argpartition(d2, k, 1)[:, :k]; out.append(np.linalg.norm(Y[:h][ii].mean(1) - Y[i:i + 500], axis=1))
        return float(np.concatenate(out).mean() * H)
    Pq = w["PROP"].reshape(-1, 4).astype(np.float64); Hd = w["HAND"].reshape(-1, 2).astype(np.float64)
    Pq = w["PROP"].reshape(-1, w["PROP"].shape[-1]).astype(np.float64); print(f"  VOISINS : positions/angles sentis (+ côté du corps si senti) -> sa MAIN : {knn(np.concatenate([Pq[:, :2], 10 * Pq[:, 4:]], 1), Hd, inv):.2f} px")
    if "BASE" in w:
        B = np.repeat(w["BASE"], T).astype(np.float64); print(f"     en lui DONNANT en plus le côté d'où vient le bras : {knn(np.concatenate([Pq[:, :2], 10 * B[:, None]], 1), Hd, inv):.2f} px | et en plus les longueurs du bras : {knn(np.concatenate([Pq[:, :2], 10 * B[:, None], 5 * np.repeat(w['LEN'], T, 0)], 1), Hd, inv):.2f} px")
        q0 = w["Q"][..., 0]; b = w["BASE"][:, None]; amb = ((b == 0) & ((q0 > -1.52) | (q0 < -1.62))) | ((b == 1) & (q0 < -0.05)) | ((b == 2) & (q0 > -3.09)); print(f"     angle d'épaule compatible avec DEUX côtés d'entrée du bras : {amb.mean():.0%} des images | longueur du bras (portée) : {w['LEN'].sum(1).min() * H:.1f} à {w['LEN'].sum(1).max() * H:.1f} px selon le film")
    # LECTEUR À POSTURE (le même pour les trois mondes) : posture = position sentie (ancien) ou cos/sin des angles sentis (+ côté du corps si senti)
    Pr = w["PROP"].reshape(-1, w["PROP"].shape[-1]).astype(np.float64)
    if "BASE" in w: a0 = Pr[:, 0] * np.pi - np.pi; a1 = a0 + Pr[:, 1] * np.pi; K = np.stack([np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)] + [Pr[:, j] for j in range(4, Pr.shape[1])], 1)
    else: K = Pr[:, :2]
    K1 = np.concatenate([np.ones((len(K), 1)), K], 1); zb = za.reshape(len(K), -1).astype(np.float64); Fz = np.concatenate([K1, (zb[:, :, None] * K1[:, None, :]).reshape(len(K), -1)], 1)
    e, k = lin2(K1, Hd, inv); print(f"  LECTEUR À POSTURE : sens du bras -> sa MAIN : {e:.2f} px ({k} images)")
    e, k = lin2(Fz, np.nan_to_num(obj).reshape(-1, 2).astype(np.float64), m_); print(f"  LECTEUR À POSTURE : sens du bras + toucher -> l'OBJET qu'il pousse : {e:.2f} px ({k} images) | zones de toucher : {zb.shape[1]}")
    # même lecteur, mais seule la zone la PLUS APPUYÉE compte (la rémanence laisse des zones allumées après le contact), et détail selon ce qui touche
    ap2 = (ap + 10 * ch).reshape(len(K), -1); z1 = np.zeros_like(zb); z1[np.arange(len(K)), ap2.argmax(1)] = (ap2.max(1) > 0); Fz1 = np.concatenate([K1, (z1[:, :, None] * K1[:, None, :]).reshape(len(K), -1)], 1)
    Yo = np.nan_to_num(obj).reshape(-1, 2).astype(np.float64); e, k = lin2(Fz1, Yo, m_); print(f"  LECTEUR À POSTURE, zone la plus appuyée seule -> l'OBJET qu'il pousse : {e:.2f} px ({k} images)")
    if "PART" in w:
        pt = np.take_along_axis(w["PART"], idx[:, :, None], 2)[:, :, 0].ravel()
        for nm_, v in (("bras", 1), ("avant-bras", 2), ("main", 3), ("objet qui bouge NON touché par lui à cette image", 0)):
            mm = m_ & (pt == v)
            if mm.sum() > 200: e, k = lin2(Fz1, Yo, mm); e2, _ = lin2(Fz, Yo, mm); print(f"     touché par {nm_} : {e:.2f} px (toutes zones {e2:.2f}) ({k} images)")
    # LECTEUR MIEUX NOURRI (29 déc.) : appris sur TOUTES les images de contact (moitié), lu sur l'autre moitié, détail par partie ; zone « touchée MAINTENANT » = appui plus fort
    # que la simple rémanence de l'image d'avant (lisible dans le flux du toucher), pour ne pas confondre avec un contact qui s'éteint
    prev = np.concatenate([np.zeros_like(ap[:, :1]), ap[:, :-1]], 1); now = ((ap > 0.5 * prev + 1e-4) | (ch > 0.5 * np.concatenate([np.zeros_like(ch[:, :1]), ch[:, :-1]], 1) + 1e-4)).reshape(len(K), -1).astype(np.float64)
    Fn = np.concatenate([K1, (now[:, :, None] * K1[:, None, :]).reshape(len(K), -1)], 1); ii = np.where(m_)[0]; h = len(ii) // 2; tr_, te_ = ii[:h], ii[h:]
    for lam in (1e-3, 1.0):
        W = np.linalg.solve(Fn[tr_].T @ Fn[tr_] + lam * np.eye(Fn.shape[1]), Fn[tr_].T @ Yo[tr_]); er = np.linalg.norm(Fn[te_] @ W - Yo[te_], axis=1) * H
        line = f"  LECTEUR MIEUX NOURRI (zones touchées maintenant, {h} images d'apprentissage, lissage {lam}) -> OBJET poussé : {er.mean():.2f} px"
        if "PART" in w: line += " | " + ", ".join(f"{nm_} {er[pt[te_] == v].mean():.2f}" for nm_, v in (("bras", 1), ("avant-bras", 2), ("main", 3)))
        print(line)
