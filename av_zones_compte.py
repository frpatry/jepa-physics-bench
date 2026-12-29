import sys, types, numpy as np
sys.path.insert(0, ".")
class _F(types.ModuleType):
    def __getattr__(s, k):
        if k.startswith("__"): raise AttributeError(k)
        if s.__name__ + "." + k in sys.modules: return sys.modules[s.__name__ + "." + k]
        return type(k, (), {"__init__": lambda self, *a, **kw: None, "__call__": lambda self, *a, **kw: (a[0] if a and callable(a[0]) else self)})
for nm in ("torch", "torch.nn", "torch.nn.functional", "torch.utils", "torch.utils.data", "lejepa", "torch.optim"): sys.modules[nm] = _F(nm)
from av_bras0 import gen_bras_stage
H, T, NF = 32, 16, 2000
for tron, nmain in ((4, 4), (16, 4), (4, 16), (16, 16), (32, 32)):
    ws = [gen_bras_stage(200, "0e", T, H, seed=4242 + c, echo=0.5, damp=0.5, calm=0.3, sens=2, tron=tron, nmain=nmain) for c in range(NF // 200)]; w = {k: np.concatenate([x[k] for x in ws]) for k in ("POS", "PART", "PROP", "TOUCH")}
    n = len(w["POS"]); POS, TCH, PA = w["POS"], w["TOUCH"], w["PART"]; Pr = w["PROP"].reshape(n * T, -1).astype(np.float64); a0 = Pr[:, 0] * np.pi - np.pi; a1 = a0 + Pr[:, 1] * np.pi
    K1 = np.stack([np.ones(n * T), np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1), Pr[:, 4], Pr[:, 5]], 1); ap = TCH[:, :, 1::2]; nz = ap.shape[-1]
    # UN contact à la fois : images où il touche exactement UN objet, et zone = celle dont l'appui vient d'être posé (plus fort que la rémanence)
    prev = np.concatenate([np.zeros_like(ap[:, :1]), ap[:, :-1]], 1); now = (ap > 0.5 * prev + 1e-4).reshape(n * T, nz).astype(np.float64)
    one = ((PA > 0).sum(-1) == 1).ravel() & (now.sum(1) == 1); k = PA.reshape(n * T, -1).argmax(1); Y = np.nan_to_num(POS.reshape(n * T, -1, 2)[np.arange(n * T), k]).astype(np.float64); pt = PA.reshape(n * T, -1).max(1)
    F = (now[:, :, None] * K1[:, None, :]).reshape(n * T, -1); ii = np.where(one)[0]; h = len(ii) // 2; tr, te = ii[:h], ii[h:]
    W = np.linalg.solve(F[tr].T @ F[tr] + 1e-2 * np.eye(F.shape[1]), F[tr].T @ Y[tr]); er = np.linalg.norm(F[te] @ W - Y[te], axis=1) * H
    print(f"bras/avant-bras en {tron:2d} tronçons, main en {nmain:2d} secteurs ({nz:3d} zones) | objet touché (un seul contact, {h} images d'apprentissage) : {er.mean():.2f} px | par le bras {er[pt[te] == 1].mean():.2f}, l'avant-bras {er[pt[te] == 2].mean():.2f}, la main {er[pt[te] == 3].mean():.2f}", flush=True)
