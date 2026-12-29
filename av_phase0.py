"""
PHASE 0 « MES MAINS » — ENTRAÎNEUR (monde : av_world0.py ; fondements : recherche_bebe_mains.md).

Architecture (règle validée avec l'user : ce qui est RESSENTI -> encodeur ; ce qui est VOULU -> prédicteur seulement) :
  - ENCODEUR des 4 sens (vue 64 patches/frame, ouïe 1 token/frame stéréo explicite, toucher 1 token/frame = peau 4 côtés,
    sens du bras 1 token/frame), chacun traité à part (sep) — la FUSION se fait dans le prédicteur ;
  - PRÉDICTEUR conditionné par la COMMANDE (copie d'efférence) DÈS LE DÉPART (style PLDM / SPR, pas après coup) :
    contexte (sens visibles) + commandes de TOUTES les frames (le futur = gestes prévus) -> latents des sens cachés ;
  - masques : tube / bloc de vision, FUTUR de tous les sens (imaginer la vue, le son, le toucher, le bras), un SENS ENTIER
    deviné par les autres (cross-modal), et parfois un sens retiré du contexte ;
  - CONTINGENCE : « deviner son geste en VOYANT l'avant et l'après » (modèle inverse sur la VISION seule — le sens du bras
    contient le déplacement, il ne doit pas servir de raccourci) ; combiné au JEPA (seul, il rend aveugle au passif) ;
  - cible EMA + SIGReg léger + lr cosinus (recette stable du run SL).
Curriculum : 0a bras -> 0b mains -> 0c contingence -> 0d contact -> 0e distance (budgets en pas), avec RAPPEL (30 % du lot
tiré des étapes déjà vécues) ; la VUE du bébé (flou uniforme, gris, contraste) mûrit pendant chaque étape vers la suivante.

EXAMENS (zéro étiquette sauf l'instrument 6) :
  1 ÉCOUTE SES GESTES : imaginer le futur avec SES commandes vs celles d'une autre séquence (+ % d'erreur si on ment) ;
  2 RUBAN COUPÉ : le mobile cesse de répondre -> surprise ? ; RETARD de 3 frames (Bahrick & Watson) -> surprise ?
  3 VU ICI, SENTI LÀ : sens du bras d'une autre séquence -> surprise ?
  4 CONTACT VU MAIS PAS SENTI : toucher effacé pendant un contact -> surprise ?
  5 SAIT CE QU'IL A FAIT : R² du geste deviné par la vision (modèle inverse) ;
  6 INSTRUMENT : sonde ridge exacte, position de la main et d'un objet (% de la largeur ; pixels bruts en repère).

  python av_phase0.py --total 60000 --ckpt /content/drive/MyDrive/jepa_runs/phase0.pt     # Colab A100
"""
import argparse, copy, math, os, time
import multiprocessing as mp
from collections import deque
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from av_jepa import NB, tube_masks, _layer_masked
from av_dev import blur
from av_dev_long import stereo
from av_world0 import gen_world0 as _gen_world0, VIEW
from av_bras0 import gen_bras_stage
BRAS_KW = {}                                                           # --bras 2 (29 déc. 2026) : réglages des NOUVEAUX SENS du bras (sens=2, nmain=16), appliqués à tous les mondes fabriqués ici (examens compris)
BRAS = False                                                           # --bras 1 (25 déc. 2026, conception_bras.md) : le monde est « mon bras » (av_bras0) au lieu de la main qui flotte

def gen_world0(n, stage="0a", T=16, H=32, seed=0, **kw):
    return gen_bras_stage(n, stage, T, H, seed=seed, **{**BRAS_KW, **kw}) if BRAS else _gen_world0(n, stage, T, H, seed=seed, **kw)
from vjepa import _idx, _gather, sigreg

T, H = 16, 32
ORDER = ["0a", "0b", "0c", "0d", "0e"]
CRIT = {"0a": ("il écoute ses gestes par le bras (erreur en plus si on ment sur ses gestes)", "geste_bras", 0.5), "0b": ("vu ici = senti là (surprise)", "bras", 0.9),   # critères de passage (bébé v2)
        "0c": ("geste deviné par la vue (R²)", "inverse_r2", 0.5), "0d": ("contact vu mais pas senti (surprise)", "toucher", 0.8)}
SENS = ("vue", "ouïe", "toucher", "bras")
KEYS = ("X", "A", "TOUCH", "PROP", "CMD")

# ---------------------------------------------------------------- modèle
class Enc4(nn.Module):
    """encodeur des 4 SENS (la commande n'y entre JAMAIS). Indices : vue [0,nv), ouïe [nv,nv+T), toucher, bras.
    sep : attention à l'intérieur d'un sens seulement (la fusion = le prédicteur).
    nreg > 0 : CASES RÉSUMÉ (« registres », Darcet et al. 2024) — nreg cases apprises SANS endroit, ajoutées à la vue : elles lisent
    toute l'image et ne sont jamais corrigées vers un coin ; rendues seulement avec regs=True (pour l'imagination).
    reg_frame : cases résumé PAR IMAGE — nreg cases pour CHAQUE image t (avec son temps), qui ne lisent QUE les cases de l'image t
    (D7, une seule série pour la séquence : elle pouvait résumer aussi l'avenir visible -> raccourci absent quand on planifie)."""
    def __init__(s, din, d, nv, T, nl, nh, sep=True, lv=0, nreg=0, reg_frame=False):
        super().__init__()
        s.din, s.nv, s.T, s.sep, s.lv, s.nreg, s.reg_frame = list(din), nv, T, sep, lv, nreg, reg_frame   # lv > 0 : on peut aussi rendre la sortie de l'ÉTAGE lv (pyramide à 2 étages)
        if nreg: s.reg = nn.Parameter(torch.randn(nreg, d) * 0.02)
        if nreg and reg_frame: s.reg_t = nn.Embedding(T, d)
        s.inp = nn.ModuleList([nn.Linear(k, d) for k in din]); s.mod = nn.Embedding(4, d); s.pos = nn.Embedding(nv + 3 * T, d)
        layer = nn.TransformerEncoderLayer(d, nh, d * 2, batch_first=True, activation="gelu", dropout=0.0)
        s.tr = nn.TransformerEncoder(layer, nl); s.ln = nn.LayerNorm(d)
        s.loc, s.loc_layers, s.loc_t = 0, 2, 99                      # ŒIL LOCAL (--loc, 11 déc. 2026) : réglé après construction (cfg), copié dans l'œil-cible
        s.loc_tgt = -1                                                 # CIBLE LOCALE (--loc_tgt, option 2) : rayon de l'ŒIL-CIBLE seulement (-1 = comme --loc)
        s.register_buffer("is_tgt", torch.zeros((), dtype=torch.uint8))   # 1 dans l'œil-cible (enregistré avec ses poids ; l'EMA ne touche que les paramètres)
    def _load_from_state_dict(s, sd, prefix, *args, **kw):
        if prefix + "is_tgt" not in sd: sd[prefix + "is_tgt"] = s.is_tgt.clone()   # anciens instantanés : pas de marque
        super()._load_from_state_dict(sd, prefix, *args, **kw)
    def loc_now(s): return s.loc_tgt if (int(s.is_tgt) and s.loc_tgt >= 0) else s.loc
    def _fwd_loc(s, x, md, idx, levels):
        """ŒIL LOCAL (--loc R, 11 déc. 2026 ; leçon d'octobre : v7 « strict », portée limitée) : une case de vue n'écoute que les cases à ≤ R cases d'elle
        dans les --loc_layers premières couches, puis plus qu'ELLE-MÊME (à travers le temps, ≤ --loc_t images) -> portée totale R × loc_layers cases ;
        les autres sens restent comme avant (séparés si sep). La case ne peut décrire que son voisinage : l'objet habite ses cases."""
        npf = s.nv // s.T; nP = int(round(npf ** 0.5)); isv = idx < s.nv; cell, fr = idx % npf, idx // npf
        ry, rx = cell // nP, cell % nP
        dyx = torch.maximum((ry.unsqueeze(2) - ry.unsqueeze(1)).abs(), (rx.unsqueeze(2) - rx.unsqueeze(1)).abs())
        vv = isv.unsqueeze(2) & isv.unsqueeze(1); near_t = (fr.unsqueeze(2) - fr.unsqueeze(1)).abs() <= s.loc_t
        base = (md.unsqueeze(2) == md.unsqueeze(1)) if s.sep else torch.ones_like(vv)
        mk = lambda R: (base & (~vv | ((dyx <= R) & near_t))).unsqueeze(1)
        m_loc, m_self = mk(s.loc_now()), mk(0); low = None
        for i, L in enumerate(s.tr.layers):
            x = _layer_masked(L, x, m_loc if i < s.loc_layers else m_self)
            if i + 1 == s.lv: low = x
        return (s.ln(x), low) if levels else s.ln(x)
    def modality(s, idx): return (idx >= s.nv).long() + (idx >= s.nv + s.T).long() + (idx >= s.nv + 2 * s.T).long()
    def run(s, x, allow=None):
        """les étages un par un -> (sortie du haut, sortie de l'étage lv ou None)."""
        low = None
        for i, L in enumerate(s.tr.layers):
            x = L(x) if allow is None else _layer_masked(L, x, allow)
            if i + 1 == s.lv: low = x
        return x, low
    def forward(s, tok, idx, levels=False, regs=False):
        md = s.modality(idx); e = 0
        for k, lin in enumerate(s.inp): e = e + (md == k).unsqueeze(-1) * lin(tok[..., :s.din[k]])
        x = e + s.mod(md) + s.pos(idx)
        assert not ((s.loc > 0 or s.loc_tgt > 0) and s.nreg), "œil local : sans cases résumé"
        if s.nreg:                                                     # CASES RÉSUMÉ en tête, comptées comme de la vue (même groupe d'attention)
            vis = None
            if s.reg_frame:                                            # une série par IMAGE : la case résumé de l'image t ne lit que l'image t
                rf = torch.arange(s.T, device=x.device).repeat_interleave(s.nreg); R = len(rf)
                rx = s.reg.repeat(s.T, 1) + s.reg_t(rf)
                fr = torch.cat([rf.expand(len(x), -1), torch.where(idx < s.nv, idx // (s.nv // s.T), -1)], 1)
                isr = torch.zeros_like(fr, dtype=torch.bool); isr[:, :R] = True
                vis = (~isr.unsqueeze(2)) | (fr.unsqueeze(2) == fr.unsqueeze(1))      # (B, N, N) : requête résumé -> clés de SON image seulement
            else: R = s.nreg; rx = s.reg
            x = torch.cat([(rx + s.mod.weight[0]).to(x.dtype).expand(len(x), -1, -1), x], 1)
            md = torch.cat([torch.zeros_like(md[:, :1]).expand(-1, R), md], 1)
            out = s._fwd(x, md, levels, vis)
            top, low = out if levels else (out, None)
            res = (top[:, R:], low[:, R:]) if levels else top[:, R:]
            return (res, top[:, :R]) if regs else res
        if s.loc_now() > 0: return s._fwd_loc(x, md, idx, levels)
        return s._fwd(x, md, levels)
    def _fwd(s, x, md, levels, vis=None):
        if vis is not None and not s.sep:
            top, low = s.run(x, vis.unsqueeze(1))
            return (s.ln(top), low) if levels else s.ln(top)
        if not s.sep:
            top, low = s.run(x) if levels else (s.tr(x), None)
            return (s.ln(top), low) if levels else s.ln(top)
        cnt = [(md == k).sum(1) for k in range(4)]
        if all(bool((c == c[0]).all()) for c in cnt):          # indices triés -> sens contigus : une passe par sens (rapide)
            out, lows, j = [], [], 0
            for c in cnt:
                c = int(c[0])
                if c:
                    al = vis[:, j:j + c, j:j + c].unsqueeze(1) if vis is not None and j == 0 and bool((md[:, 0] == 0).all()) else None   # bloc vue (+ résumés)
                    if levels: t_, l_ = s.run(x[:, j:j + c], al); out.append(t_); lows.append(l_)
                    else: out.append(s.tr(x[:, j:j + c]) if al is None else s.run(x[:, j:j + c], al)[0])
                    j += c
            return (s.ln(torch.cat(out, 1)), torch.cat(lows, 1)) if levels else s.ln(torch.cat(out, 1))
        allow = (md.unsqueeze(2) == md.unsqueeze(1))
        if vis is not None: allow = allow & vis
        top, low = s.run(x, allow.unsqueeze(1))
        return (s.ln(top), low) if levels else s.ln(top)

class PredAC(nn.Module):
    """prédicteur conditionné par la VOLONTÉ : [contexte | commandes des T frames | requêtes] -> latents des requêtes.
    resid (run 2) : prédiction = DERNIER latent VU de la même case (même sens, frame la plus récente ≤ cible, normalisé)
    + changement (tête zéro-init) — run 1 : l'imagination PERDAIT l'objet, même immobile (diag av_plan0 --obj_diag)."""
    def __init__(s, d, ntok, T, nl, nh, resid=False, nv=0, npf=1, causal=False):
        super().__init__()
        s.resid, s.causal = resid, causal
        if resid or causal:                                            # case (0..npf-1 vue, npf ouïe, npf+1 toucher, npf+2 bras) et frame de chaque token
            idx = torch.arange(ntok); cell = torch.where(idx < nv, idx % npf, npf + (idx - nv) // T); fr = torch.where(idx < nv, idx // npf, (idx - nv) % T)
            s.register_buffer("cell_of", cell, persistent=False); s.register_buffer("frame_of", fr, persistent=False); s.ncell = npf + 3
        s.mask_token = nn.Parameter(torch.zeros(d)); s.pos = nn.Embedding(ntok, d); s.tpos = nn.Embedding(T, d)
        s.ec = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, nh, d * 2, batch_first=True, activation="gelu", dropout=0.0)
        s.tr = nn.TransformerEncoder(layer, nl); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, d)
    def base(s, ctx, ctx_idx, tgt_idx):
        """latent du contexte à la même case, frame visible la plus récente ≤ frame cible (0 si aucune)."""
        B, kc, d = ctx.shape; Tn = s.tpos.num_embeddings; b_ = torch.arange(B, device=ctx.device)[:, None]
        pos = torch.full((B, s.ncell, Tn), -1, dtype=torch.long, device=ctx.device)
        pos[b_, s.cell_of[ctx_idx], s.frame_of[ctx_idx]] = torch.arange(kc, device=ctx.device).expand(B, -1)
        fr_ = torch.arange(Tn, device=ctx.device).expand_as(pos); last = torch.where(pos >= 0, fr_, -1).cummax(-1).values
        q = torch.gather(pos, 2, last.clamp_min(0)); q = torch.where(last >= 0, q, -1)[b_, s.cell_of[tgt_idx], s.frame_of[tgt_idx]]
        z = F.layer_norm(torch.gather(ctx.detach(), 1, q.clamp_min(0).unsqueeze(-1).expand(-1, -1, d)).float(), (d,))   # base SANS gradient (run 2a : effondrement)
        return z * (q >= 0).unsqueeze(-1)
    def forward(s, ctx, tgt_idx, cmd, ctx_idx=None, ret_ctx=False, ret_low=False):
        c = s.ec(cmd) + s.tpos.weight[:cmd.size(1)]; tg = s.mask_token + s.pos(tgt_idx)
        x = torch.cat([ctx, c, tg], 1)
        if s.causal:                                                   # LE GESTE SEULEMENT JUSQU'À L'INSTANT PRÉDIT : une cible de l'image f ne reçoit
            assert ctx_idx is not None and ctx_idx.size(1) == ctx.size(1), "prédicteur causal : passer ctx_idx (sans cases résumé)"   # que les gestes 0..f
            B, nc, nt, Tc = ctx.size(0), ctx.size(1), tgt_idx.size(1), cmd.size(1)
            fr = torch.cat([s.frame_of[ctx_idx].expand(B, -1), torch.arange(Tc, device=x.device).expand(B, -1), s.frame_of[tgt_idx].expand(B, -1)], 1)
            kd = torch.cat([torch.zeros(nc), torch.ones(Tc), torch.full((nt,), 2.0)]).to(x.device)    # 0 contexte, 1 geste, 2 requête
            qk, kk, early = kd[:, None], kd[None, :], fr.unsqueeze(1) <= fr.unsqueeze(2)              # early[b, q, k] : image de k ≤ image de q
            allow = (kk == 0) | ((kk == 1) & (qk >= 1) & early) | ((kk == 2) & (qk == 2) & early)       # le contexte ne lit que le contexte
            for L in s.tr.layers: x = _layer_masked(L, x, allow.unsqueeze(1))
        else: x = s.tr(x)
        out = s.head(s.ln(x[:, -tgt_idx.size(1):]))
        if ret_low: return out, s.head_low(s.ln(x[:, -tgt_idx.size(1):]))     # PYRAMIDE : prédiction de l'étage bas (fin, local)
        if s.resid:
            assert ctx_idx is not None, "prédicteur résiduel : passer ctx_idx"
            out = s.base(ctx, ctx_idx, tgt_idx) + out
        if ret_ctx: return out, s.head(s.ln(x[:, :ctx.size(1)]))     # sorties aux cases VISIBLES (même tête ; perte de contexte)
        return out

class SplitPred(nn.Module):
    """CORPS / MONDE séparés (conception_corps_monde.md ; Wolpert 1998, Spelke 1990) — même interface que PredAC.
    CORPS (« cervelet ») : sens du bras connus + COMMANDES -> latents du bras de chaque frame (modèle direct) ; il ne voit pas l'image.
    ÉTAT DU CORPS : les 4 nombres du bras (position, vitesse) lus dans le latent du bras — RÉELS pour les frames connues,
    PRÉDITS par le corps pour les autres (ou fournis : body_real, le bras réellement senti, à l'entraînement).
    MONDE : vue + ouïe + toucher du contexte + état du corps -> vue, ouïe, toucher cachés ; il ne reçoit JAMAIS la commande
    ni le latent du bras : la main vue se dessine depuis l'état du corps, un objet ne peut bouger que par CONTACT."""
    def __init__(s, d, nv, npf, T, nl, nh, bl=2):
        super().__init__(); s.nv, s.npf, s.T = nv, npf, T
        mk = lambda n: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, nh, d * 2, batch_first=True, activation="gelu", dropout=0.0), n)
        s.b_missing = nn.Parameter(torch.zeros(d)); s.b_cmd = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d)); s.b_t = nn.Embedding(T, d)
        s.b_tr = mk(bl); s.b_ln = nn.LayerNorm(d); s.b_head = nn.Linear(d, d)
        s.read = nn.Linear(d, 4)                                               # latent du bras -> les 4 nombres du bras
        s.mask_token = nn.Parameter(torch.zeros(d)); s.pos = nn.Embedding(nv + 3 * T, d); s.w_t = nn.Embedding(T, d)
        s.w_body = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        s.w_tr = mk(nl); s.w_ln = nn.LayerNorm(d); s.w_head = nn.Linear(d, d)
    def md_fr(s, idx):
        nv, T = s.nv, s.T; md = (idx >= nv).long() + (idx >= nv + T).long() + (idx >= nv + 2 * T).long()
        return md, torch.where(idx < nv, idx // s.npf, (idx - nv) % T)
    def body(s, ctx, ctx_idx, cmd):
        """-> latents du bras prédits (B,T,d), état du corps (B,T,4) (lu : réel si la frame est connue, sinon prédit), connues (B,T)."""
        B, _, d = ctx.shape; T = s.T; md, fr = s.md_fr(ctx_idx)
        slot = s.b_missing.expand(B, T, d).clone(); known = torch.zeros(B, T, dtype=torch.bool, device=ctx.device)
        bi, ji = torch.where(md == 3); slot[bi, fr[bi, ji]] = ctx[bi, ji].to(slot.dtype); known[bi, fr[bi, ji]] = True
        zb = s.b_head(s.b_ln(s.b_tr(slot + s.b_cmd(cmd[:, :T]) + s.b_t.weight[:T])))
        lat = torch.where(known.unsqueeze(-1), F.layer_norm(slot.float(), (d,)), F.layer_norm(zb.float(), (d,)))
        return zb, s.read(lat), known
    def forward(s, ctx, tgt_idx, cmd, ctx_idx=None, body_real=None):
        assert ctx_idx is not None, "prédicteur corps/monde : passer ctx_idx"
        zb, st, _ = s.body(ctx, ctx_idx, cmd)
        if body_real is not None: st = body_real                              # le bras réellement SENTI (entraînement)
        B, nt = ctx.size(0), tgt_idx.size(1); md_c, fr_c = s.md_fr(ctx_idx); md_t, fr_t = s.md_fr(tgt_idx)
        be = s.w_body(st.detach().to(ctx.dtype)); D = be.size(-1)        # (B,T,d) — l'état du corps de CHAQUE frame…
        at = lambda fr: torch.gather(be, 1, fr.clamp(0, s.T - 1).unsqueeze(-1).expand(-1, -1, D))
        # … ajouté à chaque case de cette frame (contexte et requêtes ; comme l'action collée à chaque patch dans DINO-WM) :
        # 16 jetons seuls étaient noyés parmi ~1000 -> le monde l'ignorait (rC0, examen 2d : faux corps -> main bouge de 0.02 px)
        x = torch.cat([ctx + at(fr_c).to(ctx.dtype), be + s.w_t.weight[:s.T], s.mask_token + s.pos(tgt_idx) + at(fr_t)], 1)
        pad = torch.cat([md_c == 3, torch.zeros(B, s.T + nt, dtype=torch.bool, device=ctx.device)], 1)   # le monde ne lit pas le latent du bras
        w = s.w_head(s.w_ln(s.w_tr(x, src_key_padding_mask=pad)[:, -nt:]))
        b = torch.gather(zb, 1, fr_t.clamp(0, s.T - 1).unsqueeze(-1).expand(-1, -1, zb.size(-1)))
        return torch.where((md_t == 3).unsqueeze(-1), b.to(w.dtype), w)

class InvHead(nn.Module):
    """CONTINGENCE : deviner son geste en VOYANT l'avant et l'après (patches de 2 frames consécutives -> commande)."""
    def __init__(s, d, npf, h=128):
        super().__init__()
        s.inp = nn.Linear(d, h); s.pos = nn.Parameter(torch.zeros(1, 2 * npf, h)); s.cls = nn.Parameter(torch.zeros(1, 1, h))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, batch_first=True, dropout=0.0, activation="gelu"), 1)
        s.out = nn.Linear(h, 2)
    def forward(s, z0, z1):
        x = s.inp(torch.cat([z0, z1], 1)) + s.pos
        return s.out(s.tr(torch.cat([s.cls.expand(len(x), -1, -1), x], 1))[:, 0])

class DiffHead(nn.Module):
    """CONTINGENCE, version DIFFÉRENCE : par patch [z_t − z_{t−1}, z_t] -> MLP -> moyenne -> commande.
    Diag av_inv_diag (instantané 0a 6k, latents gelés) : R² 0.73–0.75 vs 0.66 pour InvHead neuve (0.07 entraînée en conjoint)."""
    def __init__(s, d, npf, h=256):
        super().__init__(); s.pos = nn.Parameter(torch.zeros(1, npf, 2 * d)); s.mlp = nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Linear(h, h), nn.GELU()); s.out = nn.Linear(h, 2)
    def forward(s, z0, z1): return s.out(s.mlp(torch.cat([z1 - z0, z1], -1) + s.pos).mean(1))

class GoalHead(nn.Module):
    """GESTES MANQUANTS (idée user 2026-10-22, « à la JEPA : voici le but, remplis les gestes ») : MAINTENANT (vue de l'image t0 + bras senti à t0)
    + une IMAGE-BUT K images plus tard -> les K gestes qui y mènent. Appris sur son propre jeu : chaque séquence vécue = un exemple « comment aller
    de A à B » (réétiquetage après coup : HER / GCSL ; jeu libre : Lynch 2019). Sert au planificateur à PROPOSER des gestes que l'imagination vérifie.
    v2 (diag av_goal_diag) : latents NORMALISÉS à l'entrée (l'œil en ligne sort à grande échelle -> v1 restait constante, R² 0) et, par case,
    [but − maintenant, but, maintenant] (la différence case à case, comme la tête de contingence qui marche)."""
    def __init__(s, d, npf, kmax, h=192, nl=3):
        super().__init__()
        s.kmax = kmax; s.inp = nn.Linear(3 * d, h); s.inp_arm = nn.Linear(d, h); s.pos = nn.Parameter(torch.randn(1, npf + 1, h) * 0.02)
        s.q = nn.Parameter(torch.randn(1, kmax, h) * 0.02); s.kemb = nn.Embedding(kmax + 1, h)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, batch_first=True, dropout=0.0, activation="gelu"), nl); s.out = nn.Linear(h, 2)
    def forward(s, z_now, z_goal, z_arm, K):
        """z_now, z_goal (B, npf, d), z_arm (B, 1, d), K = nb de gestes jusqu'au but -> (B, kmax, 2) commandes (normalisées comme cmd) ; seules les K premières comptent."""
        n_ = lambda z: F.layer_norm(z.float(), (z.size(-1),)); zn, zg, za = n_(z_now), n_(z_goal), n_(z_arm)
        dt = s.inp.weight.dtype; B = len(zn)
        x = torch.cat([s.inp(torch.cat([zg - zn, zg, zn], -1).to(dt)), s.inp_arm(za.to(dt))], 1) + s.pos
        kk = K if torch.is_tensor(K) else torch.full((B,), int(K), dtype=torch.long, device=x.device)
        q = s.q.expand(B, -1, -1) + s.kemb(kk)[:, None]
        return s.out(s.tr(torch.cat([x, q], 1))[:, -s.kmax:])

def goal_encode(enc, tok, tok_goal, t0, K, nv, npf, T, fr_np):
    """« maintenant + but » vus ENSEMBLE par l'œil, dans l'ordre des sens (l'œil groupe les sens par blocs contigus) : le vrai passé (tous les sens
    jusqu'à t0) + la seule VUE de l'image t0+K prise dans tok_goal (p.ex. l'image SANS la main = but « objet seulement ») ; rien entre les deux.
    -> (vue de t0 (B, npf, d), vue du but (B, npf, d), bras à t0 (B, 1, d))."""
    gi_np = np.arange((t0 + K) * npf, (t0 + K + 1) * npf); ci_np = np.sort(np.concatenate([np.where(fr_np <= t0)[0], gi_np]))
    B = len(tok); ci = torch.from_numpy(ci_np).to(tok.device).expand(B, -1)
    tm = tok.clone(); tm[:, gi_np] = tok_goal[:, gi_np]
    z = enc(torch.gather(tm, 1, ci.unsqueeze(-1).expand(-1, -1, tm.size(-1))), ci)
    pos = lambda idx: torch.from_numpy(np.searchsorted(ci_np, idx)).to(tok.device)
    return z[:, pos(np.arange(t0 * npf, (t0 + 1) * npf))], z[:, pos(gi_np)], z[:, pos(np.array([nv + 2 * T + t0]))]

class MoveHead(nn.Module):
    """SENS DU MOUVEMENT lu dans les latents : par case, [latent − latent de la même case à l'image d'avant, latent] -> « ça bouge ici » (logit).
    frozen : la tête juge sans apprendre (appliquée aux latents IMAGINÉS : le gradient ne va qu'à l'imagination)."""
    def __init__(s, d, h=256):
        super().__init__(); s.a = nn.Linear(2 * d, h); s.b = nn.Linear(h, 1)
    def forward(s, cur, prev, frozen=False):
        w = (lambda x: x.detach()) if frozen else (lambda x: x); x = torch.cat([cur - prev, cur], -1).float()
        return F.linear(F.gelu(F.linear(x, w(s.a.weight), w(s.a.bias))), w(s.b.weight), w(s.b.bias)).squeeze(-1)

class FlowHead(nn.Module):
    """OÙ ÇA VA (--flow_w) lu dans les latents : par case, [latent − latent de la même case à l'image d'avant, latent] -> déplacement (dx, dy) du contenu de la case
    (unités de 4 px). frozen : la tête juge sans apprendre (latents IMAGINÉS : le gradient ne va qu'à l'imagination)."""
    def __init__(s, d, h=256):
        super().__init__(); s.a = nn.Linear(2 * d, h); s.b = nn.Linear(h, 2)
    def forward(s, cur, prev, frozen=False):
        w = (lambda x: x.detach()) if frozen else (lambda x: x); x = torch.cat([cur - prev, cur], -1).float()
        return F.linear(F.gelu(F.linear(x, w(s.a.weight), w(s.a.bias))), w(s.b.weight), w(s.b.bias))

class Baby0(nn.Module):
    def __init__(s, din, nv, npf, d, nl, nh, pl, sep, inv_head="attn", resid=False, std_tgt=False, split=False, levels=0, regs=0, reg_frame=False, causal=False, goal_k=0, mv=0, co=0, fl=0, oi=0, bras=0):
        super().__init__(); s.mv = bool(mv); s.nv = nv
        if oi:                                                         # BÉBÉ v2 (14 nov. 2026) : l'IMAGINATION PAR OBJET, PAS À PAS, À TOUS LES SENS fait partie du bébé (un seul modèle)
            from av_objimag import ObjImag; s.oi = ObjImag(d, int(round(npf ** 0.5)), T, senses=1, v2=int(oi >= 2), ntch=16 if bras else 8, bras=int(bras))   # oi = 2 : brouillon « bouge / ne bouge pas » + niveaux de fiabilité
        if fl: s.fl_head = FlowHead(d)                                # OÙ ÇA VA (--flow_w) : le déplacement par case relu dans les latents
        if co:                                                         # MOUVEMENT COMMUN (--comove_w) : projection où deux cases du MÊME objet se ressemblent
            s.co_proj = nn.Linear(d, 64); s.co_s = nn.Parameter(torch.tensor(math.log(5.0))); s.co_b = nn.Parameter(torch.zeros(()))
        s.levels = levels; s.enc = Enc4(din, d, nv, T, nl, nh, sep, lv=levels, nreg=regs, reg_frame=reg_frame)
        assert not (regs and (levels or split or resid)), "cases résumé : prédicteur unique non résiduel, sans pyramide"
        s.pred = SplitPred(d, nv, npf, T, pl, nh) if split else PredAC(d, nv + 3 * T, T, pl, nh, resid, nv, npf, causal)
        assert not (causal and (split or regs)), "prédicteur causal : prédicteur unique, sans cases résumé"
        assert not (split and resid), "corps/monde : pas de prédicteur résiduel"
        if resid: nn.init.zeros_(s.pred.head.weight); nn.init.zeros_(s.pred.head.bias)   # départ = « rien ne change »
        s.inv = DiffHead(d, npf) if inv_head == "diff" else InvHead(d, npf)
        if goal_k: s.goal = GoalHead(d, npf, goal_k)                  # GESTES MANQUANTS vers une image-but (--goal_w)
        if std_tgt: s.register_buffer("tstd", torch.ones(4, d))       # écart-type courant des latents CIBLES par sens et par dimension
        if mv:                                                         # SENS DU MOUVEMENT (--move_w) : l'imagination ENTEND « ça bouge ici » ; la tête le relit dans les latents
            assert not (levels or regs or split or resid), "sens du mouvement : prédicteur unique non résiduel, sans pyramide ni cases résumé"
            s.mv_in = nn.Parameter(torch.randn(d) * 0.02); s.mv_head = MoveHead(d)
        if levels:                                                     # PYRAMIDE À 2 ÉTAGES : l'imagination reçoit l'étage bas (fin) + le haut (résumé)
            assert not split, "pyramide : prédicteur unique seulement"
            s.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)); s.pred.head_low = nn.Linear(d, d)
    def context(s, tok, idx):
        """ce que reçoit l'IMAGINATION : la sortie de l'œil (+ ses CASES RÉSUMÉ en fin), ou (pyramide) la fusion de l'étage bas et du haut."""
        if s.enc.nreg: return torch.cat(s.enc(tok, idx, regs=True), 1)
        if not s.levels: z = s.enc(tok, idx); return s.hear(z, tok, idx) if s.mv else z
        top, low = s.enc(tok, idx, levels=True); d = top.size(-1)
        return s.fuse(torch.cat([F.layer_norm(top, (d,)), F.layer_norm(low, (d,))], -1))

    def hear(s, z, tok, idx):
        """ajoute aux cases de VUE où ça vient de bouger (carte portée par la dernière colonne des jetons, cf. to_tok0) le vecteur appris « ça bouge ici »."""
        return z + ((idx < s.nv).unsqueeze(-1) * tok[..., -1:]).to(z.dtype) * s.mv_in.to(z.dtype)

def baby_from_cfg(cfg, dev):
    """reconstruit le bébé d'un instantané (toutes options) — pour les scripts d'examen / de planification.
    Fixe aussi la longueur des séquences du module (T) à celle de l'instantané."""
    global T; T = int(cfg.get("T", 16)); P = cfg["P"]; npf = (H // P) ** 2
    b_ = Baby0(cfg["din"], T * npf, npf, cfg["d"], cfg["nl"], cfg["nh"], cfg["pred_layers"], bool(cfg["sep"]), cfg.get("inv_head", "attn"),
                 bool(cfg.get("resid", 0)), bool(cfg.get("std_tgt", 0)), bool(cfg.get("split", 0)), int(cfg.get("levels", 0)), int(cfg.get("regs", 0)), bool(cfg.get("reg_frame", 0)), bool(cfg.get("causal", 0)), int(cfg.get("goal_k", 0)), int(cfg.get("mv", 0)), int(cfg.get("co", 0)), int(cfg.get("fl", 0)), int(cfg.get("oi", 0)), int(cfg.get("bras", 0))).to(dev)
    b_.enc.loc, b_.enc.loc_layers, b_.enc.loc_t, b_.enc.loc_tgt = int(cfg.get("loc", 0)), int(cfg.get("loc_layers", 2)), int(cfg.get("loc_t", 99)), int(cfg.get("loc_tgt", -1))   # ŒIL LOCAL (l'œil-cible, copié puis rechargé, porte is_tgt = 1)
    return b_

# ---------------------------------------------------------------- données -> tokens
def layout(nv, npf):
    md = np.zeros(nv + 3 * T, int); md[nv:] = 1 + np.arange(3 * T) // T
    fr = np.concatenate([np.arange(nv) // npf, np.tile(np.arange(T), 3)]); return md, fr

def view_at(stage, f):
    """vue du bébé à l'intérieur d'une étape : mûrit de VIEW[étape] vers VIEW[étape suivante] (f = avancement 0..1)."""
    nxt = ORDER[min(ORDER.index(stage) + 1, len(ORDER) - 1)]
    return {k: (1 - f) * VIEW[stage][k] + f * VIEW[nxt][k] for k in VIEW[stage]}

def move_map(X, thr, P):
    """X (B, T, H, H, 3) dans [0, 1] -> (B, T, cases) : 1 là où un pixel de la case a changé de plus de thr depuis l'image d'avant (0 à la 1re image).
    Ses propres pixels seulement (sa main comprise) : aucune étiquette, valable sur vraie vidéo."""
    B, T_ = X.shape[:2]; nP = X.size(2) // P; dX = (X[:, 1:] - X[:, :-1]).abs().amax(-1)
    mv = (dX.reshape(B, T_ - 1, nP, P, nP, P).amax((3, 5)) > thr).float().reshape(B, T_ - 1, nP * nP)
    return torch.cat([torch.zeros_like(mv[:, :1]), mv], 1)

def flow_cells(X, P, R=4, thr=0.5):
    """MOUVEMENT COMMUN (--comove_w) : déplacement de chaque case de t à t+1 par APPARIEMENT DE BLOCS sur ses pixels (aucune étiquette, valable sur vraie vidéo).
    X (B, T, H, H, 3) dans [0, 1] -> par transition t -> t+1 (B, T-1, cases) : fl (déplacement en px, 2), mov (la case bouge, déplacement SÛR : pas d'ambiguïté
    d'ouverture), still (case TEXTURÉE immobile : un décalage la changerait, donc sûre de ne pas bouger), chg (la case a changé)."""
    B, T_, H_ = X.shape[:3]; nP = H_ // P; BT = B * (T_ - 1)
    a_ = X[:, :-1].permute(0, 1, 4, 2, 3).reshape(BT, 3, H_, H_); b_ = F.pad(X[:, 1:].permute(0, 1, 4, 2, 3).reshape(BT, 3, H_, H_), (R,) * 4, mode="replicate")
    ds = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]; D = torch.tensor(ds, device=X.device, dtype=torch.float32)
    cost = torch.stack([F.avg_pool2d((a_ - b_[:, :, R + dy:R + dy + H_, R + dx:R + dx + H_]).abs().sum(1, keepdim=True), P)[:, 0] * (P * P) for dy, dx in ds], -1)
    cost = cost.reshape(B, T_ - 1, nP * nP, len(ds)); i0 = ds.index((0, 0)); c0 = cost[..., i0]
    best, bi = cost.min(-1); cheb = (D[:, None] - D[None]).abs().amax(-1)
    cfar = cost.masked_fill(cheb[bi] <= 1, float("inf")).min(-1).values         # meilleur coût LOIN du meilleur déplacement : sinon ambigu
    cnz = cost.masked_fill(torch.arange(len(ds), device=X.device) == i0, float("inf")).min(-1).values
    chg = c0 > thr; mov = chg & (bi != i0) & (best < 0.5 * c0) & (cfar > 2 * best + thr)
    still = (c0 < 0.1 * thr) & (cnz > thr)
    return D[bi], mov, still, chg

def to_tok0(b, st, v, P, dev):
    """lot -> tokens (B, nv + 3T, W) [vue | ouïe | toucher | bras] et commandes (B, T, 2) — normalisés."""
    X = b["X"].to(dev, non_blocking=True).float() / 255.0; B = X.size(0); nP = H // P
    X = blur(X, v["sigma"]); X = (1 - v["gray"]) * X + v["gray"] * X.mean(-1, keepdim=True)
    mu = X.mean((2, 3, 4), keepdim=True); X = (mu + (X - mu) * v["contrast"]).clamp(0, 1)
    vis = X.reshape(B, T, nP, P, nP, P, 3).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, T * nP * nP, P * P * 3); nv = vis.size(1)
    a = (stereo(b["A"].to(dev).float()).reshape(B, T, -1) - st["amu"]) / st["asd"]
    tch = b["TOUCH"].to(dev).float() / st["tsd"]; pr = b["PROP"].to(dev).float(); br = bool(st.get("bras"))
    pr = torch.cat([(pr[..., :1] - 0.5) * 2, pr[..., 1:2], pr[..., 2:4] / 0.1, pr[..., 4:]], -1) if br else torch.cat([(pr[..., :2] - 0.5) * 2, pr[..., 2:] / 0.05], -1)   # bras : (angle épaule, angle coude, vitesses d'angle)
    tok = torch.zeros(B, nv + 3 * T, a.size(-1), device=dev)
    tok[:, :nv, :vis.size(-1)] = vis; tok[:, nv:nv + T] = a; tok[:, nv + T:nv + 2 * T, :tch.size(-1)] = tch; tok[:, nv + 2 * T:, :pr.size(-1)] = pr      # bras 2 : 6 valeurs (angles, vitesses d'angle, où est son corps)
    if st.get("mv"): tok[:, :nv, -1] = move_map(X, st["mv"], P).reshape(B, nv)   # SENS DU MOUVEMENT : dernière colonne des jetons de vue (l'œil ne la lit pas, cf. Baby0.hear)
    return tok, b["CMD"].to(dev).float() / (0.1 if br else 0.05)

def to_np(ws):
    cat = lambda k: np.concatenate([w[k] for w in ws])
    out = dict(X=(cat("X") * 255).round().astype(np.uint8), A=cat("A").astype(np.float16), TOUCH=cat("TOUCH"), PROP=cat("PROP"), CMD=cat("CMD"))
    if "XNH" in ws[0]: out["XNH"] = (cat("XNH") * 255).round().astype(np.uint8)        # image SANS sa main (but « objet seulement »)
    return out

def to_torch(w, sl=slice(None)): return {k: torch.from_numpy(np.ascontiguousarray(w[k][sl])) for k in KEYS + tuple(x for x in ("XNH",) if x in w)}

def _batch0(job):
    seed, mix, wkw = job
    return to_np([gen_world0(n, s_, T, H, seed=seed * 8 + j, **wkw) for j, (s_, n) in enumerate(mix) if n > 0])

class Stream:
    """lots NEUFS générés en parallèle (avance bornée) ; mélange = étape courante + RAPPEL des étapes déjà vécues."""
    def __init__(s, start, bs, workers, replay, prefetch=16, wkw=None):
        s.pool = mp.get_context("fork").Pool(workers); s.i, s.bs, s.replay, s.prefetch, s.stage, s.q = start, bs, replay, prefetch, "0a", deque()
        s.wkw = wkw or {}
    def mix(s):
        i = ORDER.index(s.stage); nr = int(round(s.bs * s.replay)) if i > 0 else 0; m = {s.stage: s.bs - nr}
        for j in range(nr): k = ORDER[(s.i + j) % i]; m[k] = m.get(k, 0) + 1
        return list(m.items())
    def next(s):
        while len(s.q) < s.prefetch: s.q.append(s.pool.apply_async(_batch0, ((10_000_000 + s.i, s.mix(), s.wkw),))); s.i += 1
        return {k: torch.from_numpy(v) for k, v in s.q.popleft().get().items()}

def masks0(B, nP, nv, rng, n_masks, touch=0, fut_share=0.0, touch_share=0.0, eyes_share=0.0, fut_max=0, solo_share=0.0):
    """[(contexte (B,N), cible (B,N))] — même nombre de tokens par ligne. touch > 0 : autant de tirages en plus
    « devine ce que tu SENS » (toucher entier deviné par la vue, l'ouïe, le bras et les gestes).
    eyes_share : part de la devinette « YEUX FERMÉS » (idée user) — il voit jusqu'à t0 puis plus rien, mais continue de SENTIR
    (toucher, bras) et d'ENTENDRE ; il doit imaginer ce qu'il VERRA en rouvrant les yeux -> obligé de se servir du toucher et du son.
    solo_share : part de la devinette « UN SEUL SENS » (principe user, 15 nov. 2026) — il ne perçoit QUE la vue, ou QUE l'ouïe, ou QUE le toucher, et devine tout le reste :
    un sens peut manquer, mais ce qu'il perçoit n'est jamais contredit (remplace la main effacée de l'image, qui montrait un objet poussé sans main)."""
    md, fr = layout(nv, nP * nP); N = len(md); pairs = []
    for _ in range(n_masks):
        if fut_share > 0:                                            # IMAGINER LA SUITE domine ; « DEVINE CE QUE TU SENS » garde sa part (touch_share)
            r_ = rng.random()
            st = "future" if r_ < fut_share else "touch" if r_ < fut_share + touch_share else "eyes" if r_ < fut_share + touch_share + eyes_share \
                else "solo" if r_ < fut_share + touch_share + eyes_share + solo_share else rng.choice(["tube", "vblock", "cross"] + ([] if touch_share > 0 else ["touch"] * touch))
        else: st = rng.choice(["tube", "vblock", "future", "future", "cross"] + ["touch"] * touch)
        tg = np.zeros((B, N), bool)
        if st == "touch": tg[:] = md == 2; pairs.append((~tg, tg)); continue
        if st == "solo":                                             # UN SEUL SENS perçu (vue, ouïe ou toucher) : il devine tous les autres
            cm = np.broadcast_to(md == rng.integers(0, 3), (B, N)).copy(); pairs.append((cm, ~cm)); continue
        if st == "eyes":                                             # YEUX FERMÉS après t0 : il sent et entend tout, il imagine ce qu'il verra
            t0 = rng.integers(3, T - 3); tg[:] = (md == 0) & (fr > t0) & ((fr <= t0 + fut_max) if fut_max else True)
            cm = ~tg & ((fr <= t0 + fut_max) if fut_max else True); pairs.append((cm, tg)); continue
        if st == "future":                                           # IMAGINER : tous les sens après t0, avec les gestes prévus
            t0 = rng.integers(3, T - 2); g_ = (fr > t0) & ((fr <= t0 + fut_max) if fut_max else True)   # HORIZON PLAFONNÉ (--fut_max) : t0+1 .. t0+K
            pairs.append((np.broadcast_to(fr <= t0, (B, N)).copy(), np.broadcast_to(g_, (B, N)).copy())); continue
        if st == "tube": tg[:, :nv] = tube_masks(B, T, nP, 0.5, 1, rng)[0].numpy()
        elif st == "vblock":
            for b in range(B): t0 = rng.integers(0, T - 2); tg[b] = (md == 0) & (fr >= t0) & (fr < t0 + 3)
        else: tg[:] = md == rng.integers(1, 4)                       # un SENS ENTIER deviné par les autres
        cm = ~tg
        if st != "cross" and rng.random() < 0.3: cm &= md != rng.integers(1, 4)   # un sens retiré du contexte
        pairs.append((cm, tg))
    return pairs

# ---------------------------------------------------------------- examens
@torch.no_grad()
def errs(m, tgt, b, st, v, P, ctx_m, tgt_m, dev, d, b_tgt=None, lie=False, bs=50):
    """erreur L1 (n, kt) du prédicteur (contexte ctx_m + commandes) face aux latents cibles (EMA, séquence complète) ;
    b_tgt : séquence dont on encode la cible (violation d'attente) ; lie : commandes d'une AUTRE séquence."""
    ci0, ti0 = torch.from_numpy(np.where(ctx_m)[0]).to(dev), torch.from_numpy(np.where(tgt_m)[0]).to(dev); out = []
    for i in range(0, len(b["X"]), bs):
        sl = slice(i, i + bs); tok, cmd = to_tok0({k: x[sl] for k, x in b.items()}, st, v, P, dev); B = len(tok)
        ttok = tok if b_tgt is None else to_tok0({k: x[sl] for k, x in b_tgt.items()}, st, v, P, dev)[0]
        if lie: cmd = cmd.roll(1, 0)
        z = F.layer_norm(tgt(ttok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))
        ci, ti = ci0.expand(B, -1), ti0.expand(B, -1)
        out.append((m.pred(m.context(_gather(tok, ci), ci), ti, cmd, ci).float() - _gather(z, ti)).abs().mean(-1).cpu())
    return torch.cat(out)

@torch.no_grad()
def vision_feats(enc, b, st, v, P, dev, nv, bs=50):
    out = []
    for i in range(0, len(b["X"]), bs):
        tok, _ = to_tok0({k: x[i:i + bs] for k, x in b.items()}, st, v, P, dev); ix = torch.arange(nv, device=dev).expand(len(tok), -1)
        out.append(enc(tok[:, :nv], ix).half().cpu())
    return torch.cat(out)

def ridge_err(Z, Y, dev):
    """SONDE LINÉAIRE RIDGE exacte (forme duale) 70/15/15, λ choisi sur la validation -> erreur moyenne en % de la largeur."""
    N = len(Z); k, v = int(0.7 * N), int(0.85 * N); X = Z.reshape(N, -1).to(dev).float(); X = X - X[:k].mean(0)
    t = Y.to(dev).float(); tm = t[:k].mean(0); K = X[:k] @ X[:k].T; s = K.diagonal().mean(); best = None
    for lam in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        al = torch.linalg.solve(K + lam * s * torch.eye(k, device=dev), t[:k] - tm); Wr = X[:k].T @ al
        ev = (X[k:v] @ Wr + tm - t[k:v]).norm(dim=-1).mean().item()
        if best is None or ev < best[0]: best = (ev, Wr)
    return float((X[v:] @ best[1] + tm - t[v:]).norm(dim=-1).mean() * 100)

def probe_frames(pr, nP, P, npf, rng):
    """(séquence, frame) où la main est VISIBLE (8 par séquence) et où il y a UN seul objet (8 frames, sonde objet)."""
    n = len(pr["X"]); hs, os_ = [], []
    for i in range(n):
        ok = np.where(pr["INVIEW"][i])[0]
        for t in rng.choice(ok, min(8, len(ok)), replace=False): hs.append((i, t))
        if pr["NOBJ"][i] == 1:
            for t in rng.choice(T, 8, replace=False): os_.append((i, t))
    return np.array(hs), np.array(os_)

def exam(m, tgt, probes, st, v, a, dev, nv, npf, tag, ref=None):
    P, d = a.P, a.d; md, fr = layout(nv, npf); res = {}; ctrl = probes["ctrl"]; tb = to_torch(ctrl)
    # 1 ÉCOUTE SES GESTES : futur imaginé avec SES gestes vs ceux d'une autre séquence
    hT = T // 2; cm, tm = fr < hT, fr >= hT; e0 = errs(m, tgt, tb, st, v, P, cm, tm, dev, d); e1 = errs(m, tgt, tb, st, v, P, cm, tm, dev, d, lie=True)   # 1re moitié vue -> 2e imaginée
    tmd, tfr = md[tm], fr[tm]; nP = H // P; msg = []
    for k, nm in enumerate(SENS):
        c = tmd == k; res[f"geste_{nm}"] = float(e1[:, c].mean() / e0[:, c].mean() - 1)
        msg.append(f"{nm} {res[f'geste_{nm}']:+.0%}")
    hc = np.clip((ctrl["HAND"] * nP).astype(int), 0, nP - 1); cell = np.where(tmd == 0)[0]   # vue PRÈS DE LA MAIN (3×3 cases)
    gy, gx = (np.arange(nv) % npf)[cell] // nP, (np.arange(nv) % npf)[cell] % nP; f_ = tfr[cell]
    near = (np.abs(gx[None] - hc[:, f_, 0]) <= 1) & (np.abs(gy[None] - hc[:, f_, 1]) <= 1) & ctrl["INVIEW"][:, f_]
    nr = torch.from_numpy(near); res["geste_main"] = float((e1[:, cell] * nr).sum() / (e0[:, cell] * nr).sum() - 1)
    msg.insert(0, f"vue PRÈS DE LA MAIN {res['geste_main']:+.0%}")
    # 2 RUBAN COUPÉ / RETARD (mobile) — mêmes graines -> mêmes séquences jusqu'à la coupure
    bn, bc, bd = to_torch(probes["mob_n"]), to_torch(probes["mob_c"]), to_torch(probes["mob_d"]); vm = tm & (md == 0)
    en = errs(m, tgt, bn, st, v, P, cm, vm, dev, d).mean(1); ec = errs(m, tgt, bn, st, v, P, cm, vm, dev, d, b_tgt=bc).mean(1)
    ed = errs(m, tgt, bd, st, v, P, cm, vm, dev, d).mean(1)
    res["ruban"], res["retard"] = float((ec > en).float().mean()), float((ed > en).float().mean())
    # 3 VU ICI, SENTI LÀ (bras d'une autre séquence) ; 4 CONTACT VU MAIS PAS SENTI (toucher effacé)
    bsw = dict(tb); bsw["PROP"] = tb["PROP"].roll(1, 0); pm = md == 3
    res["bras"] = float((errs(m, tgt, tb, st, v, P, ~pm, pm, dev, d, b_tgt=bsw).mean(1) > errs(m, tgt, tb, st, v, P, ~pm, pm, dev, d).mean(1)).float().mean())
    ct = np.where((ctrl["TSRC"] > 0).any(1))[0]; bt = to_torch(ctrl, ct); bz = dict(bt); bz["TOUCH"] = torch.zeros_like(bt["TOUCH"]); km = md == 2
    res["toucher"] = float((errs(m, tgt, bt, st, v, P, ~km, km, dev, d, b_tgt=bz).mean(1) > errs(m, tgt, bt, st, v, P, ~km, km, dev, d).mean(1)).float().mean())
    # 5 SAIT CE QU'IL A FAIT (modèle inverse, vision seule) et 6 INSTRUMENT (sonde ridge, encodeur cible)
    Zo = vision_feats(m.enc, tb, st, v, P, dev, nv).view(len(tb["X"]), T, npf, -1); hs = probes["hs"]; ok = hs[:, 1] >= 1
    with torch.no_grad():
        p = m.inv(Zo[hs[ok, 0], hs[ok, 1] - 1].to(dev).float(), Zo[hs[ok, 0], hs[ok, 1]].to(dev).float()).cpu()
    y = tb["CMD"][hs[ok, 0], hs[ok, 1]] / (0.1 if st.get("bras") else 0.05); res["inverse_r2"] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    Z = vision_feats(tgt, tb, st, v, P, dev, nv).view(len(tb["X"]), T, npf, -1)
    res["ecart"] = float(Z[:, :, :4].float().std(0).mean())
    res["main_px"] = ridge_err(Z[hs[:, 0], hs[:, 1]], torch.from_numpy(ctrl["HAND"][hs[:, 0], hs[:, 1]]), dev)
    os_ = probes["os"]; res["objet_px"] = ridge_err(Z[os_[:, 0], os_[:, 1]], torch.from_numpy(ctrl["POS"][os_[:, 0], os_[:, 1], 0]), dev)
    r0 = ref or res; sp = lambda k: f"{res[k]:.0%} (init {r0[k]:.0%})"   # les paires comparées n'ont pas la même difficulté : juger le PROGRÈS
    print(f"  EXAMEN {tag} | 1 ÉCOUTE SES GESTES (erreur si on lui ment) : {', '.join(msg)}\n"
          f"      SURPRISE (50 % = ne remarque rien) : 2 ruban coupé {sp('ruban')}, retard {sp('retard')} | 3 vu ici/senti là {sp('bras')} "
          f"| 4 contact non senti {sp('toucher')}\n"
          f"      5 devine son geste (vision) R² {res['inverse_r2']:+.2f} | 6 sonde : main {res['main_px']:.1f} %, objet {res['objet_px']:.1f} % "
          f"(pixels {probes['pix'][0]:.1f} / {probes['pix'][1]:.1f}) | écart-type latents {res['ecart']:.3f}", flush=True)
    return res

def build_probes(a, nv, npf, dev):
    n = a.n_probe; rng = np.random.default_rng(7); ms = dict(mob_size=a.mob_size)
    wd, we = gen_world0(n, "0d", T, H, seed=2001), gen_world0(n, "0e", T, H, seed=2002)
    ctrl = to_np([wd, we]); ctrl.update({k: np.concatenate([wd[k], we[k]]) for k in ("HAND", "INVIEW", "POS", "NOBJ", "TSRC")})
    pr = dict(ctrl=ctrl, mob_n=to_np([gen_world0(n, "0c", T, H, seed=2003, force_mtype=0, **ms)]),
              mob_c=to_np([gen_world0(n, "0c", T, H, seed=2003, force_mtype=2, force_tcut=T // 2, **ms)]),
              mob_d=to_np([gen_world0(n, "0c", T, H, seed=2003, force_mtype=0, mobile_delay=3, **ms)]))
    pr["hs"], pr["os"] = probe_frames(ctrl, H // a.P, a.P, npf, rng)
    Xp = torch.from_numpy(ctrl["X"]).float() / 255; nP = H // a.P
    Xp = Xp.reshape(len(Xp), T, nP, a.P, nP, a.P, 3).permute(0, 1, 2, 4, 3, 5, 6).reshape(len(Xp), T, npf, -1)
    pr["pix"] = (ridge_err(Xp[pr["hs"][:, 0], pr["hs"][:, 1]], torch.from_numpy(ctrl["HAND"][pr["hs"][:, 0], pr["hs"][:, 1]]), dev),
                 ridge_err(Xp[pr["os"][:, 0], pr["os"][:, 1]], torch.from_numpy(ctrl["POS"][pr["os"][:, 0], pr["os"][:, 1], 0]), dev))
    return pr

# ---------------------------------------------------------------- entraînement
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total", type=int, default=60000); p.add_argument("--budgets", type=str, default="6000,8000,8000,12000",
                   help="pas des étapes 0a,0b,0c,0d ; 0e jusqu'à --total")
    p.add_argument("--bs", type=int, default=64); p.add_argument("--accum", type=int, default=1, help="ACCUMULATION de gradient : le lot de --bs est traité en N morceaux (même recette, moins de mémoire : 4 sur GPU 16 Go)"); p.add_argument("--P", type=int, default=4); p.add_argument("--d", type=int, default=192)
    p.add_argument("--nl", type=int, default=6); p.add_argument("--nh", type=int, default=6); p.add_argument("--pred_layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--ema", type=float, default=0.996); p.add_argument("--n_masks", type=int, default=3)
    p.add_argument("--sig_w", type=float, default=0.005); p.add_argument("--inv_w", type=float, default=0.1, help="poids de la CONTINGENCE (deviner son geste)")
    p.add_argument("--inv_k", type=int, default=4, help="paires de frames par séquence pour la contingence")
    p.add_argument("--inv_head", type=str, default="attn", choices=["attn", "diff"], help="diff = tête DIFFÉRENCE (run 1 : la tête attn conjointe restait à R² ≈ 0)")
    p.add_argument("--inv_clip", type=int, default=0, help="1 = la tête de contingence hors de l'écrêtage global des gradients (dominé par le JEPA)")
    p.add_argument("--resid", type=int, default=0, help="1 = prédicteur RÉSIDUEL (dernier latent vu de la même case + changement)")
    p.add_argument("--std_tgt", type=int, default=0, help="1 = erreur sur cibles STANDARDISÉES par sens et par dimension (les détails discrets comptent autant que la main)")
    p.add_argument("--touch_masks", type=int, default=0, help="tirages supplémentaires « devine ce que tu sens » dans la loterie des masques")
    p.add_argument("--contact_w", type=float, default=0.0, help="poids en plus sur les tokens des frames AVEC CONTACT (toucher non nul)")
    p.add_argument("--p_obj", type=float, default=0.45, help="part des gestes de babillage dirigés VERS un objet (contacts)")
    p.add_argument("--mob_size", type=float, default=0.10, help="taille du mobile (run 1 : 0.10 ≈ 6 px, trop petit)")
    p.add_argument("--loss", type=str, default="l1", choices=["l1", "mse"], help="mse (I-JEPA) : avec le résiduel, L1 donne le même poids à chaque case -> les cases immobiles votent « pas de changement » (run 2A sourd à la commande)")
    p.add_argument("--act_w", type=float, default=0.0, help="poids du CONTRASTE D'ACTION : l'avenir imaginé avec SES gestes doit être plus proche du vrai qu'avec ceux d'un autre")
    p.add_argument("--act_margin", type=float, default=0.2, help="écart exigé (fraction de l'erreur avec ses vrais gestes)")
    p.add_argument("--act_focus", type=int, default=0, help="1 = CONTRASTE D'ACTION CIBLÉ (piste 1) : seulement sur la VUE, aux images où il SENT un contact "
                   "(toucher, ses propres sens) et sur les cases qui CHANGENT (latent cible) — « c'est MON geste qui a fait bouger ça ». "
                   "Aucune étiquette (pas de position d'objet) : valable sur vraie vidéo + capteur de toucher d'un robot")
    p.add_argument("--calm", type=int, default=0, help="1 = COMPLEXITÉ PROGRESSIVE (calme 1 -> 0) ; 2 = monde LISIBLE à progression LENTE (1 -> 0.7 en 0d, 0.7 -> 0.3 en 0e)")
    p.add_argument("--outside", type=int, default=0, help="1 = la TABLE DÉBORDE du champ dans une part croissante des séquences (0d 10 % -> 30 %, 0e 30 % -> 70 %) : objets qui sortent, entendus hors champ")
    p.add_argument("--T", type=int, default=16, help="images par séquence (16 ≈ 1 s ; 32 = 2 s : il faut repartir de zéro)")
    p.add_argument("--parent", type=float, default=0.0, help="part des séquences (avec objets) où la MAIN D'UN PARENT vient pousser un objet (démonstration du contact)")
    p.add_argument("--blocks", type=int, default=0, help="1 = MONDE DE BLOCS (option B) : objets qui ne bougent que poussés en 0d (100 %), puis glissades progressives en 0e (100 % -> 30 % de blocs)")
    p.add_argument("--surprise_w", type=float, default=0.0, help="ATTENTION À LA SURPRISE : chaque cible pèse selon son erreur (relative à la moyenne du lot)^γ, γ = cette valeur ; le bébé regarde plus longtemps ce qui le surprend")
    p.add_argument("--split", type=int, default=0, help="1 = CORPS / MONDE séparés (conception_corps_monde.md) : la commande ne va qu'au corps ; le monde reçoit l'état du corps (4 nombres du bras), jamais la commande")
    p.add_argument("--ctx_w", type=float, default=0.0, help="INTERVENTION 1 (inspirée de V-JEPA 2.1) : on corrige AUSSI ce que le prédicteur dit des cases VISIBLES "
                   "(chacune doit décrire SON endroit comme l'œil-cible qui voit tout) ; poids final de cette perte (0 = désactivée)")
    p.add_argument("--motion_w", type=float, default=0.0, help="ATTENTION À CE QUI BOUGE : chaque case de vue cible pèse selon son CHANGEMENT (latent cible vs même case "
                   "à l'image précédente, relatif à la moyenne du lot)^γ, γ = cette valeur, plafonné à 5 ; le fond immobile compte moins, la main et l'objet poussé plus")
    p.add_argument("--ctx_on", type=str, default="pred", choices=["pred", "enc", "enc_low"], help="où corriger les cases visibles (enc_low : seulement l'ÉTAGE FIN de la pyramide, le haut reste GLOBAL) : pred = sorties du PRÉDICTEUR (V-JEPA 2.1 ; "
                   "l'imagination apprend aussi à les redonner) ; enc = directement l'ŒIL (sa sortie sur les cases visibles vs l'œil-cible qui voit tout), le prédicteur n'est pas touché")
    p.add_argument("--levels", type=int, default=0, help="PYRAMIDE À 2 ÉTAGES (inspirée de la supervision en profondeur de V-JEPA 2.1) : l'imagination reçoit aussi "
                   "l'étage N de l'œil (fin, local) fusionné avec le haut, et doit prédire la cible aux DEUX étages ; 0 = désactivée, ex. 2")
    p.add_argument("--low_w", type=float, default=1.0, help="poids de la prédiction de l'étage bas")
    p.add_argument("--regs", type=int, default=0, help="CASES RÉSUMÉ (registres, Darcet et al. 2024 ; idée de la pyramide : le général ET le détail ensemble) : "
                   "N cases de l'œil sans endroit, qui lisent toute l'image et vont à l'imagination avec les cases visibles ; la perte de contexte "
                   "(--ctx_on enc) ne touche que les cases-endroits -> les détails deviennent locaux, le résumé (ex. où va la main) reste global ; 0 = aucune")
    p.add_argument("--causal", type=int, default=0, help="1 = PRÉDICTEUR CAUSAL (audit des exemples) : une cible de l'image f ne reçoit que les gestes 0..f "
                   "(avant : TOUS les gestes, y compris à venir -> raccourcis, ex. « gestes nuls à venir = contact récent », et zéros du planificateur après son plan) ; "
                   "le contexte ne lit que le contexte")
    p.add_argument("--fut_share", type=float, default=0.0, help="part des devinettes « IMAGINE LA SUITE depuis le passé + tes gestes » (masque futur) ; "
                   "0 = ancien tirage (2 sur 5 + toucher) ; ex. 0.7 : le geste devient nécessaire dans la plupart des devinettes")
    p.add_argument("--touch_share", type=float, default=0.0, help="avec --fut_share : part GARDÉE pour la devinette « DEVINE CE QUE TU SENS » (toucher entier "
                   "depuis la vue, l'ouïe, le bras) ; D9 (fut_share 0.7 seul) l'avait réduite à < 8 %% -> examen « contact vu mais pas senti » 8 %% (vs ~90 %%) ; ex. 0.15")
    p.add_argument("--blind", type=int, default=0, help="1 = JEU LIBRE : babillage AVEUGLE aux objets (aucun geste dirigé vers un objet, pas de pause "
                   "scriptée après un contact) ; c'est le monde qui décide s'il y a contact (contrôle 2026-10-15 : l'imagination lisait l'objet dans les gestes scriptés)")
    p.add_argument("--circ", type=float, default=0.0, help="RÉACTION CIRCULAIRE (Piaget 4–8 mois) : après un contact SENTI, proba de REFAIRE son geste "
                   "(continuer à pousser, ou reculer et rejouer) ; direction = son propre geste, jamais la position de l'objet ; rejoue aussi parfois sans contact")
    p.add_argument("--no_pause", type=int, default=0, help="1 = pas de pause scriptée après un contact (elle trahit le contact) mais les gestes vers un objet "
                   "(--p_obj) restent : MÉLANGE visée / jeu libre")
    p.add_argument("--echo", type=float, default=0.0, help="RÉMANENCE DU CONTACT (idée user) : le choc et l'appui s'éteignent d'un facteur echo par image "
                   "dans le toucher, et le bras ressent un recul qui s'amortit (sensations seulement, physique inchangée)")
    p.add_argument("--obj_scale", type=float, default=1.0, help="RÉSOLUTION (11 nov., av_obj_diag : objets ≈ 1.6 case, même couleur collés = inséparables) : "
                   "taille des objets × obj_scale dans la vue (jouets vus de près) ; 1 = monde inchangé")
    p.add_argument("--damp", type=float, default=0.0, help="FROTTEMENT (question user : les objets glissaient 10–20 px après une poussée de 1 px) : "
                   "vitesse des objets ×(1 − damp) par image -> il avance quand on le pousse, s'arrête peu après")
    p.add_argument("--shape_phys", type=int, default=0, help="1 = PHYSIQUE DE FORME (av_shape.py) : le contact main <-> objet se calcule sur la vraie forme "
                   "et l'impulsion au point de contact fait TOURNER l'objet (pousser une branche du T le fait pivoter ; un disque ne tourne pas). "
                   "Avant : toutes les formes se poussaient comme des disques (rotation = bruit). Nécessaire pour Push-T (orientation)")
    p.add_argument("--roll_w", type=float, default=0.0, help="DÉROULE : poids de la devinette « imaginer l'image suivante puis REPARTIR de son imagination » "
                   "(--roll_k pas, comparés à la vraie suite à chaque pas ; gradient à travers la chaîne). Test planif 2026-10-21 : 1 geste à la fois 18 % "
                   "(objet->cible) mais 6 gestes enchaînés sans entraînement 5 % -> ses erreurs s'empilent ; ici il apprend à repartir de sa propre imagination")
    p.add_argument("--roll_k", type=int, default=3)
    p.add_argument("--goal_w", type=float, default=0.0, help="GESTES MANQUANTS (idée user) : poids de la devinette « voici maintenant (vue + bras) et une image-BUT "
                   "K images plus loin : quels gestes y mènent ? » (K tiré dans 1..--goal_k ; appris sur son propre jeu, sans étiquette). Constat Push-T 500 gestes "
                   "(D17l 180k) : oracle 95 %%, bébé 5 %% = hasard -> le planificateur cherche au hasard avec une imagination de la poussée fausse")
    p.add_argument("--goal_k", type=int, default=8)
    p.add_argument("--goal_lr", type=float, default=1.0, help="taux d'apprentissage de la tête GESTES MANQUANTS = goal_lr × --lr, SANS le --lr_peak de la relance "
                   "(une tête NEUVE à 0.15 × lr n'apprenait rien : R² ≈ 0 après 1000 pas, D17m 1er essai)")
    p.add_argument("--goal_nohand", type=int, default=1, help="1 = l'image-BUT est l'image t0+K SANS sa main (but « objet seulement », comme Push-T : "
                   "sinon la tête apprend surtout « amène la main là où elle est sur l'image-but », et un but Push-T dessiné main sur place dit « ne bouge pas »)")
    p.add_argument("--goal_obj", type=float, default=0.0, help="> 0 : fenêtre des gestes manquants tirée surtout là où il SENT des contacts (comme --roll_obj)")
    p.add_argument("--roll_obj", type=float, default=0.0, help="DÉROULE CENTRÉ OBJET : fenêtre tirée là où il SENT des contacts + poids (1 + w) sur les cases de vue "
                   "qui changent plus que la moyenne après un contact senti (ce que son geste a mis en mouvement). D17k : le déroule seul aide le corps, pas l'objet")
    p.add_argument("--move_w", type=float, default=0.0, help="SENS DU MOUVEMENT « ça bouge ici » (étape 4b, 2026-11-10 ; test av_move_diag : il imagine mal ce que SA poussée "
                   "déplace, 0.77 vs 0.91 sur le vrai futur). Carte par case = la case a changé depuis l'image d'avant (ses pixels, aucune étiquette). "
                   "(1) ENTRÉE : l'imagination l'entend sur le passé vu ; (2) CIBLE : une tête qui le lit dans les VRAIS latents doit aussi le lire, gelée, "
                   "dans les latents IMAGINÉS (le gradient va à l'imagination) ; (3) RÉENTENDU : dans le déroulé, la carte imaginée repart avec l'image imaginée. Poids de (2)+(3)")
    p.add_argument("--flow_w", type=float, default=0.0, help="OÙ ÇA VA (D17s, 2026-11-13 ; av_plan0 --obj_diag D17r : objet poussé 6.0 px réels, 2.7 px imaginés ≈ bruit 2.0, "
                   "figé dès le 1er pas) : poids de la perte « déplacement par case » — cible = appariement de blocs sur ses pixels (flow_cells, aucune étiquette) ; "
                   "une tête (FlowHead) le lit dans les VRAIS latents et doit, gelée, le lire dans les latents IMAGINÉS et DÉROULÉS (comme --move_w, mais « où » au lieu de « si »)")
    p.add_argument("--flow_pos", type=float, default=10.0, help="--flow_w : poids des cases qui BOUGENT (déplacement sûr) face aux cases inchangées (cible 0)")
    p.add_argument("--hand_hidden", type=float, default=0.0, help="IDÉE USER (2026-11-13) : part des séquences de jeu où sa main N'EST PAS dans l'image (il la SENT : bras, toucher) — "
                   "il pousse des objets tantôt en se voyant, tantôt seulement en se sentant ; demande les images sans main du monde (--goal_w avec --goal_nohand 1)")
    p.add_argument("--p_auto", type=float, default=-1.0, help="part des objets qui bougent SEULS au début d'une séquence (-1 = réglage du monde : (1 − calme) × (1 − repos), soit 20 → 43 % en 0e) ; "
                   "0 = AUCUN objet ne bouge seul (user, 14 nov. 2026 : avec la main cachée, un objet qui bouge seul lui apprendrait que les objets bougent sans cause) — seuls sa main ou celle d'un parent les font bouger")
    p.add_argument("--hh_low", type=float, default=-1.0, help="part de main cachée jusqu'au pas --hh_until (ensuite --hand_hidden) ; -1 = --hand_hidden tout du long"); p.add_argument("--hh_until", type=int, default=0)
    p.add_argument("--womb", type=int, default=0, help="BÉBÉ v2, étape 0 « DANS LE VENTRE » (idée user) : pendant les N premiers pas (au début de 0a) il ne VOIT rien "
                   "(image uniforme) : il bouge, s'entend, sent son bras — ajouter N au budget de 0a")
    p.add_argument("--oi_w", type=float, default=0.0, help="BÉBÉ v2, étapes 5–6 : poids de l'IMAGINATION PAR OBJET PAS À PAS (av_objimag.ObjImag dans le bébé, cibles = latents de l'œil-cible : "
                   "vue transportée par groupe + ouïe, toucher, bras imaginés depuis la même scène)")
    p.add_argument("--oi_from", type=int, default=0, help="pas où elle commence"); p.add_argument("--oi_warm", type=int, default=6000, help="échauffement SANS déplacement (sinon faux décalage global)")
    p.add_argument("--oi_grow", type=int, default=14000, help="puis l'horizon grandit de 1 à --oi_kmax pas sur ce nombre de pas"); p.add_argument("--oi_kmax", type=int, default=12)
    p.add_argument("--oi_lr", type=float, default=2e-4); p.add_argument("--oi_still", type=float, default=0.005); p.add_argument("--oi_sens_from", type=int, default=0, help="pas où les SENS imaginés commencent à apprendre (étape 6)")
    p.add_argument("--push_play", type=float, default=0.0, help="JEU DE POUSSÉE (17 nov. 2026, av_world0 push) : presque rien ne bouge sans lui ; quand il SENT un contact il pousse 8–16 images ; vitesses lentes comme rapides ; main qui démarre parfois contre un objet"); p.add_argument("--oi_sens_ramp", type=int, default=0, help="montée douce du poids des sens imaginés sur ce nombre de pas (15 nov. 2026 : lancés d'un coup à 80k, l'objet poussé imaginé est retombé de 32 % à 12 % en 5000 pas)")
    p.add_argument("--oi_sens_w", type=float, default=1.0); p.add_argument("--oi_nce", type=float, default=0.5, help="perte de contraste latente sur les sens imaginés (pilote 2 : 0.83 → 0.97)")
    p.add_argument("--oi_eye", type=int, default=0, help="0 = l'imagination lit l'œil-CIBLE (aucun gradient vers l'œil, comme les pilotes) ; 1 = elle lit l'œil EN LIGNE (l'œil apprend aussi à être imaginable)")
    p.add_argument("--oi_v2", type=int, default=0, help="1 = imagination par objet v2 (29 nov. 2026) : BROUILLON « bouge / ne bouge pas » par groupe (seuil franc) + NIVEAUX DE FIABILITÉ en entrée. Une sauvegarde v1 se reprend (têtes neuves, sans effet au départ).")
    p.add_argument("--oi_chg_w", type=float, default=0.0, help="imagination par objet : SURPOIDS de la perte sur les cases dont les latents-cibles changent depuis le présent plus que la moyenne de l'image, horloge retirée (5 déc. 2026 : déplacer un objet poussé ne rapportait rien à la perte)")
    p.add_argument("--oi_gate", type=int, default=1, help="0 = v2 SANS la décision franche « bouge / ne bouge pas » (30 nov. 2026 : elle se ferme toute seule et éteint l'imagination) : restent les niveaux de fiabilité")
    p.add_argument("--oi_move_w", type=float, default=0.01, help="sobriété du brouillon : coût de dire « bouge » (vise la dérive des objets non touchés sans rogner l'amplitude des poussées)")
    p.add_argument("--oi_noise", type=float, default=0.0, help="FIABILITÉ VARIABLE : bruit maximal de la SCÈNE lue à chaque pas imaginé (tiré par pas, une fois sur deux nul ; latents normés)")
    p.add_argument("--oi_sens_noise", type=float, default=0.0, help="idem pour chaque SENS, tiré à part"); p.add_argument("--oi_sens_drop", type=float, default=0.0, help="part de sens ABSENTS (zéro, niveau 1), tirée par sens et par pas")
    p.add_argument("--vary_play", type=float, default=0.0, help="JEU PLUS VARIÉ (av_world0 vary) : part de segments façon planificateur et de poussées courtes et vives")
    p.add_argument("--oi_past", type=int, default=0, help="1 = le PRÉSENT de l'imagination est calculé COMME AU JEU (28 nov. 2026, av_gest_diag) : œil-cible qui n'a vu que le passé "
                   "(vue : images ≤ t seulement, comme av_plan0 imag_cost ; sens : jetons ≤ t). Avant : œil-cible sur TOUTE la séquence, futur compris — direction de l'objet poussé "
                   "+0.61 ainsi, +0.24 dans les conditions du jeu. Les cibles (images suivantes) restent celles de l'œil-cible complet.")
    p.add_argument("--oi_restart", type=int, default=0, help="pas où le taux de l'imagination par objet REPART (montée sur 500 pas puis cosinus jusqu'à --total) : prolongation au-delà de la fin prévue")
    p.add_argument("--oi_eval", type=int, default=1000, help="scènes de l'examen de l'imagination par objet")
    p.add_argument("--gate", type=int, default=0, help="1 = ARRÊT (avec sauvegarde) en fin d'étape si le critère de l'étape n'est pas atteint (sinon il est seulement affiché)")
    p.add_argument("--scale1_share", type=float, default=0.0, help="part des lots de jeu avec des objets de taille 1 (le reste : --obj_scale) — la tâche Push-T garde un T de taille 1")
    p.add_argument("--push_share", type=float, default=0.0, help="ESSAI : part de chaque lot prise parmi les séquences où il a senti un contact (avec --curious > 1 : "
                   "le tri se fait dans le lot élargi) — peut-il APPRENDRE à déplacer l'objet en imagination quand il ne voit presque que des poussées ?")
    p.add_argument("--comove_w", type=float, default=0.0, help="MOUVEMENT COMMUN (étape 5, 2026-11-12 ; Kellman & Spelke 1983, EISEN 2022) : av_obj_diag D17q = l'objet est "
                   "dans ses latents mais la COULEUR reste l'axe principal (sonde apprise sur couleurs différentes -> même couleur collés 0.60). Le déplacement de chaque case "
                   "(appariement de blocs sur ses pixels, aucune étiquette) dit quelles cases BOUGENT ENSEMBLE ; ses latents de la DERNIÈRE image vue (il ne voit pas la suite) "
                   "doivent le prédire pour les cases qui étaient immobiles (DÉBUT du mouvement : sa vitesse passée ne l'aide pas) -> l'identité de l'objet, pas sa couleur. Poids")
    p.add_argument("--comove_samecol", type=float, default=0.0, help="proba qu'une scène de jeu ait tous ses objets de la MÊME couleur (la couleur ne suffit plus)")
    p.add_argument("--move_thr", type=float, default=0.15, help="seuil de changement d'un pixel (image dans [0, 1]) pour dire que la case bouge")
    p.add_argument("--move_pos", type=float, default=4.0, help="poids des cases qui BOUGENT (rares) dans la perte du sens du mouvement")
    p.add_argument("--fut_max", type=int, default=0, help="HORIZON PLAFONNÉ des devinettes « imaginer la suite » et « yeux fermés » : seulement les K images "
                   "après t0 (0 = jusqu'à la fin). D19 (T=32, causal) n'apprenait PAS à se servir de ses gestes avec des horizons jusqu'à 28 images ; "
                   "K=8 = comme à T=16, avec un passé deux fois plus long")
    p.add_argument("--solo_share", type=float, default=0.0, help="avec --fut_share : part de la devinette « UN SEUL SENS » (principe user, 15 nov. 2026) : il ne perçoit que la vue, "
                   "ou que l'ouïe, ou que le toucher, et devine le reste — un sens peut manquer, jamais d'incohérence entre ce qu'il voit et ce qu'il sent")
    p.add_argument("--eyes_share", type=float, default=0.0, help="avec --fut_share : part de la devinette « YEUX FERMÉS » (idée user) : il voit jusqu'à t0, "
                   "puis sent (toucher, bras) et entend sans voir, et doit imaginer ce qu'il verra en rouvrant les yeux")
    p.add_argument("--curious", type=int, default=1, help="CURIOSITÉ : k > 1 = il essaie k fois plus de séquences qu'il n'en étudie et étudie surtout celles qui "
                   "le SURPRENNENT encore (tirage ∝ erreur d'imagination actuelle) — explorer soi-même ce qui reste à explorer ; 1 = désactivée")
    p.add_argument("--reg_frame", type=int, default=0, help="1 = cases résumé PAR IMAGE (--regs par image, avec son temps ; chacune ne lit que son image) "
                   "au lieu d'une série pour toute la séquence (D7 : le résumé de séquence voyait aussi l'avenir visible pendant l'entraînement)")
    p.add_argument("--ctx_from", type=int, default=3000, help="pas où la perte de contexte commence (poids 0 avant), puis montée linéaire sur --ctx_ramp pas")
    p.add_argument("--ctx_ramp", type=int, default=5000)
    p.add_argument("--freeze_eye", type=int, default=0, help="1 = ŒIL GELÉ (période critique) : l'encodeur repris ne change plus (ni EMA, ni SIGReg) ; seuls le prédicteur et la tête de contingence apprennent")
    p.add_argument("--start_it", type=int, default=0, help="avec un prédicteur NEUF : repartir à ce pas (ex. 22000 = début de 0d) même si l'œil vient d'un instantané plus avancé")
    p.add_argument("--loc", type=int, default=0, help="ŒIL LOCAL (11 déc. 2026 ; --far_diag de av_plan0 : dans bebe4 chaque case porte la scène entière, l'objet n'habite pas ses cases) : "
                   "une case de vue n'écoute que les cases à ≤ R cases d'elle dans les --loc_layers premières couches, puis plus qu'elle-même ; 0 = œil global (avant)")
    p.add_argument("--loc_layers", type=int, default=2, help="nombre de couches à rayon --loc (portée totale = loc × loc_layers cases ; octobre : v6 rayon 1 × 6 couches = toute l'image -> se globalise ; v7 portée 2 = reste local)")
    p.add_argument("--loc_tgt", type=int, default=-1, help="CIBLE LOCALE (option 2, 11 déc. 2026) : rayon de l'ŒIL-CIBLE seulement (ce que l'imagination déplace et ce que compare le planificateur) ; "
                   "l'œil de contexte garde --loc (0 = global, riche) ; -1 = comme --loc ; même portée (--loc_layers)")
    p.add_argument("--loc_t", type=int, default=99, help="œil local : une case écoute son voisinage sur ≤ loc_t images d'écart (99 = toute la séquence)")
    p.add_argument("--world_end", type=int, default=0, help="PROLONGATION : le monde suit son calendrier jusqu'à ce pas puis reste FIGÉ (réglages de fin de 0e) ; 0 = jusqu'à --total")
    p.add_argument("--lr_restart", type=int, default=0, help="PROLONGATION : à partir de ce pas, nouveau cycle du taux (montée sur 1000 pas puis cosinus jusqu'à --total), pic = --lr_peak × lr")
    p.add_argument("--lr_peak", type=float, default=0.3)
    p.add_argument("--stop_at", type=int, default=0, help="arrêter (avec sauvegarde) à ce pas — essais courts qu'on peut ensuite PROLONGER")
    p.add_argument("--replay", type=float, default=0.3, help="part du lot tirée des étapes déjà vécues")
    p.add_argument("--bras", type=int, default=0, help="2 = le même avec les NOUVEAUX SENS (29 déc. 2026 : toucher 32 zones le long du bras et autour de la main, un seul corps, côté du corps senti) | 1 = MONDE « MON BRAS » (25 déc. 2026, av_bras0, conception_bras.md) : bras articulé visible, senti (angles, toucher 16 valeurs), commandé par les angles ; de ZÉRO seulement")
    p.add_argument("--sep", type=int, default=1); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--exam_every", type=int, default=5000); p.add_argument("--ckpt_every", type=int, default=2500)
    p.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="précision : auto = bf16 si GPU A100+ sinon fp16 (Kaggle T4/P100)"); p.add_argument("--n_probe", type=int, default=300); p.add_argument("--ckpt", type=str, default="/content/phase0.pt"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    cap_ = torch.cuda.get_device_capability()[0] if dev == "cuda" else 0            # PRÉCISION : bf16 sur A100+ (Colab) ; fp16 + GradScaler sur T4/P100 (Kaggle)
    amp_ = a.amp if a.amp != "auto" else ("bf16" if cap_ >= 8 else "fp16")
    ADT = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp_, torch.float32); AMP_ON = dev == "cuda" and amp_ != "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ON and amp_ == "fp16")
    print(f"précision de calcul : {amp_} (GPU capacité {cap_})", flush=True)
    assert not (a.ctx_w > 0 and (a.split or a.resid)), "perte de contexte : prédicteur unique non résiduel seulement (pour l'instant)"
    assert not (a.levels and (a.split or a.resid or a.act_w > 0 or (a.ctx_w > 0 and a.ctx_on == "pred"))), "pyramide : avec --ctx_on enc/enc_low, sans split/resid/act_w"
    assert not (a.ctx_on == "enc_low" and not a.levels), "--ctx_on enc_low : avec --levels seulement"
    assert not (a.move_w > 0 and (a.levels or a.regs or a.split or a.resid or (a.ctx_w > 0 and a.ctx_on == "pred"))), "sens du mouvement : prédicteur unique, perte de contexte dans l'œil"
    assert not (a.curious > 1 and a.levels), "curiosité : sans pyramide"
    assert not (a.regs and (a.levels or a.split or a.resid or (a.ctx_w > 0 and a.ctx_on == "pred"))), "cases résumé : sans pyramide/split/resid, perte de contexte dans l'œil"
    global T, BRAS; T = a.T; BRAS = bool(a.bras)
    if a.bras == 2: BRAS_KW.update(sens=2, nmain=16)                               # longueur des séquences, monde (tout le module les lit ici ; fixés AVANT la création des ouvriers)
    torch.backends.cuda.matmul.allow_tf32 = True; rng = np.random.default_rng(a.seed)
    nP = H // a.P; npf = nP * nP; nv = T * npf; din = (a.P * a.P * 3, 4 * NB, 64 if a.bras == 2 else 16 if a.bras else 8, 6 if a.bras == 2 else 4)   # bras 2 : toucher 32 zones × (choc, appui), sens du bras à 6 valeurs
    bud = [int(x) for x in a.budgets.split(",")]; starts = np.cumsum([0] + bud)          # début de 0a, 0b, 0c, 0d, 0e
    def stage_of(it):
        j = min(int(np.searchsorted(starts, it - 1, side="right")) - 1, 4)          # pas 1..budget -> 0a, etc.
        f = (it - 1 - starts[j]) / bud[j] if j < 4 else 0.0; return ORDER[j], min(f, 1.0)
    wkw = dict(p_obj=a.p_obj, mob_size=a.mob_size, p_parent=a.parent, **({"blind": True} if a.blind else {}), **({"circ": a.circ} if a.circ > 0 else {}), **({"pause": False} if a.no_pause else {}), **({"echo": a.echo} if a.echo > 0 else {}), **({"damp": a.damp} if a.damp > 0 else {}), **({"shape_phys": True} if a.shape_phys else {}), **({"obj_scale": a.obj_scale} if a.obj_scale != 1.0 else {}), **({"push": a.push_play} if a.push_play > 0 else {}), **({"vary": a.vary_play} if a.vary_play > 0 else {}), **({"nohand": True} if (a.goal_w > 0 and a.goal_nohand) or a.hand_hidden > 0 else {}))
    if a.p_auto >= 0: wkw["p_auto"] = a.p_auto
    if a.bras == 2: wkw.update(BRAS_KW)                                         # voyage dans cfg["wkw"] : les scripts aval refont le même monde
    ws = to_np([gen_world0(300, s_, T, H, seed=99 + j, **wkw) for j, s_ in enumerate(ORDER)])          # normalisation des sens
    A0 = stereo(torch.from_numpy(ws["A"]).float()).reshape(-1, T, 4 * NB)
    st = dict(amu=A0.mean((0, 1)).to(dev), asd=(A0.std((0, 1)) + 1e-4).to(dev), tsd=torch.from_numpy(ws["TOUCH"]).std((0, 1)).clamp_min(0.01).to(dev))
    if a.bras == 2:                                                             # 64 valeurs dont beaucoup rarement actives : UNE échelle pour tous les chocs, UNE pour tous les appuis (sinon une zone rare pèserait 10 fois plus)
        tt_ = torch.from_numpy(ws["TOUCH"]).float(); st["tsd"] = torch.stack([tt_[..., 0::2].std().clamp_min(0.01), tt_[..., 1::2].std().clamp_min(0.01)]).repeat(tt_.size(-1) // 2).to(dev)
    if a.bras: st["bras"] = int(a.bras)                                                   # voyage avec la normalisation : to_tok0 sait lire les angles (examens et scripts aval compris)
    if a.move_w > 0: st["mv"] = a.move_thr                                      # la carte « ça bouge ici » voyage avec la normalisation (to_tok0 partout)
    print(f"GPU {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'} | {T} frames × ({npf} patches + ouïe + toucher + bras) = {nv + 3 * T} tokens "
          f"| commande -> prédicteur seulement | étapes {dict(zip(ORDER, list(starts)))}", flush=True)
    probes = build_probes(a, nv, npf, dev)
    print(f"sonde PIXELS bruts (repère) : main {probes['pix'][0]:.1f} %, objet {probes['pix'][1]:.1f} % de la largeur ({time.time() - t0:.0f}s)", flush=True)
    torch.manual_seed(a.seed); m = Baby0(din, nv, npf, a.d, a.nl, a.nh, a.pred_layers, bool(a.sep), a.inv_head, bool(a.resid), bool(a.std_tgt), bool(a.split), a.levels, a.regs, bool(a.reg_frame), bool(a.causal), a.goal_k if a.goal_w > 0 else 0, int(a.move_w > 0), int(a.comove_w > 0), int(a.flow_w > 0), int(a.oi_w > 0) * (2 if a.oi_v2 else 1), int(a.bras)).to(dev)
    if a.oi_w > 0 and a.oi_v2: m.oi.mv_on = bool(a.oi_gate)
    m.enc.loc, m.enc.loc_layers, m.enc.loc_t, m.enc.loc_tgt = a.loc, a.loc_layers, a.loc_t, a.loc_tgt      # ŒIL LOCAL (avant la copie : l'œil-cible est local aussi)
    tgt = copy.deepcopy(m.enc).eval(); tgt.is_tgt.fill_(1)                        # (--loc_tgt : seul l'œil-cible est local)
    for p_ in tgt.parameters(): p_.requires_grad_(False)
    if a.freeze_eye:
        for p_ in m.enc.parameters(): p_.requires_grad_(False)
    gparams = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith("goal.")]       # tête GESTES MANQUANTS : son propre taux
    mparams = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith("mv_")]         # SENS DU MOUVEMENT (neuf) : même taux que la tête neuve
    cparams = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith("co_")]         # MOUVEMENT COMMUN (neuf) : groupe à part, ajouté en dernier
    fparams = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith("fl_")]         # OÙ ÇA VA (neuf) : groupe à part, ajouté après
    oparams = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith("oi.") and not n_.startswith(("oi.mvh.", "oi.lvl."))]; o2params = [q for n_, q in m.named_parameters() if q.requires_grad and n_.startswith(("oi.mvh.", "oi.lvl."))]         # IMAGINATION PAR OBJET (bébé v2) : son propre taux, son propre calendrier
    opt = torch.optim.AdamW([{"params": [q for n_, q in m.named_parameters() if q.requires_grad and not n_.startswith(("goal.", "mv_", "co_", "fl_", "oi."))]}]
                            + ([{"params": gparams, "goal": True}] if gparams else []) + ([{"params": mparams, "goal": True}] if mparams else [])
                            + ([{"params": cparams, "goal": True}] if cparams else []) + ([{"params": fparams, "goal": True}] if fparams else [])
                            + ([{"params": oparams, "oi": True, "weight_decay": 0.01}] if oparams else [])
                            + ([{"params": o2params, "oi": True, "weight_decay": 0.0}] if o2params else []), a.lr, weight_decay=0.05)   # (têtes v2 : groupe à part, en dernier — absent d'un optimiseur v1 repris)
    print(f"paramètres qui APPRENNENT : {sum(q.numel() for q in m.parameters() if q.requires_grad) / 1e6:.2f} M (œil {sum(q.numel() for q in m.enc.parameters() if q.requires_grad) / 1e6:.2f} M) sur {sum(q.numel() for q in m.parameters()) / 1e6:.2f} M ; œil-cible (copie lissée, sans gradient) {sum(q.numel() for q in tgt.parameters()) / 1e6:.2f} M", flush=True)
    cfg = dict(P=a.P, d=a.d, nl=a.nl, nh=a.nh, pred_layers=a.pred_layers, sep=a.sep, din=din, budgets=bud, world="av_bras0" if a.bras else "av_world0", bras=int(a.bras), inv_head=a.inv_head,
               resid=a.resid, std_tgt=a.std_tgt, wkw=wkw, T=T, blocks=a.blocks, surprise_w=a.surprise_w, split=a.split, freeze_eye=a.freeze_eye, ctx_w=a.ctx_w, motion_w=a.motion_w, ctx_on=a.ctx_on, levels=a.levels, low_w=a.low_w, regs=a.regs, reg_frame=a.reg_frame, causal=a.causal, fut_share=a.fut_share, touch_share=a.touch_share, blind=a.blind, curious=a.curious, goal_k=a.goal_k if a.goal_w > 0 else 0, goal_nohand=a.goal_nohand, mv=int(a.move_w > 0), mv_thr=a.move_thr, mv_pos=a.move_pos, co=int(a.comove_w > 0))
    cfg["loc"], cfg["loc_layers"], cfg["loc_t"], cfg["loc_tgt"] = a.loc, a.loc_layers, a.loc_t, a.loc_tgt; cfg["fl"] = int(a.flow_w > 0); cfg["hand_hidden"] = a.hand_hidden; cfg["scale1_share"] = a.scale1_share; cfg["oi"] = int(a.oi_w > 0) * (2 if a.oi_v2 else 1); cfg["womb"] = a.womb
    state = dict(it=0, hist=[], exams=[])
    fresh_opt = False
    if os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        assert int(ck["cfg"].get("T", 16)) == T, f"reprise : le ckpt est à T={ck['cfg'].get('T', 16)} images, relancer avec --T {ck['cfg'].get('T', 16)}"
        fresh = a.split and not any(k.startswith("pred.b_") for k in ck["m"])   # œil d'un bébé à prédicteur unique -> corps/monde NEUFS
        if fresh: m.load_state_dict({k: w for k, w in ck["m"].items() if not k.startswith("pred.")}, strict=False); print("œil repris, prédicteur CORPS / MONDE neuf", flush=True)
        else:
            res_ = m.load_state_dict(ck["m"], strict=False)            # une tête GESTES MANQUANTS neuve peut manquer au ckpt (rien d'autre)
            bad_ = [k for k in res_.missing_keys if not k.startswith(("goal.", "mv_", "co_", "fl_", "oi."))] + list(res_.unexpected_keys)
            assert not bad_, f"reprise : clés incompatibles {bad_[:5]}"
            new_goal = any(k.startswith("goal.") for k in res_.missing_keys)
            if new_goal: fresh_opt = True; print("tête GESTES MANQUANTS neuve (le reste repris ; optimiseur neuf)", flush=True)
            if any(k.startswith("mv_") for k in res_.missing_keys): print("SENS DU MOUVEMENT neuf (le reste repris, optimiseur gardé)", flush=True)
            if any(k.startswith("co_") for k in res_.missing_keys): print("MOUVEMENT COMMUN neuf (le reste repris, optimiseur gardé)", flush=True)
            if any(k.startswith("fl_") for k in res_.missing_keys): print("OÙ ÇA VA neuf (le reste repris, optimiseur gardé)", flush=True)
        tgt.load_state_dict(ck["tgt"]); state = ck["state"]
        if "opt" in ck and not fresh and not fresh_opt:                   # un INSTANTANÉ n'a pas l'optimiseur (reprise depuis une étape)
            so = ck["opt"]; n_ = sum(len(g["params"]) for g in so["param_groups"])
            for g in opt.state_dict()["param_groups"][len(so["param_groups"]):]:   # groupe NEUF (sens du mouvement) absent de l'optimiseur repris : ajouté vide
                so["param_groups"].append({**g, "params": list(range(n_, n_ + len(g["params"])))}); n_ += len(g["params"])
            opt.load_state_dict(so)
        if fresh and a.start_it: state["it"] = a.start_it                # œil d'un bébé plus âgé, prédicteur neuf : on rejoue 0d–0e
        if "norm" in ck: st = {**ck["norm"], **({"mv": a.move_thr} if a.move_w > 0 else {})}   # garder la normalisation des sens avec laquelle il a appris
        print(f"REPRISE au pas {state['it']} (étape {stage_of(state['it'])[0]})", flush=True)
    else:
        m.eval(); state["exams"].append(("init", exam(m, tgt, probes, st, VIEW["0a"], a, dev, nv, npf, "init (aléatoire)"))); m.train()
    S = Stream(state["it"], a.bs, a.workers, a.replay, wkw=wkw); md_np, fr_np = layout(nv, npf); ma = None; cur_stats = []; roll_hist = []; roll_obj_hist = []; goal_hist = []; mv_hist = []; co_hist = []
    if a.comove_samecol > 0: S.wkw["same_col"] = a.comove_samecol             # JEU seulement : retiré du monde des examens et des instantanés (cfg_s)
    cfg_s = lambda: {**cfg, "comove_samecol": a.comove_samecol, "wkw": {**{k: x for k, x in cfg["wkw"].items() if k != "same_col"}, **({"obj_scale": a.obj_scale} if a.obj_scale != 1.0 else {})}}
    pw_ = torch.tensor(a.move_pos, device=dev); lpos_ = math.log(a.move_pos)
    def mv_bce(lg, y, w):                                             # « ça bouge ici » : BCE par case (celles qui bougent × --move_pos ; w = poids par case, 0 = ignorée)
        l_ = F.binary_cross_entropy_with_logits(lg.float(), y, pos_weight=pw_, reduction="none"); return (l_ * w).sum() / w.sum().clamp_min(1.0)
    def mv_sep(lg, y, w):                                             # proba (recalée) dite sur les cases qui bougent / sur les immobiles
        p_ = torch.sigmoid(lg.detach().float() - lpos_); wc, wu = w * y, w * (1 - y)
        return torch.stack([(p_ * wc).sum() / wc.sum().clamp_min(1e-6), (p_ * wu).sum() / wu.sum().clamp_min(1e-6)])
    def fl_loss(pf, y, w):                                            # « où ça va » : écart au déplacement par case (unités de 4 px), w = poids par case (0 = ignorée)
        return (F.smooth_l1_loss(pf.float(), y, reduction="none", beta=0.25).sum(-1) * w).sum() / w.sum().clamp_min(1.0)
    def fl_px(pf, y, w):                                              # erreur en px sur les cases qui bougent (w > 0)
        return float(((pf.detach().float() - y).norm(dim=-1) * 4 * w).sum() / w.sum().clamp_min(1e-6))
    fl_hist = []; oi_hist = []; oi_exam = None
    def comove_loss(zc, cidx, FL, k=3):
        """MOUVEMENT COMMUN : latents EN LIGNE (gradient vers l'œil) de la dernière image vue t0 de chaque ligne (t0 ≤ T-2, la suite n'est pas vue)
        -> pour chaque paire de cases de t0 : bougent-elles ENSEMBLE dans les k images qui suivent ? Seules les cases IMMOBILES de t0-1 à t0 comptent
        (DÉBUT du mouvement : sa vitesse passée ne l'aide pas). Chaque case : son PREMIER changement après t0 (instant + déplacement).
        positif : même instant, même déplacement (±1 px) ; négatif : instant ou déplacement différents, ou l'une bouge et l'autre (texturée) reste immobile tout du long."""
        fl, mov, still, chg = FL; B_, d_ = zc.size(0), zc.size(-1); T1 = chg.size(1)
        tw = torch.arange(k, device=dev)
        zf = zc.new_zeros(B_, nv + 3 * T, d_).scatter(1, cidx.unsqueeze(-1).expand(-1, -1, d_), zc)[:, :nv].view(B_, T, npf, d_)
        pv = torch.zeros(B_, nv + 3 * T, device=dev).scatter(1, cidx, 1.0)[:, :nv].view(B_, T, npf) > 0
        t0 = (pv.any(-1) * torch.arange(T, device=dev)).amax(1); ok = t0 <= T - 2; t0c = t0.clamp(max=T - 2); b_ = torch.arange(B_, device=dev)
        pres = pv[b_, t0c] & ok[:, None]; prev = torch.where((t0c > 0)[:, None], chg[b_, (t0c - 1).clamp_min(0)], torch.zeros_like(pres))
        keep = pres & ~prev; tt = (t0c[:, None] + tw).clamp(max=T1 - 1); inw = (t0c[:, None] + tw) <= T1 - 1     # (B, k) instants de la fenêtre
        cw_ = chg[b_[:, None], tt] & inw[..., None]; fc = torch.where(cw_.any(1), cw_.float().argmax(1), k)          # 1er changement de chaque case (k = aucun)
        tf = tt.gather(1, fc.clamp(max=k - 1)); mi = (fc < k) & mov.gather(1, tf.unsqueeze(1)).squeeze(1) & keep                             # il bouge (déplacement sûr) à son 1er changement
        si = still[b_[:, None], tt].masked_fill(~inw[..., None], True).all(1) & keep & (fc == k)                       # texturé, immobile toute la fenêtre
        f_ = fl.gather(1, tf[:, None, :, None].expand(-1, 1, -1, 2)).squeeze(1)
        u = F.normalize(m.co_proj(F.layer_norm(zf[b_, t0c].float(), (d_,))), dim=-1); lg = m.co_s.exp() * torch.einsum("bid,bjd->bij", u, u) + m.co_b
        same = ((f_.unsqueeze(2) - f_.unsqueeze(1)).abs().amax(-1) <= 1) & (fc.unsqueeze(2) == fc.unsqueeze(1)); mm = mi.unsqueeze(2) & mi.unsqueeze(1)
        pos = mm & same & ~torch.eye(npf, dtype=torch.bool, device=dev); neg = (mm & ~same) | (mi.unsqueeze(2) & si.unsqueeze(1)) | (si.unsqueeze(2) & mi.unsqueeze(1))
        l_ = F.binary_cross_entropy_with_logits(lg, pos.float(), reduction="none"); np_, nn_ = pos.sum().clamp_min(1), neg.sum().clamp_min(1)
        p_ = torch.sigmoid(lg.detach())
        return 0.5 * ((l_ * pos).sum() / np_ + (l_ * neg).sum() / nn_), [float((p_ * pos).sum() / np_), float((p_ * neg).sum() / nn_), float(pos.sum()) / B_, float(neg.sum()) / B_]
    md_t, fr_t = torch.from_numpy(md_np).to(dev), torch.from_numpy(fr_np).to(dev)
    while state["it"] < a.total:
        it = state["it"] = state["it"] + 1; stage, f = stage_of(it); S.stage = stage; v = view_at(stage, f)
        wb = it <= a.womb; keepm = (md_np != 0) if wb else np.ones(len(md_np), bool)   # DANS LE VENTRE : AVEUGLE (user : « aveugle c'est aveugle, c'est pas voir rien ») — la vue n'existe pas :
        #   ni dans ce qu'il perçoit, ni dans ce qu'il doit deviner ; il bouge, s'entend, sent son bras (1er essai : image uniforme dans le calcul = 95 % de cases triviales -> il n'apprenait pas ses gestes)
        fe = min(1.0, (it - starts[4]) / max(1, (a.world_end or a.total) - starts[4]))   # avancement dans 0e (figé après --world_end)
        if a.outside: S.wkw["p_out"] = {"0d": 0.1 + 0.2 * f, "0e": 0.3 + (0.3 if a.calm == 2 else 0.4) * fe}.get(stage, 0.0)
        if a.calm == 1: S.wkw["calm"] = {"0d": 1 - 0.6 * f, "0e": 0.4 * (1 - fe)}.get(stage, 1.0)
        if a.calm == 2: S.wkw["calm"] = {"0d": 1 - 0.3 * f, "0e": 0.7 - 0.4 * fe}.get(stage, 1.0)   # LENT : jamais chaotique (1 -> 0.7 -> 0.3)
        if a.blocks: S.wkw["blocks"] = {"0d": 1.0, "0e": 1.0 - 0.7 * fe}.get(stage, 1.0)          # BLOCS d'abord, glissades ensuite
        if a.scale1_share > 0: S.wkw["obj_scale"] = 1.0 if rng.random() < a.scale1_share else a.obj_scale   # TAILLES mêlées (la tâche Push-T : T de taille 1)
        lr_f = min(1.0, it / 3000) * (0.05 + 0.95 * (1 + math.cos(math.pi * it / a.total)) / 2)
        if a.lr_restart and it > a.lr_restart:                       # nouveau cycle (prolongation au-delà de la fin prévue)
            u = (it - a.lr_restart) / max(1, a.total - a.lr_restart)
            lr_f = min(1.0, (it - a.lr_restart) / 1000) * a.lr_peak * (0.05 + 0.95 * (1 + math.cos(math.pi * u)) / 2)
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_f
            if g.get("oi"):                                          # IMAGINATION PAR OBJET : montée sur 500 pas à partir de --oi_from, puis cosinus jusqu'à la fin
                ko_ = it - a.oi_from; g["lr"] = a.oi_lr * min(1.0, ko_ / 500) * (0.05 + 0.95 * (1 + math.cos(math.pi * ko_ / max(1, a.total - a.oi_from))) / 2) if ko_ > 0 else 0.0
                if a.oi_restart and it > a.oi_restart: kr_ = it - a.oi_restart; g["lr"] = a.oi_lr * min(1.0, kr_ / 500) * (0.05 + 0.95 * (1 + math.cos(math.pi * kr_ / max(1, a.total - a.oi_restart))) / 2)
                continue
            if g.get("goal"):                                        # tête GESTES MANQUANTS : même forme de cycle, sans le --lr_peak de la relance
                if a.lr_restart and it > a.lr_restart:
                    u_ = (it - a.lr_restart) / max(1, a.total - a.lr_restart)
                    g["lr"] = a.lr * a.goal_lr * min(1.0, (it - a.lr_restart) / 500) * (0.05 + 0.95 * (1 + math.cos(math.pi * u_)) / 2)
                else: g["lr"] = a.lr * a.goal_lr * lr_f
        bt_ = S.next()
        if a.curious > 1:                                            # CURIOSITÉ : il essaie plus de choses qu'il n'en étudie, et étudie surtout ce qui
            cands = [bt_] + [S.next() for _ in range(a.curious - 1)]  # le SURPREND encore (erreur d'imagination actuelle) — tirage ∝ surprise
            bt_ = {k: torch.cat([c_[k] for c_ in cands]) for k in bt_}
            with torch.no_grad(), torch.autocast("cuda", dtype=ADT, enabled=AMP_ON):
                errs_ = []
                for i0 in range(0, len(bt_["X"]), a.bs):
                    tk_, cm_ = to_tok0({k: x[i0:i0 + a.bs] for k, x in bt_.items()}, st, v, a.P, dev); Bc, Nc, _ = tk_.shape
                    z_ = F.layer_norm(tgt(tk_, torch.arange(Nc, device=dev).expand(Bc, -1)).float(), (a.d,)); t0c = int(rng.integers(3, T - 2))
                    ci_ = torch.from_numpy(np.where((fr_np <= t0c) & keepm)[0]).to(dev).expand(Bc, -1); ti_ = torch.from_numpy(np.where((fr_np > t0c) & keepm)[0]).to(dev).expand(Bc, -1)
                    pr_ = m.pred(m.context(_gather(tk_, ci_), ci_), ti_, cm_, ci_).float()
                    errs_.append((pr_ - _gather(z_, ti_)).abs().mean((1, 2)))
                e_ = torch.cat(errs_).clamp_min(1e-6)
            had_c = (bt_["TOUCH"].abs().sum((1, 2)) > 0).float()
            if a.push_share > 0:                                     # ESSAI (13 nov. 2026) : part du lot tirée parmi les séquences où il a SENTI un contact (toujours ∝ surprise)
                hc_ = had_c.to(e_.device); ic_, in_ = torch.where(hc_ > 0)[0], torch.where(hc_ == 0)[0]; npu = min(len(ic_), int(round(a.push_share * a.bs))); pk_ = []
                if npu: pk_.append(ic_[torch.multinomial(e_[ic_], npu, replacement=False)])
                if a.bs - npu > 0:
                    po_ = in_ if len(in_) >= a.bs - npu else torch.tensor([i_ for i_ in range(len(e_)) if not npu or i_ not in set(pk_[0].tolist())], device=e_.device)
                    pk_.append(po_[torch.multinomial(e_[po_], a.bs - npu, replacement=False)])
                pick = torch.cat(pk_).cpu()
            else: pick = torch.multinomial(e_ / e_.sum(), a.bs, replacement=False).cpu()
            cur_stats.append((float(had_c.mean()), float(had_c[pick].mean())))
            bt_ = {k: x[pick] for k, x in bt_.items()}
        if a.hand_hidden > 0 and stage in ("0d", "0e"):                # MAIN CACHÉE : dans une part des séquences de JEU il ne se voit pas (il se sent) — pas pendant « mon bras / mes mains »,
            #   où sa main est la seule chose à voir (1er lancement du bébé v2, 14 nov. 2026 : main cachée dès 0a -> fin 0a « vu ici/senti là » 55 % au lieu de 75–82 %, bras 0 % au lieu de +7 à +36 %)
            assert "XNH" in bt_, "--hand_hidden : le monde doit rendre les images sans sa main"
            hid_ = torch.from_numpy(rng.random(len(bt_["X"])) < (a.hh_low if a.hh_low >= 0 and it <= a.hh_until else a.hand_hidden))
            bt_ = {**bt_, "X": torch.where(hid_.view(-1, 1, 1, 1, 1), bt_["XNH"], bt_["X"])}
        bt_all = bt_; opt.zero_grad()                                         # ACCUMULATION (--accum k) : le lot est traité en k morceaux (GPU 16 Go : Kaggle/T4)
        for mb_ in range(a.accum):
            bt_ = {k: x[mb_::a.accum] for k, x in bt_all.items()} if a.accum > 1 else bt_all
            tok, cmd = to_tok0(bt_, st, v, a.P, dev); B, N, _ = tok.shape
            pairs = masks0(B, nP, nv, rng, a.n_masks, a.touch_masks, a.fut_share, a.touch_share, a.eyes_share, a.fut_max, a.solo_share); full = torch.arange(N, device=dev).expand(B, -1)
            if wb:                                                       # aveugle : les devinettes ne portent que sur l'ouïe, le toucher, le bras (celles de vue tombent)
                pairs = [(c_ & keepm, g_ & keepm) for c_, g_ in pairs]; pairs = [(c_, g_) for c_, g_ in pairs if c_[0].any() and g_[0].any()]
                if not pairs: t0w = int(rng.integers(3, T - 2)); pairs = [(np.broadcast_to((fr_np <= t0w) & keepm, (B, N)).copy(), np.broadcast_to((fr_np > t0w) & keepm, (B, N)).copy())]
            contact = (bt_["TOUCH"].to(dev).abs().sum(-1) > 0).float()                 # (B, T) frames avec contact
            with torch.autocast("cuda", dtype=ADT, enabled=AMP_ON):
                with torch.no_grad():
                    if a.levels:
                        z_top, z_low = tgt(tok, full, levels=True); z = F.layer_norm(z_top.float(), (a.d,)); z_low = F.layer_norm(z_low.float(), (a.d,))
                    else: z = F.layer_norm(tgt(tok, full).float(), (a.d,))
                    if a.std_tgt:                                       # écart-type courant PAR SENS et PAR DIMENSION des cibles
                        for k_ in range(4): m.tstd[k_].mul_(0.99).add_(0.01 * z[:, md_t == k_].reshape(-1, a.d).std(0))
                wmot = None
                if a.motion_w > 0:                                          # poids par case : changement du latent cible d'une image à l'autre
                    zv_ = z[:, :nv].view(B, T, npf, -1); ch_ = (zv_[:, 1:] - zv_[:, :-1]).abs().mean(-1); ch_ = torch.cat([ch_[:, :1], ch_], 1)
                    wv_ = (ch_ / ch_.mean((1, 2), keepdim=True).clamp_min(1e-8)).pow(a.motion_w).clamp(max=5.0).reshape(B, nv)
                    wmot = torch.cat([wv_, torch.ones(B, N - nv, device=dev)], 1)
                jl = 0.0; summ = []; bk = {}; rl = torch.zeros((), device=dev); cl = torch.zeros((), device=dev); ll = torch.zeros((), device=dev)
                co_l = torch.zeros((), device=dev); FL = flow_cells(bt_["X"].to(dev).float() / 255.0, a.P) if a.comove_w > 0 or a.flow_w > 0 else None
                fl_r, fl_i, fl_k = (torch.zeros((), device=dev) for _ in range(3)); fe_ = [float("nan")] * 3
                if a.flow_w > 0:                                         # OÙ ÇA VA, branche RÉELLE : la tête apprend à lire le déplacement par case dans les VRAIS latents
                    mvf_ = FL[1].float(); FT = FL[0] / 4.0 * mvf_.unsqueeze(-1); wf_ = a.flow_pos * mvf_ + (~FL[3]).float()   # (B, T-1, npf[, 2]) : cases sûres × flow_pos, inchangées × 1, douteuses ignorées
                    zv_f = z[:, :nv].view(B, T, npf, -1); pf_r = m.fl_head(zv_f[:, 1:], zv_f[:, :-1]); fl_r = fl_loss(pf_r, FT, wf_); fe_[0] = fl_px(pf_r, FT, mvf_)
                ml_r, ml_i, ml_k = (torch.zeros((), device=dev) for _ in range(3)); sep_ = [torch.full((2,), float("nan"), device=dev) for _ in range(3)]
                if a.move_w > 0:                                         # SENS DU MOUVEMENT, branche RÉELLE : la tête apprend à lire « ça bouge ici » dans les VRAIS latents
                    MV = tok[:, :nv, -1].view(B, T, npf); zv_m = z[:, :nv].view(B, T, npf, -1)
                    felt_m = contact.clone(); felt_m[:, 1:] = torch.maximum(felt_m[:, 1:], contact[:, :-1])       # contact senti à t ou t-1
                    wm_ = (1 + a.contact_w * felt_m).unsqueeze(-1).expand(-1, -1, npf)                            # les instants de CONTACT comptent plus
                    lg_r = m.mv_head(zv_m[:, 1:], zv_m[:, :-1]); ml_r = mv_bce(lg_r, MV[:, 1:], wm_[:, 1:]); sep_[0] = mv_sep(lg_r, MV[:, 1:], torch.ones_like(MV[:, 1:]))
                cw = a.ctx_w * min(1.0, max(0.0, (it - a.ctx_from) / max(1, a.ctx_ramp)))     # poids courant de la perte de contexte
                if a.split:                                                 # le bras réellement SENTI -> état du corps du monde ; lecture des 4 nombres
                    braw = tok[:, nv + 2 * T:, :4].float(); bk = dict(body_real=braw)
                    rl = F.mse_loss(m.pred.read(z[:, md_t == 3].detach().float()), braw)
                for c_, g_ in pairs:
                    cidx, tidx = _idx(torch.from_numpy(c_).to(dev)), _idx(torch.from_numpy(g_).to(dev))
                    if a.levels:                                            # PYRAMIDE : l'œil rend le haut ET l'étage bas
                        zc, zl_c = m.enc(_gather(tok, cidx), cidx, levels=True)
                        ctx_in = m.fuse(torch.cat([F.layer_norm(zc, (a.d,)), F.layer_norm(zl_c, (a.d,))], -1))
                    elif a.regs: zc, rg_ = m.enc(_gather(tok, cidx), cidx, regs=True); ctx_in = torch.cat([zc, rg_], 1)   # cases-endroits + CASES RÉSUMÉ
                    else: tkc_ = _gather(tok, cidx); zc = m.enc(tkc_, cidx); ctx_in = m.hear(zc, tkc_, cidx) if m.mv else zc   # (1) il ENTEND où ça vient de bouger
                    summ.append(zc.float().mean(1))
                    if a.comove_w > 0:                                  # MOUVEMENT COMMUN : la dernière image vue dit quelles cases vont bouger ENSEMBLE
                        cl_, cs_ = comove_loss(zc, cidx, FL); co_l = co_l + cl_ / len(pairs); co_hist.append(cs_)
                    if cw > 0 and a.ctx_on in ("enc", "enc_low"):          # INTERVENTION 1 dans l'ŒIL : ses cases visibles décrivent leur endroit
                        if a.ctx_on == "enc_low": dc = F.layer_norm(zl_c.float(), (a.d,)) - _gather(z_low, cidx)   # ZOOM : seul l'étage FIN devient local
                        else: dc = F.layer_norm(zc.float(), (a.d,)) - _gather(z, cidx)
                        cl = cl + (dc ** 2 if a.loss == "mse" else dc.abs()).mean() / len(pairs)
                        if a.levels:
                            o_, ol_ = m.pred(ctx_in, tidx, cmd, cidx, ret_low=True); dif = o_.float() - _gather(z, tidx); dl_ = ol_.float() - _gather(z_low, tidx)
                            ll = ll + (dl_ ** 2 if a.loss == "mse" else dl_.abs()).mean() / len(pairs)
                        else: o_p = m.pred(ctx_in, tidx, cmd, cidx, **bk).float(); dif = o_p - _gather(z, tidx)
                    elif cw > 0:                                            # INTERVENTION 1 : les cases visibles décrivent leur endroit
                        out_, oc_ = m.pred(zc, tidx, cmd, cidx, ret_ctx=True); dc = oc_.float() - _gather(z, cidx)
                        cl = cl + (dc ** 2 if a.loss == "mse" else dc.abs()).mean() / len(pairs); dif = out_.float() - _gather(z, tidx)
                    elif a.levels:
                        o_, ol_ = m.pred(ctx_in, tidx, cmd, cidx, ret_low=True); dif = o_.float() - _gather(z, tidx); dl_ = ol_.float() - _gather(z_low, tidx)
                        ll = ll + (dl_ ** 2 if a.loss == "mse" else dl_.abs()).mean() / len(pairs)
                    else: o_p = m.pred(ctx_in, tidx, cmd, cidx, **bk).float(); dif = o_p - _gather(z, tidx)
                    dif = dif ** 2 if a.loss == "mse" else dif.abs()        # mse : gradient ∝ erreur -> les cases qui CHANGENT dominent (L1 : vote « rien ne change »)
                    if a.std_tgt:                                       # RELATIF : poids moyen 1 par sens (run 2a : 1/std absolu -> EFFONDREMENT)
                        ts_ = m.tstd.clamp_min(0.05); dif = dif * (ts_.mean(1, keepdim=True) / ts_)[md_t[tidx]]
                    w_ = 1 + a.contact_w * torch.gather(contact, 1, fr_t[tidx])              # les instants de CONTACT comptent plus
                    if wmot is not None: w_ = w_ * torch.gather(wmot, 1, tidx)               # ce qui BOUGE compte plus
                    if a.surprise_w > 0:                                # ATTENTION À LA SURPRISE (ce qui est mal prédit compte plus ; moyenne 1)
                        e_ = dif.mean(-1).detach(); w_ = w_ * (e_ / e_.mean().clamp_min(1e-8)).pow(a.surprise_w).clamp(max=5.0)
                    jl = jl + (dif.mean(-1) * w_).sum() / w_.sum()
                    if a.move_w > 0:                                    # (2) branche IMAGINÉE : la même tête, GELÉE, doit lire le vrai mouvement dans ce qu'il imagine
                        im_ = torch.zeros(B, N, device=dev).scatter(1, tidx, 1.0)[:, :nv].view(B, T, npf)[:, 1:]    # cases de vue imaginées
                        if float(im_.sum()) > 0:
                            fz_ = z.scatter(1, tidx.unsqueeze(-1).expand(-1, -1, a.d), o_p)[:, :nv].view(B, T, npf, -1)   # vrais latents, sauf les cases imaginées
                            lg_i = m.mv_head(fz_[:, 1:], fz_[:, :-1], frozen=True)
                            ml_i = ml_i + mv_bce(lg_i, MV[:, 1:], wm_[:, 1:] * im_) / len(pairs); sep_[1] = mv_sep(lg_i, MV[:, 1:], im_)
                    if a.flow_w > 0:                                    # branche IMAGINÉE : la même tête, GELÉE, doit lire le vrai déplacement dans ce qu'il imagine
                        imf_ = torch.zeros(B, N, device=dev).scatter(1, tidx, 1.0)[:, :nv].view(B, T, npf)[:, 1:]
                        if float(imf_.sum()) > 0:
                            fzf_ = z.scatter(1, tidx.unsqueeze(-1).expand(-1, -1, a.d), o_p)[:, :nv].view(B, T, npf, -1)
                            pf_i = m.fl_head(fzf_[:, 1:], fzf_[:, :-1], frozen=True)
                            fl_i = fl_i + fl_loss(pf_i, FT, wf_ * imf_) / len(pairs); fe_[1] = fl_px(pf_i, FT, mvf_ * imf_)
                jl = jl / len(pairs); il = torch.zeros((), device=dev)
                if a.inv_w > 0 and not wb:                               # CONTINGENCE : vision SEULE (le bras serait un raccourci) — pas dans le ventre
                    ts = torch.from_numpy(rng.choice(np.arange(1, T), a.inv_k, replace=False)).to(dev)
                    zv = m.enc(tok[:, :nv], full[:, :nv]).view(B, T, npf, -1)
                    il = F.smooth_l1_loss(m.inv(zv[:, ts - 1].flatten(0, 1), zv[:, ts].flatten(0, 1)).float(), cmd[:, ts].flatten(0, 1))
                al, gap = torch.zeros((), device=dev), torch.zeros((), device=dev)
                if a.act_w > 0:                                          # CONTRASTE D'ACTION (« compare avec un autre geste »)
                    t0_ = int(rng.integers(3, T - 2)); cm_ = torch.from_numpy(fr_np <= t0_).to(dev)
                    if a.act_focus: tidx_ = torch.where(~cm_ & (md_t == 0))[0].expand(B, -1)                  # CIBLÉ : la VUE future
                    else: tidx_ = torch.where(~cm_ & (md_t != 1))[0].expand(B, -1)                          # futur, sans l'ouïe
                    cidx_ = torch.where(cm_)[0].expand(B, -1)
                    zc_ = m.context(_gather(tok, cidx_), cidx_); zt_ = _gather(z, tidx_)
                    cmd_l = cmd.clone(); cmd_l[:, t0_ + 1:] = cmd.roll(1, 0)[:, t0_ + 1:]                    # mêmes souvenirs, AUTRES gestes futurs
                    wf_ = None
                    if a.act_focus:                                      # poids par case : (il SENT un contact à cette image ou juste avant) × (la case CHANGE)
                        zv_ = z[:, :nv].view(B, T, npf, -1); ch_ = (zv_[:, 1:] - zv_[:, :-1]).abs().mean(-1)
                        ch_ = torch.cat([torch.zeros_like(ch_[:, :1]), ch_], 1)                                   # (B, T, npf) changement depuis l'image d'avant
                        felt = contact.clone(); felt[:, 1:] = torch.maximum(felt[:, 1:], contact[:, :-1])         # contact senti à t ou t-1
                        ft_ = fr_t[tidx_[0]]; pc_ = tidx_[0] % npf
                        chg = ch_[:, ft_, pc_]; chg = (chg > chg.mean(1, keepdim=True)).float()                   # cases qui changent plus que la moyenne
                        wf_ = torch.gather(felt, 1, ft_.expand(B, -1)) * chg                                      # (B, cibles)
                    def err_(c):
                        d_ = m.pred(zc_, tidx_, c, cidx_).float() - zt_
                        d_ = (d_ ** 2 if a.loss == "mse" else d_.abs()).mean(2)
                        return d_.mean(1) if wf_ is None else (d_ * wf_).sum(1) / wf_.sum(1).clamp_min(1.0)
                    e_t, e_l = err_(cmd), err_(cmd_l)
                    ok_ = torch.ones(B, device=dev) if wf_ is None else (wf_.sum(1) > 0).float()               # séquences où il a senti un contact (sinon rien à comparer)
                    al = (F.relu(e_t - e_l + a.act_margin * e_t.detach()) * ok_).sum() / ok_.sum().clamp_min(1.0)
                    gap = (((e_l - e_t) / e_t.clamp_min(1e-6)) * ok_).sum().detach() / ok_.sum().clamp_min(1.0)
                ro_l = torch.zeros((), device=dev); ro_e = []; ro_o = []
                if a.roll_w > 0:                                         # DÉROULE (idée user « un geste à la fois ») : imaginer l'image suivante, puis REPARTIR
                    K_ = a.roll_k; t0s = np.arange(3, T - 1 - K_)           # de ce qu'il vient d'imaginer (tous les sens) pour la suivante, etc.
                    if a.roll_obj > 0:                                   # OBJET : fenêtre tirée là où il SENT des contacts (toucher, pas de position privilégiée)
                        nc_ = np.array([float((contact[:, s_:s_ + K_].sum(1) > 0).sum()) for s_ in t0s]) + 0.5
                        t0r = int(rng.choice(t0s, p=nc_ / nc_.sum()))
                    else: t0r = int(rng.choice(t0s))
                    cid = torch.from_numpy(np.where((fr_np <= t0r) & keepm)[0]).to(dev).expand(B, -1)   # vrai passé jusqu'à t0r
                    cx = m.context(_gather(tok, cid), cid); cs_, cm_ = cx.float().std(-1).mean().detach(), cx.float().mean(-1).mean().detach()
                    if a.roll_obj > 0:
                        zv_r = z[:, :nv].view(B, T, npf, -1); chr_ = (zv_r[:, 1:] - zv_r[:, :-1]).abs().mean(-1)
                        chr_ = torch.cat([torch.zeros_like(chr_[:, :1]), chr_], 1)                       # (B, T, npf) changement depuis l'image d'avant
                    if a.move_w > 0: prv_m = z[:, t0r * npf:(t0r + 1) * npf]     # la dernière image VUE (vrais latents) : point de départ du mouvement
                    if a.flow_w > 0: prv_f = z[:, t0r * npf:(t0r + 1) * npf]
                    for k_ in range(1, K_ + 1):
                        fi = torch.from_numpy(np.where((fr_np == t0r + k_) & keepm)[0]).to(dev).expand(B, -1)    # TOUS les jetons de l'image t0r+k
                        o_ = m.pred(cx, fi, cmd, cid).float(); d_ = o_ - _gather(z, fi)
                        d_ = (d_ ** 2 if a.loss == "mse" else d_.abs()).mean(-1)
                        w_r = torch.gather(wmot, 1, fi) if wmot is not None else torch.ones_like(d_)
                        if a.roll_obj > 0:                               # cases de VUE qui changent plus que la moyenne de l'image, une fois qu'il a SENTI un
                            isv = md_t[fi[0]] == 0; pc_ = fi[0][isv] % npf   # contact (t0r..t0r+k) : ce que son geste a mis en mouvement (objet poussé, + sa main)
                            ch_k = chr_[:, t0r + k_][:, pc_]; ch_k = (ch_k > ch_k.mean(1, keepdim=True)).float()
                            felt_k = contact[:, t0r:t0r + k_ + 1].amax(1, keepdim=True)
                            wo_ = torch.zeros_like(d_); wo_[:, isv] = felt_k * ch_k
                            w_r = w_r * (1 + a.roll_obj * wo_)
                            ro_o.append(float((d_ * wo_).sum() / wo_.sum().clamp_min(1.0)))
                        e_k = (d_ * w_r).sum() / w_r.sum(); ro_l = ro_l + e_k / K_; ro_e.append(float(e_k))
                        o_in = o_ * cs_ + cm_
                        if a.move_w > 0:                                 # (3) le mouvement lu dans l'image DÉROULÉE (vue = les npf premiers jetons de l'image), puis RÉENTENDU
                            cur_m = o_[:, :npf]; lg_k = m.mv_head(cur_m, prv_m, frozen=True); prv_m = cur_m
                            ml_k = ml_k + mv_bce(lg_k, MV[:, t0r + k_], wm_[:, t0r + k_]) / K_; sep_[2] = mv_sep(lg_k, MV[:, t0r + k_], torch.ones_like(lg_k))
                            o_in = o_in + F.pad(torch.sigmoid(lg_k.float() - lpos_), (0, fi.size(1) - npf)).unsqueeze(-1) * m.mv_in.float()
                        if a.flow_w > 0:                                 # « où ça va » lu dans l'image DÉROULÉE
                            pf_k = m.fl_head(o_[:, :npf], prv_f, frozen=True); prv_f = o_[:, :npf]
                            fl_k = fl_k + fl_loss(pf_k, FT[:, t0r + k_ - 1], wf_[:, t0r + k_ - 1]) / K_; fe_[2] = fl_px(pf_k, FT[:, t0r + k_ - 1], mvf_[:, t0r + k_ - 1])
                        if k_ < K_:                                      # l'IMAGINÉ devient du passé (remis à l'échelle des latents de contexte, même règle que av_plan0 --chain)
                            cx = torch.cat([cx, o_in.to(cx.dtype)], 1); cid = torch.cat([cid, fi], 1)
                gl = torch.zeros((), device=dev)
                if a.goal_w > 0:                                         # GESTES MANQUANTS : maintenant (passé seul) + image-but K plus loin -> les K gestes
                    Kg = int(rng.integers(1, a.goal_k + 1)); t0s_g = np.arange(2, T - Kg)
                    if a.goal_obj > 0:                                   # surtout là où il SENT des contacts (ce qu'il pousse)
                        ncg = np.array([float((contact[:, s_ + 1:s_ + Kg + 1].sum(1) > 0).sum()) for s_ in t0s_g]) * a.goal_obj + 0.5
                        t0g = int(rng.choice(t0s_g, p=ncg / ncg.sum()))
                    else: t0g = int(rng.choice(t0s_g))
                    tok_g = tok
                    if a.goal_nohand:                                    # but « objet seulement » : l'image t0+K SANS sa main (le vrai but de Push-T)
                        bg_ = dict(bt_); bg_["X"] = bt_["XNH"]; tok_g, _ = to_tok0(bg_, st, v, a.P, dev)
                    zn_, zg_, za_ = goal_encode(m.enc, tok, tok_g, t0g, Kg, nv, npf, T, fr_np)   # maintenant + but vus ENSEMBLE (rien entre les deux)
                    pg = m.goal(zn_, zg_, za_, Kg)[:, :Kg].float(); yg = cmd[:, t0g + 1:t0g + Kg + 1].float()
                    gl = F.smooth_l1_loss(pg, yg)
                    with torch.no_grad():                                # R² (0 = deviner la moyenne du lot) : tous, 1er geste, séquences où il pousse (contact senti)
                        r2 = lambda p_, y_: float(1 - ((p_ - y_) ** 2).sum() / ((y_ - y_.mean((0, 1), keepdim=True)) ** 2).sum().clamp_min(1e-8))
                        hc = contact[:, t0g + 1:t0g + Kg + 1].amax(1) > 0
                        goal_hist.append((r2(pg, yg), r2(pg[:, :1], yg[:, :1]), r2(pg[hc], yg[hc]) if int(hc.sum()) > 4 else float("nan"), Kg))
            ol = torch.zeros((), device=dev)
            if a.oi_w > 0 and it > a.oi_from:                            # ÉTAPES 5–6 : imaginer les objets PAS À PAS (un geste, une image), puis tous les sens depuis la même scène imaginée
                ko = it - a.oi_from; km = 1 if ko <= a.oi_warm else int(min(a.oi_kmax, 1 + (a.oi_kmax - 1) * (ko - a.oi_warm) / max(1, a.oi_grow)))
                kp_ = np.arange(1, km + 1, dtype=float); k_o = int(rng.choice(km, p=kp_ / kp_.sum())) + 1; t_o = int(rng.integers(3, T - k_o))
                zf_ = z.float(); Zv = zf_[:, :nv].view(B, T, npf, -1); Zs = zf_[:, nv:].view(B, 3, T, -1); Z0 = Zv[:, t_o]
                if a.oi_eye:                                             # l'œil EN LIGNE voit le passé jusqu'à t : ses cases de l'image t (le gradient remonte dans l'œil)
                    ci_o = torch.from_numpy(np.where(fr_np <= t_o)[0]).to(dev).expand(B, -1)
                    with torch.autocast("cuda", dtype=ADT, enabled=AMP_ON): zo_ = m.enc(_gather(tok, ci_o), ci_o)
                    Z0 = F.layer_norm(zo_[:, (ci_o[0] >= t_o * npf) & (ci_o[0] < (t_o + 1) * npf)].float(), (a.d,))
                S0 = Zs[:, :, t_o]
                if a.oi_past:                                            # le PRÉSENT COMME AU JEU : l'œil-cible n'a vu que le passé (sans gradient ; les cibles restent celles de l'œil complet)
                    with torch.no_grad(), torch.autocast("cuda", dtype=ADT, enabled=AMP_ON):
                        vi_o = torch.arange((t_o + 1) * npf, device=dev).expand(B, -1)
                        Z0 = F.layer_norm(tgt(tok[:, :(t_o + 1) * npf], vi_o)[:, -npf:].float(), (a.d,))
                        ci_p = torch.from_numpy(np.where(fr_np <= t_o)[0]).to(dev); zp_ = F.layer_norm(tgt(tok[:, ci_p], ci_p.expand(B, -1)).float(), (a.d,))
                        S0 = torch.stack([zp_[:, int((ci_p == nv + j_ * T + t_o).nonzero()[0, 0])] for j_ in range(3)], 1)
                sens_on = it > a.oi_sens_from
                pl_, f_o, o_o, (_, _, SN_) = m.oi.roll(Z0, cmd.float(), tok[:, nv + 2 * T:, :4].float(), tok[:, nv + T:nv + 2 * T, :16 if a.bras else 8].float(), t_o, k_o, zero_flow=ko <= a.oi_warm, sens=S0 if sens_on else None, noise=(a.oi_noise, a.oi_sens_noise, a.oi_sens_drop) if a.oi_v2 and (a.oi_noise > 0 or a.oi_sens_noise > 0 or a.oi_sens_drop > 0) else None)
                if a.oi_chg_w > 0:                                       # SURPOIDS là où les latents-cibles CHANGENT vraiment depuis le présent (horloge retirée = moyenne du lot, par case) : tout dans les latents
                    ol = 0.0; cw_m = 0.0
                    for j, q in enumerate(pl_):
                        dz_ = Zv[:, t_o + j + 1] - Zv[:, t_o]; c_ = (dz_ - dz_.mean(0, keepdim=True)).norm(dim=-1)            # (B, npf) changement propre à la scène
                        w_ = 1.0 + a.oi_chg_w * (c_ / c_.mean(1, keepdim=True).clamp_min(1e-6) - 1.0).clamp(0.0, 4.0)       # poids normal partout, surpoids au-dessus de la moyenne de l'image
                        ol = ol + (w_.detach() * F.smooth_l1_loss(q, Zv[:, t_o + j + 1], beta=0.1, reduction="none").mean(-1)).mean(); cw_m += float(w_.max(1).values.mean())
                    ol = ol / k_o + a.oi_still * f_o.abs().mean() / k_o; cw_m /= k_o
                else: ol = sum(F.smooth_l1_loss(q, Zv[:, t_o + j + 1], beta=0.1) for j, q in enumerate(pl_)) / k_o + a.oi_still * f_o.abs().mean() / k_o
                if a.oi_v2 and m.oi.last_gate is not None: ol = ol + a.oi_move_w * m.oi.last_gate.float().mean()
                oi_c = [float(F.smooth_l1_loss(pl_[-1].detach(), Zv[:, t_o + k_o], beta=0.1)), float(F.smooth_l1_loss(Zv[:, t_o], Zv[:, t_o + k_o], beta=0.1)), float(f_o.detach().norm(dim=-1).mean()) * a.P, float(km), float("nan"), float((m.oi.last_gate > 0.5).float().mean()) if a.oi_v2 and m.oi.last_gate is not None else float("nan"), float(m.oi.last_gate.float().mean()) if a.oi_v2 and m.oi.last_gate is not None else float("nan"), cw_m if a.oi_chg_w > 0 else float("nan")]
                if sens_on:
                    rs_w = min(1.0, (it - a.oi_sens_from) / a.oi_sens_ramp) if a.oi_sens_ramp > 0 else 1.0
                    sl_ = sum(F.smooth_l1_loss(x, Zs[:, :, t_o + j + 1], beta=0.1) for j, x in enumerate(SN_)) / k_o; ol = ol + rs_w * a.oi_sens_w * sl_; oi_c[4] = float(sl_)
                    if a.oi_nce > 0:                                     # contraste : le sens imaginé de CETTE scène, pas celui des autres scènes du lot
                        for j, x in enumerate(SN_):
                            y_ = Zs[:, :, t_o + j + 1]; mu_ = y_.mean(0, keepdim=True); lg_ = torch.einsum("bsd,csd->sbc", F.normalize(x - mu_, dim=-1), F.normalize(y_ - mu_, dim=-1)) / 0.1
                            ol = ol + rs_w * a.oi_nce * F.cross_entropy(lg_.reshape(-1, lg_.size(-1)), torch.arange(lg_.size(-1), device=dev).repeat(3)) / k_o
                oi_hist.append(oi_c)
                if len(oi_hist) > 1000: del oi_hist[:-500]
            sr = torch.zeros((), device=dev)
            if a.sig_w > 0 and not a.freeze_eye:
                with torch.autocast("cuda", enabled=False): sr = sigreg(torch.cat(summ).float())
            loss = jl + a.inv_w * il + a.sig_w * sr + a.act_w * al + rl + cw * cl + a.low_w * ll + a.roll_w * ro_l + a.goal_w * gl + a.move_w * (ml_r + ml_i + ml_k) + a.comove_w * co_l + a.flow_w * (fl_r + fl_i + fl_k) + a.oi_w * ol
            if a.flow_w > 0:
                fl_hist.append(fe_ + [float(mvf_.mean())])
                if len(fl_hist) > 1000: del fl_hist[:-500]
            if a.move_w > 0:
                mv_hist.append(torch.cat([MV[:, 1:].mean().view(1), *sep_]).tolist())
                if len(mv_hist) > 1000: del mv_hist[:-500]
            if ro_e:
                roll_hist.append(ro_e)
                if len(roll_hist) > 1000: del roll_hist[:-500]
            if ro_o:
                roll_obj_hist.append(ro_o)
                if len(roll_obj_hist) > 1000: del roll_obj_hist[:-500]
            scaler.scale(loss / a.accum).backward()
        scaler.unscale_(opt)                                                  # (fp16 : gradients remis à l'échelle AVANT l'écrêtage ; sinon sans effet)
        torch.nn.utils.clip_grad_norm_([q for n_, q in m.named_parameters() if not (a.inv_clip and n_.startswith('inv.')) and not n_.startswith(('goal.', 'mv_head.', 'co_', 'fl_', 'oi.'))], 1.0)
        if a.oi_w > 0: torch.nn.utils.clip_grad_norm_(m.oi.parameters(), 1.0)                # l'imagination par objet à part
        if a.move_w > 0: torch.nn.utils.clip_grad_norm_(m.mv_head.parameters(), 1.0)   # la tête du mouvement à part (elle n'apprend que sur les vrais latents)
        if a.goal_w > 0: torch.nn.utils.clip_grad_norm_(m.goal.parameters(), 1.0)
        if a.flow_w > 0: torch.nn.utils.clip_grad_norm_(m.fl_head.parameters(), 1.0)
        if a.comove_w > 0: torch.nn.utils.clip_grad_norm_([m.co_proj.weight, m.co_proj.bias, m.co_s, m.co_b], 1.0)   # la tête GESTES MANQUANTS à part (le JEPA dominerait l'écrêtage)
        scaler.step(opt); scaler.update()
        mom = 1 - (1 - a.ema) * (math.cos(math.pi * it / a.total) + 1) / 2
        if not a.freeze_eye:
            with torch.no_grad():
                for pt, pc in zip(tgt.parameters(), m.enc.parameters()): pt.mul_(mom).add_(pc.detach(), alpha=1 - mom)
        cur = np.array([jl.item(), il.item(), sr.item(), float(z[:, :nv].std(0).mean()), gap.item(), rl.item(), cl.item(), ll.item(), ml_r.item(), ml_i.item(), ml_k.item(), co_l.item(), fl_r.item(), fl_i.item(), fl_k.item()]); ma = cur if ma is None or len(ma) != len(cur) else 0.99 * ma + 0.01 * cur
        if it % 500 == 0:
            state["hist"].append((it, stage, *ma.tolist()))
            print(f"  pas {it:6d} | étape {stage} ({f:.0%})" + (f" | calme {S.wkw.get('calm', 0):.2f}" if a.calm else "") + (f" | hors champ {S.wkw.get('p_out', 0):.2f}" if a.outside else "") + (f" | blocs {S.wkw.get('blocks', 0):.2f}" if a.blocks else "") + f" | vue σ={v['sigma']:.1f} gris {v['gray']:.1f} | JEPA {ma[0]:.4f} | geste deviné {ma[1]:.4f} "
                  f"| SIGReg {ma[2]:.3f} | écart-type cibles {ma[3]:.3f}" + (f" | AUTRES gestes : erreur {ma[4]:+.0%}" if a.act_w > 0 else "") + (f" | état du corps (lecture) {ma[5]:.4f}" if a.split else "") + (f" | CONTEXTE {ma[6]:.4f} (poids {cw:.2f})" if a.ctx_w > 0 else "") + (f" | ÉTAGE BAS {ma[7]:.4f}" if a.levels else "") + f" | {time.time() - t0:.0f}s", flush=True)
        if it % 500 == 0 and fl_hist:
            fh_ = np.nanmean(np.array(fl_hist[-500:]), 0)
            print(f"      OÙ ÇA VA (déplacement par case, erreur en px sur les cases qui bougent ; « ne rien dire » ≈ leur déplacement moyen) | vrai {fh_[0]:.2f} | imaginé {fh_[1]:.2f} | déroulé {fh_[2]:.2f} "
                  f"| pertes {ma[12]:.3f} / {ma[13]:.3f} / {ma[14]:.3f} | cases qui bougent {fh_[3]:.1%}", flush=True)
        if it % 500 == 0 and oi_hist:
            oh_ = np.nanmean(np.array(oi_hist[-500:], dtype=np.float64), 0)
            print(f"      IMAGINATION PAR OBJET (pas à pas, horizon jusqu'à {int(oh_[3] + 0.5)}{', échauffement sans déplacement' if it - a.oi_from <= a.oi_warm else ''}) | erreur latente au dernier pas {oh_[0]:.4f} "
                  f"(recopier {oh_[1]:.4f}) | déplacement moyen {oh_[2]:.2f} px" + (f" | SENS imaginés (ouïe, toucher, bras) {oh_[4]:.4f}" if it > a.oi_sens_from else "") + (f" | décision « bouge » : {oh_[5]:.0%} des grains (valeur moyenne {oh_[6]:.2f})" if a.oi_v2 and oh_[5] == oh_[5] else "") + (f" | surpoids max par image {oh_[7]:.2f}" if a.oi_chg_w > 0 else ""), flush=True)
        if it % 500 == 0 and roll_hist:
            rh_ = np.array(roll_hist[-500:]); print("      DÉROULE (erreur par pas, en repartant de son imagination) : " + " | ".join(f"pas {k + 1} {x:.4f}" for k, x in enumerate(rh_.mean(0))), flush=True)
            if roll_obj_hist:
                ro_ = np.array(roll_obj_hist[-500:]); print("      DÉROULE OBJET (cases qui bougent après un contact senti) : " + " | ".join(f"pas {k + 1} {x:.4f}" for k, x in enumerate(ro_.mean(0))), flush=True)
        if it % 500 == 0 and goal_hist:
            gh_ = np.array(goal_hist[-500:], dtype=np.float64); del goal_hist[:-500]
            print(f"      GESTES MANQUANTS (vers une image-but 1..{a.goal_k} images plus loin ; R² 0 = deviner la moyenne) : tous {gh_[:, 0].mean():+.2f} "
                  f"| 1er geste {gh_[:, 1].mean():+.2f} | quand il POUSSE (contact senti) {np.nanmean(gh_[:, 2]):+.2f} | K≤2 {gh_[gh_[:, 3] <= 2, 0].mean():+.2f} K≥6 {gh_[gh_[:, 3] >= 6, 0].mean():+.2f}", flush=True)
        if it % 500 == 0 and mv_hist:
            mh_ = np.nanmean(np.array(mv_hist[-500:], dtype=np.float64), 0)
            print(f"      MOUVEMENT « ça bouge ici » ({mh_[0]:.1%} des cases) | perte vrais latents {ma[8]:.3f}, imaginé {ma[9]:.3f}, déroulé {ma[10]:.3f} | proba dite sur les cases "
                  f"qui bougent / immobiles : vrai {mh_[1]:.2f} / {mh_[2]:.2f} | imaginé {mh_[3]:.2f} / {mh_[4]:.2f} | déroulé (dernier pas) {mh_[5]:.2f} / {mh_[6]:.2f}", flush=True)
        if it % 500 == 0 and co_hist:
            ch_ = np.array(co_hist[-2000:], dtype=np.float64); del co_hist[:-2000]
            print(f"      MOUVEMENT COMMUN (dernière image vue -> qui bouge ENSEMBLE ensuite) | perte {ma[11]:.3f} | proba « même objet » dite : bougent ensemble {ch_[:, 0].mean():.2f} "
                  f"/ pas ensemble {ch_[:, 1].mean():.2f} | paires par séquence : ensemble {ch_[:, 2].mean():.1f}, pas ensemble {ch_[:, 3].mean():.1f}", flush=True)
        if it % 500 == 0 and cur_stats:
            cs_ = np.array(cur_stats[-500:]); print(f"      CURIOSITÉ : séquences avec contact — essayées {cs_[:, 0].mean():.0%}, ÉTUDIÉES {cs_[:, 1].mean():.0%}", flush=True)
        end_stage = it < a.total and stage_of(it + 1)[0] != stage
        if it % a.exam_every == 0 or end_stage or it == a.total or it == a.womb:
            m.eval(); r = exam(m, tgt, probes, st, v, a, dev, nv, npf, f"pas {it} étape {stage}" + (" (FIN D'ÉTAPE)" if end_stage else " (SORTIE DU VENTRE)" if it == a.womb else ""), state["exams"][0][1] if state["exams"] else None)
            state["exams"].append((f"pas {it} ({stage})", r)); m.train()
            crit_ok = True
            if end_stage and stage in CRIT:                           # CRITÈRE DE PASSAGE de l'étape (bébé v2 : affiché ; avec --gate 1, arrêt s'il n'est pas atteint)
                nm_c, key_c, thr_c = CRIT[stage]; crit_ok = r[key_c] >= thr_c
                print(f">>> CRITÈRE de fin d'étape {stage} — {nm_c} : {r[key_c]:.2f} (seuil {thr_c:.2f}) : {'PASSÉ' if crit_ok else 'NON ATTEINT'}", flush=True)
            if a.oi_w > 0 and it > a.oi_from + a.oi_warm:             # ÉTAPES 5–6 : l'imagination par objet et les sens imaginés, mesurés par les instruments d'av_objimag
                if oi_exam is None:
                    import sys, av_objimag
                    if "av_phase0" in sys.modules: sys.modules["av_phase0"].T = T
                    def oi_lat(b_):
                        tk_, cm_ = to_tok0(b_, st, VIEW["0e"], a.P, dev); B_ = len(tk_); za_ = F.layer_norm(tgt(tk_, torch.arange(tk_.size(1), device=dev).expand(B_, -1)).float(), (a.d,))
                        return za_[:, :nv].view(B_, T, npf, a.d), cm_, tk_[:, nv + 2 * T:, :4], tk_[:, nv + T:nv + 2 * T, :16 if a.bras else 8], za_[:, nv:nv + 3 * T].view(B_, 3, T, a.d)
                    oi_exam = av_objimag.build_exam(m.oi, oi_lat, {k_: x_ for k_, x_ in wkw.items() if k_ not in ("nohand", "same_col", "circ")}, a.obj_scale, T, nP, a.P, npf, a.oi_eval, a.oi_kmax, 1, 0, 1, lambda s_: print(s_, flush=True), t0, bras=int(a.bras))
                ro_ = oi_exam(f"IMAGINATION PAR OBJET au pas {it}"); state.setdefault("oi_exams", []).append((it, ro_)); g_ = lambda k_: ro_.get(k_, float("nan"))
                ok5 = g_("amp_k8") >= 0.5 and g_("cos_k8") >= 0.8 and g_("immobile_k8") <= 0.5
                print(f">>> CRITÈRE étape 5 (imaginer les objets, 8 pas) — objet poussé : {g_('amp_k8'):.0%} de l'amplitude (≥ 50 %), direction {g_('cos_k8'):+.2f} (≥ 0.80), immobile {g_('immobile_k8'):.2f} px (≤ 0.50) : {'PASSÉ' if ok5 else 'NON ATTEINT'}", flush=True)
                if it > a.oi_sens_from:
                    ok6 = g_("sens0_pres_k8") >= 0.9 and g_("sens1_pres_k8") >= 0.9
                    print(f">>> CRITÈRE étape 6 (imaginer avec tous les sens, 8 pas, main près de l'objet) — petit lecteur sur l'imaginé : ouïe {g_('sens0_pres_k8'):.2f}, toucher {g_('sens1_pres_k8'):.2f} (≥ 0.90) : {'PASSÉ' if ok6 else 'NON ATTEINT'} "
                          f"| lecture du vrai appliquée telle quelle à l'imaginé : ouïe {g_('transport0_pres_k8'):.2f}, toucher {g_('transport1_pres_k8'):.2f} (pour mémoire)", flush=True)
            torch.save(dict(m=m.state_dict(), tgt=tgt.state_dict(), state=state, cfg=cfg_s(), norm=st), a.ckpt.replace(".pt", f"_{stage}_{it // 1000}k.pt"))
        stop = (a.stop_at and it >= a.stop_at) or (a.gate and end_stage and not crit_ok)
        if a.gate and end_stage and not crit_ok: print(f"ARRÊT (--gate) : critère de l'étape {stage} non atteint — relancer en allongeant son budget (--budgets) ou avec --gate 0", flush=True)
        if it % a.ckpt_every == 0 or it == a.total or stop:
            torch.save(dict(m=m.state_dict(), tgt=tgt.state_dict(), opt=opt.state_dict(), state=state, cfg=cfg_s(), norm=st), a.ckpt + ".tmp")
            os.replace(a.ckpt + ".tmp", a.ckpt)
        if stop: print(f"ARRÊT demandé au pas {it} (relancer sans --stop_at pour prolonger)", flush=True); break
    print("\n========== EXAMENS AU FIL DU DÉVELOPPEMENT ==========")
    for tag, r in state["exams"]:
        print(f"  {tag:>14s} | gestes (vue main) {r['geste_main']:+.0%} bras {r['geste_bras']:+.0%} | ruban {r['ruban']:.0%} retard {r['retard']:.0%} "
              f"| vu/senti {r['bras']:.0%} | contact {r['toucher']:.0%} | geste deviné R² {r['inverse_r2']:+.2f} | main {r['main_px']:.1f} % objet {r['objet_px']:.1f} %")
    print(f"total {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
