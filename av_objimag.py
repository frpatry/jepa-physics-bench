"""
IMAGINATION PAR OBJET, PUREMENT LATENTE (13 nov. 2026 ; direction choisie par le user) — petit module posé sur l'ŒIL GELÉ d'un bébé (D17s).
Constats : son imagination ne déplace jamais un objet (av_plan0 --obj_diag 2) ; déplacer ses VRAIS latents du vrai déplacement fait mieux que recopier
dans 100 % des cas (av_transport_diag) ; ses latents portent une HORLOGE (même changement d'une scène à l'autre) et un objet au repos tremble de 0.15
alors qu'une poussée d'un geste n'ajoute que +0.03 (av_floor_diag) : le déplacement ne se lit pas dans une différence de latents, il faut le TRANSPORT.
Le module (aucune cible tirée des pixels, aucune étiquette — seule perte : les latents imaginés doivent ressembler aux vrais latents de t+k) :
  1 regroupe : une projection (partie de son sens « bougent ensemble », co_proj) dit quelles cases vont ensemble ; un petit transformeur lit la scène
    (latents de la dernière image vue + ses gestes à venir + sa main sentie + son toucher) et propose un déplacement par case, MOYENNÉ PAR GROUPE ;
  2 dit ce qui est « chose » ou « fond » (une chose qui arrive sur du fond le cache) ;
  3 TRANSPORTE les latents (dé-datés) de chaque case de son déplacement, remplit les cases quittées avec du fond, puis remet la date (horloge apprise).
Sans déplacement il ne peut que recopier + dater : la SEULE façon de faire baisser l'erreur sur un objet poussé est de trouver son déplacement.
INSTRUMENTS (mesure seulement) : positions et masques du monde — déplacement imaginé de l'objet contre le vrai, objet jamais touché (doit valoir 0),
main ; « chose » sur objet / fond / main ; erreur latente : recopier | recopier + horloge | module.
  python av_objimag.py --ckpt /content/drive/MyDrive/jepa_runs/phase0_rD17s_0e_270k.pt --out /content/drive/MyDrive/jepa_runs/objimag_D17s.pt
"""
import argparse, copy, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import av_phase0
from av_phase0 import baby_from_cfg, to_tok0, to_np, to_torch, Stream, H
from av_world0 import gen_world0, VIEW
from av_judge import auc


class ObjImag(nn.Module):
    def __init__(s, d, nP, T, h=192, nl=2, beta=6.0, co=None, gate=0, audio=0, senses=0, v2=0, anchor=0, blur=0, move=0, head=0, self_hand=0, ntch=8, bras=0):
        super().__init__(); s.ntch, s.bras = ntch, bras   # BRAS (27 déc. 2026) : toucher à 16 valeurs, bras senti = 2 angles + 2 vitesses d'angle (au lieu de la position de la main), gestes = vitesses d'angle
        assert not (bras and self_hand), "--self_hand suppose la position de la main sentie : pas avec le bras (angles seulement)"
        s.blur = blur; s.move = move; s.head = head; s.last_move = None; s.self_hand = self_hand; s.hand_r = 0.55; s.last_lw = None
        # self_hand (8 déc. 2026, idée user : « on n'imagine pas sa main, on la sent ») : av_share_diag = 98 % du gradient de la tête de déplacement vient de la main et s'oppose à celui de l'objet qui bouge.
        # Les grains situés là où il SENT sa main (sens du bras ; carré de demi-côté hand_r cases) suivent le GESTE, sans passer par la tête ; ils ne comptent ni dans la moyenne des groupes ni dans le repère du frein
        # « chose » ; et les cases où il sentira sa main pèsent 10× moins dans la perte (last_lw). Il VOIT toujours sa main (rien n'est effacé) : il n'a plus à la dessiner.
        if head:    # TÊTE « BOUGE × DIRECTION » (7 déc. 2026, av_head_diag : la tête linéaire recopie le geste partout — 79 % expliqué par le pas de la main — et seul le frein « chose », fixé au 1er pas, choisit qui bouge ;
            hi_ = h + (3 * d if senses else 0)   # pourtant une sonde « bouge » lue sur le module × sa proposition donne 111 % de l'amplitude, immobile 0.04 px) : à CHAQUE pas, d'après la scène ET les sens qu'il vient d'imaginer,
            s.hd = nn.Sequential(nn.Linear(hi_, h), nn.GELU(), nn.Linear(h, 3)); nn.init.zeros_(s.hd[2].weight); nn.init.zeros_(s.hd[2].bias)   # une correction de direction (2) et un « bouge » (1) ; départ : sans effet
            s.hdl = nn.Linear(hi_, 1); nn.init.zeros_(s.hdl.weight); nn.init.zeros_(s.hdl.bias)   # chemin direct du « bouge » ; head 1 : ajouté (en logit) au frein « chose » ; head 2 : le remplace (contrôle « départ depuis la sonde »)
        if move:    # « ÇA BOUGE MAINTENANT » (6 déc. 2026, av_unbrake_diag : lever le frein de l'objet QUAND il est poussé = erreur latente −13 % au lieu de −8 %, mais le lever toujours = objet immobile qui part de 3.5 px)
            s.mvg = nn.Sequential(nn.Linear(h + (3 * d if senses else 0), h), nn.GELU(), nn.Linear(h, 1))   # un 2e nombre par groupe et par pas, d'après la scène et les sens qu'il vient d'imaginer (toucher, ouïe, bras)
            nn.init.zeros_(s.mvg[2].weight); nn.init.constant_(s.mvg[2].bias, -3.0)                         # départ ≈ 0.05 : presque le module d'avant ; « chose » (anchor 2) garde son métier : main et fond
        if blur:    # FLOU LIBRE (5 déc. 2026) : décaler le fond d'une fraction de case rapportait 12 % de perte (ça floute et gomme le tremblement des cibles) et le champ de déplacement servait
            s.blh = nn.Linear(h, 9); nn.init.zeros_(s.blh.weight); nn.init.zeros_(s.blh.bias); s.blh.bias.data[4] = 4.0   # de bouton de flou -> à chaque pas, chaque case choisit son mélange avec ses 8 voisines, SANS déplacement (départ ≈ rien)
        s.anchor, s.vmax = anchor, 1.5   # anchor (5 déc. 2026, av_dilute_diag : le groupe d'une chose pesait à 50 % sur du fond, et le fond dérivait librement de 2.3 px par pas) : voir _roll
        s.nP, s.npf, s.beta, s.gate, s.audio, s.senses, s.v2 = nP, nP * nP, beta, gate, audio, senses, v2; s.last_gate = None
        if v2:      # 29 nov. 2026 (accord user ; idées : latent / diffusion / modality forcing) — (1) BROUILLON : avant de déplacer, il DÉCIDE par groupe « bouge / ne bouge pas »
            s.mvh = nn.Linear(h, 1); nn.init.zeros_(s.mvh.weight); nn.init.constant_(s.mvh.bias, 3.0)   # (seuil franc : une chose dite immobile est recopiée telle quelle ; départ : tout peut bouger = comme avant)
            s.lvl = nn.Linear(4, h, bias=False); nn.init.zeros_(s.lvl.weight)   # (2–3) il reçoit le NIVEAU DE FIABILITÉ de ce qu'il lit : scène, ouïe, toucher, bras (0 = net ; départ : sans effet)
        if senses:                                                      # TOUS LES SENS (bébé v2, étape 6 ; 14 nov. 2026) : à chaque pas il imagine ce qu'il va ENTENDRE, SENTIR (toucher) et son BRAS,
            s.sens_in = nn.Linear(3 * d, h); nn.init.zeros_(s.sens_in.weight); nn.init.zeros_(s.sens_in.bias)   # à partir de la MÊME scène imaginée (pas d'une imagination à part) ; il reçoit
            s.sens_q = nn.Parameter(torch.randn(3, h) * 0.02)                                                      # ce qu'il vient d'entendre / sentir (vrai au 1er pas, imaginé ensuite) ;
            s.sens_out = nn.ModuleList([nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, d)) for _ in range(3)])   # chaque sens REGARDE où il veut dans la scène (attention apprise)
        if audio:                                                       # OUÏE (14 nov. 2026, demande user) : il ENTEND (latent d'ouïe de son œil) et IMAGINE le son de chaque pas
            s.aud_in = nn.Linear(d, h); nn.init.zeros_(s.aud_in.weight); nn.init.zeros_(s.aud_in.bias)
            s.aud_full = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))      # le son du pas, d'après la SCÈNE et le geste
            s.aud_body = nn.Sequential(nn.Linear(6, h), nn.GELU(), nn.Linear(h, d))      # le son que ferait SON CORPS seul (geste + main sentie) : l'écart = « j'ai fait du bruit avec quelque chose »
        s.inp = nn.Linear(d, h); s.pos = nn.Parameter(torch.randn(1, s.npf, h) * 0.02); s.cond = nn.Sequential(nn.Linear(8 + ntch, h), nn.GELU(), nn.Linear(h, h)); s.kemb = nn.Embedding(16, h)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, batch_first=True, dropout=0.0, activation="gelu"), nl)
        s.flow = nn.Linear(h, 2); nn.init.zeros_(s.flow.weight); nn.init.zeros_(s.flow.bias); s.objh = nn.Linear(h, 1)
        s.proj = nn.Linear(d, 64); s.ps = nn.Parameter(torch.tensor(math.log(5.0)))
        if co is not None: s.proj.load_state_dict(co)                    # part de son sens du groupe (mouvement commun)
        s.clock = nn.Parameter(torch.zeros(T, s.npf, d)); s.fill = nn.Parameter(torch.zeros(s.npf, d))
        k0 = torch.zeros(3, 3); k0[1, 1] = 1.0; s.smooth = nn.Parameter(k0); s.gain = nn.Parameter(torch.ones(d))   # LISSAGE appris SANS déplacement (essai court : sans lui il décalait
        #   toute l'image d'une demi-case pour « flouter » ses latents et gagner en erreur — le flou doit être gratuit, pas acheté par un faux déplacement)
        ys, xs = torch.meshgrid(torch.arange(nP), torch.arange(nP), indexing="ij"); s.register_buffer("xy", torch.stack([xs, ys], -1).reshape(s.npf, 2).float())

    def splat(s, C, f, w):
        """C (B, npf, d) contenu, f (B, npf, 2) déplacement en cases, w (B, npf) priorité -> contenu transporté (B, npf, d), masse reçue (B, npf)."""
        B, n, d = C.shape; p = s.xy[None] + f; p0 = p.floor(); fr = p - p0; num = C.new_zeros(B, n, d); den = C.new_zeros(B, n)
        for dx in (0, 1):
            for dy in (0, 1):
                q = p0 + torch.tensor([dx, dy], device=C.device); k = (fr[..., 0] if dx else 1 - fr[..., 0]) * (fr[..., 1] if dy else 1 - fr[..., 1])
                ok = ((q >= 0) & (q < s.nP)).all(-1); idx = (q[..., 1].clamp(0, s.nP - 1) * s.nP + q[..., 0].clamp(0, s.nP - 1)).long(); kw = k * w * ok
                den = den.scatter_add(1, idx, kw); num = num.scatter_add(1, idx.unsqueeze(-1).expand(-1, -1, d), kw.unsqueeze(-1) * C)
        return num, den

    def forward(s, Zt, cond, t, k, zero_flow=False):
        """Zt (B, npf, d) vrais latents de la dernière image vue ; cond (B, 16) gestes à venir + main sentie + toucher ; -> latents imaginés de t+k, déplacement, « chose »."""
        hf = s.tr(s.inp(Zt) + s.pos + s.cond(cond).unsqueeze(1) + s.kemb(torch.full((len(Zt),), k, device=Zt.device)).unsqueeze(1))
        r = s.flow(hf); o = torch.sigmoid(s.objh(hf)).squeeze(-1)
        u = F.normalize(s.proj(Zt), dim=-1); A = torch.softmax(s.ps.exp() * (u @ u.transpose(1, 2)), -1); f = A @ r   # un déplacement PAR GROUPE (moyenne sur les cases qui vont ensemble)
        if s.gate: f = f * o.unsqueeze(-1)   # --gate 1 (v3, échec) : seules les « choses » bougent — contourné : « chose » ≈ 0 partout et déplacement brut énorme
        if zero_flow: f = torch.zeros_like(f)
        C = Zt - s.clock[t]; B_, n_, d_ = C.shape
        C = F.conv2d(C.transpose(1, 2).reshape(B_ * d_, 1, s.nP, s.nP), s.smooth[None, None], padding=1).reshape(B_, d_, n_).transpose(1, 2) * s.gain
        num, den = s.splat(C, f, torch.exp(s.beta * o))                                              # contenu dé-daté, transporté ; une chose cache le fond
        bgw = (1 - o).unsqueeze(-1); fill = (bgw * C).sum(1, keepdim=True) / bgw.sum(1, keepdim=True).clamp_min(1e-3) + s.fill    # case quittée -> du fond
        return (num + 0.05 * fill) / (den.unsqueeze(-1) + 0.05) + s.clock[t + k], f, o


def _roll(s, Zt, cmd, prop, tch, t, k, zero_flow=False, aud=None, sens=None, noise=None):
    """PAS À PAS (principe du user : un geste, une image) : k pas d'UNE image, chacun avec SON geste. Les cases de la dernière image vue sont des « grains » qui gardent
    leur contenu (dé-daté, lissé une fois) et dont la POSITION avance à chaque pas (pas de flou qui s'accumule) ; à chaque pas le module regarde la scène qu'il vient
    d'imaginer, propose un déplacement (moyenné par groupe), et la main sentie est mise à jour avec le geste. -> [latents imaginés de t+1 .. t+k], déplacement total, « chose »."""
    B, n, d = Zt.shape; dev = Zt.device; C = Zt - s.clock[t]
    C = F.conv2d(C.transpose(1, 2).reshape(B * d, 1, s.nP, s.nP), s.smooth[None, None], padding=1).reshape(B, d, n).transpose(1, 2) * s.gain
    u = F.normalize(s.proj(Zt), dim=-1); A = torch.softmax(s.ps.exp() * (u @ u.transpose(1, 2)), -1); k1 = torch.ones(B, dtype=torch.long, device=dev)
    P = s.xy[None].expand(B, -1, -1).clone(); pr = prop[:, t].clone(); Zc = Zt; preds = []; o = None; AF, AB, SN = [], [], []; MV = []; MVG = []; LW = []; sh = getattr(s, "self_hand", 0)
    box = lambda hp: (torch.minimum(s.xy[None] + 0.5, hp[:, None] + s.hand_r) - torch.maximum(s.xy[None] - 0.5, hp[:, None] - s.hand_r)).clamp(0, 1).prod(-1)   # part de chaque case couverte par la main sentie (hp en cases)
    cas = lambda q: (q / 2 + 0.5) * s.nP - 0.5                           # position sentie (−1..1) -> cases
    if sh: hw = (2 * box(cas(prop[:, t, :2].float()))).clamp(0, 1).unsqueeze(-1)   # grains qui SONT la main au départ (ils le restent)   # noise = (bruit max de la scène lue, bruit max d'un sens, part de sens absents) : ENTRAÎNEMENT seulement, tiré par pas et par sens
    for j in range(1, k + 1):
        g = cmd[:, t + j]
        if j > 1: gp = cmd[:, t + j - 1]; pr = torch.cat([pr[:, :2] + (gp * gp.new_tensor([0.2 / math.pi, 0.1 / math.pi]) if getattr(s, "bras", 0) else 0.1 * gp), gp], -1)   # bras : angles sentis (épaule normée ×2/π, coude ×1/π, cf. to_tok0) + geste (vitesse d'angle / 0.1)
                       # main SENTIE mise à jour par le geste déjà fait (pas de proprioception du futur)
        cd = torch.cat([g, g, pr, tch[:, t] if j == 1 else torch.zeros_like(tch[:, t])], -1)
        if sh: LW.append(1 - 0.9 * box(cas((pr[:, :2] + 0.1 * g).float())))   # là où il sentira sa main à t+j : presque pas de perte
        Zin, sin_ = Zc, sens
        if s.v2 and noise is not None:                                   # FIABILITÉ VARIABLE : ce qu'il LIT est plus ou moins net, niveau tiré à part pour la scène et pour chaque sens ;
            lv = torch.zeros(B, 4, device=dev)                           # (le contenu transporté et les cibles ne sont pas touchés ; un sens absent vaut zéro, niveau 1)
            lv[:, 0] = torch.rand(B, device=dev) * noise[0] * (torch.rand(B, device=dev) < 0.5); Zin = Zc + lv[:, 0, None, None] * torch.randn_like(Zc)
            if s.senses and sens is not None:
                ls_ = torch.rand(B, 3, device=dev) * noise[1] * (torch.rand(B, 3, device=dev) < 0.5); dr_ = torch.rand(B, 3, device=dev) < noise[2]
                sin_ = torch.where(dr_.unsqueeze(-1), torch.zeros_like(sens), sens + ls_.unsqueeze(-1) * torch.randn_like(sens)); lv[:, 1:] = torch.where(dr_, torch.ones_like(ls_), ls_)
        x = s.inp(Zin) + s.pos + s.cond(cd).unsqueeze(1) + s.kemb(k1).unsqueeze(1)
        if s.v2 and noise is not None: x = x + s.lvl(lv).unsqueeze(1)
        if s.audio and aud is not None: x = x + s.aud_in(aud).unsqueeze(1)                              # ce qu'il vient d'ENTENDRE (vrai au 1er pas, imaginé ensuite)
        if s.senses and sin_ is not None: x = x + s.sens_in(sin_.flatten(1)).unsqueeze(1)                 # ce qu'il vient d'entendre, de sentir, son bras (B, 3, d)
        hf = s.tr(x)
        if s.senses:
            aw = torch.softmax(hf @ s.sens_q.t() / math.sqrt(hf.size(-1)), 1); pool = torch.einsum("bns,bnh->bsh", aw, hf); hm = hf.mean(1)
            sens = torch.stack([s.sens_out[i](torch.cat([pool[:, i], hm], -1)) for i in range(3)], 1); SN.append(sens)   # ouïe, toucher, bras imaginés de t+j
        if s.audio: AF.append(s.aud_full(hf.mean(1))); AB.append(s.aud_body(torch.cat([g, pr], -1))); aud = AF[-1]
        if o is None: o = torch.sigmoid(s.objh(hf)).squeeze(-1); w = torch.exp(s.beta * o); w = s.w_hook(w) if getattr(s, "w_hook", None) is not None else w; bgw = (1 - o).unsqueeze(-1); fill = (bgw * C).sum(1, keepdim=True) / bgw.sum(1, keepdim=True).clamp_min(1e-3) + s.fill
        if not zero_flow:
            fl = s.flow(hf)
            if s.head: mi = torch.cat([hf, sens.detach().flatten(1).unsqueeze(1).expand(-1, n, -1)], -1) if s.senses else hf; ho = s.hd(mi); fl = fl + ho[..., :2]; gl = s.hdl(mi) + ho[..., 2:]
            rg = fl.transpose(1, 2).reshape(B, 2, s.nP, s.nP); gq = ((P + 0.5) / s.nP * 2 - 1).unsqueeze(2)       # déplacement proposé, lu LÀ OÙ SONT les grains
            rr = F.grid_sample(rg, gq, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
            if s.anchor:                                                 # FOND ANCRÉ + GROUPES NETS : un grain se déplace à hauteur de sa part de « chose » (le fond reste), d'un pas BORNÉ (≤ vmax cases :
                ow = o.unsqueeze(-1); rb = s.vmax * torch.tanh(rr / s.vmax); og_ = ow * (1 - hw) if sh else ow   # pas de « chose ≈ 0 et déplacement énorme », le contournement de --gate), et la moyenne de son groupe ne compte que les « choses »
                qf = (ow / og_.detach().amax(1, keepdim=True).clamp_min(1e-4)).clamp(max=1.0) if s.anchor >= 2 else ow
                if s.anchor >= 3: qf = qf ** 3 / (qf ** 3 + 1e-3)       # anchor 3 : facteur qui SATURE (0.04 -> 0.06, 0.2 -> 0.89, 0.77 -> 1.0) : avec anchor 2 l'objet, 4× moins « chose » que la main, ne faisait que 23 % d'un pas pourtant bien proposé (av_brake_diag)
                grp = (A @ (og_ * rb)) / (A @ og_).clamp_min(1e-3)
                if s.move:                                               # le frein « chose » est relevé vers 1 quand le groupe dit « ça bouge maintenant » (lu là où sont les grains, moyenne du groupe sur les « choses »)
                    mi = torch.cat([hf, sens.detach().flatten(1).unsqueeze(1).expand(-1, n, -1)], -1) if s.senses else hf
                    ml = F.grid_sample(s.mvg(mi).transpose(1, 2).reshape(B, 1, s.nP, s.nP), gq, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
                    mg = torch.sigmoid((A @ (ow * ml)) / (A @ ow).clamp_min(1e-3)); qf = qf + (1 - qf) * mg; MVG.append(mg.squeeze(-1))
                if s.head:                                               # « bouge » par groupe et par pas (lu là où sont les grains, moyenne du groupe sur les « choses ») : il peut LEVER le frein (objet poussé) comme le SERRER (objet immobile)
                    ml = F.grid_sample(gl.transpose(1, 2).reshape(B, 1, s.nP, s.nP), gq, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2)
                    ml = (A @ (ow * ml)) / (A @ ow).clamp_min(1e-3); qf = torch.sigmoid(ml + torch.logit(qf.clamp(1e-4, 1 - 1e-4))) if s.head == 1 else torch.sigmoid(ml); MVG.append(qf.squeeze(-1))
                dP = qf * grp
                if sh: dP = hw * (0.05 * s.nP * g).unsqueeze(1) + (1 - hw) * dP   # la main suit le geste (0.05 = échelle des commandes)
                if getattr(s, "dp_hook", None) is not None: dP = s.dp_hook(j, dP, qf, grp)   # MESURE seulement (av_unbrake_diag) : jamais posé à l'entraînement
                # anchor 2 : « chose » RELATIVE à la plus nette de l'image (avec anchor 1, « chose » ≈ 0.03 sur l'objet plafonnait le pas à 0.2 px : bonne direction, frein à main)
            else: dP = A @ rr
            if s.v2 and getattr(s, "mv_on", True):                       # BROUILLON : « ce groupe bouge-t-il ? » lu là où sont les grains, moyenné par groupe, tranché à 0.5
                mg = torch.sigmoid(A @ F.grid_sample(s.mvh(hf).transpose(1, 2).reshape(B, 1, s.nP, s.nP), gq, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1).transpose(1, 2))
                dP = dP * ((mg > 0.5).to(mg.dtype) + mg - mg.detach()); MV.append(mg.squeeze(-1))   # (le gradient passe par la valeur douce)
            P = P + dP
        num, den = s.splat(C, P - s.xy[None], w); Zc = (num + 0.05 * fill) / (den.unsqueeze(-1) + 0.05)
        if s.blur:
            pt = F.unfold(F.pad(Zc.transpose(1, 2).reshape(B, d, s.nP, s.nP), (1, 1, 1, 1), mode="replicate"), 3).view(B, d, 9, n)
            Zc = torch.einsum("bdkn,bnk->bnd", pt, torch.softmax(s.blh(hf), -1))
        Zc = Zc + s.clock[t + j]; preds.append(Zc)
    if LW: s.last_lw = torch.stack(LW, 1)                               # (B, k, npf) poids de perte par pas et par case
    if MVG: s.last_move = torch.stack(MVG, 1).detach()                   # (B, k, npf) « ça bouge maintenant » par pas et par grain (mesures)
    s.last_gate = torch.stack(MV, 1) if MV else None                   # (B, k, npf) « bouge » par pas et par grain (pour la perte de sobriété et les mesures)
    return preds, P - s.xy[None], o, (AF, AB, SN)
ObjImag.roll = _roll


def _things(s, Z, prop):
    """OÙ SONT LES CHOSES ? Z (B, npf, d) latents (vus ou imaginés), prop (B, 4) main sentie -> « chose » par case (B, npf), sans geste ni toucher."""
    cd = torch.cat([torch.zeros(len(Z), 4, device=Z.device), prop, torch.zeros(len(Z), getattr(s, "ntch", 8), device=Z.device)], -1)
    return torch.sigmoid(s.objh(s.tr(s.inp(Z) + s.pos + s.cond(cd).unsqueeze(1) + s.kemb(torch.ones(len(Z), dtype=torch.long, device=Z.device)).unsqueeze(1)))).squeeze(-1)
ObjImag.things = _things


def cond_of(cmd, prop, tch, t, k): return torch.cat([cmd[:, t + 1:t + k + 1].sum(1), cmd[:, t + 1], prop[:, t], tch[:, t]], -1)


def build_exam(m, latents, wkw, sc, T, nP, P_, npf, n_eval, kmax, chain, audio, senses, log, t0_, bras=0):
    """EXAMEN du module (instruments : positions et masques du monde ; sondes linéaires) -> exam(tag) qui rend les mesures-clés (critères du bébé v2) :
    amp_k8 (objet poussé de 4–8 px : part de l'amplitude imaginée), cos_k8, immobile_k8 (dérive en px), sens{0,1,2}_pres_k8 (ouïe, toucher, bras imaginés :
    sonde « l'objet va bouger », main près), transport{i}_pres_k8 (lecture apprise sur le vrai, appliquée à l'imaginé)."""
    # ---------- données d'examen (instruments : masques et positions du monde)
    we = {**wkw, "p_out": 0.0, "p_parent": 0.0, "kick": 0.0}; EV = []
    for c0 in range(0, n_eval, 250):
        if bras:                                   # MONDE DU BRAS : pas de masques rendus -> instruments tirés de l'image SANS le bras (XNH) : objet = pixels allumés de XNH, bras = pixels où X ≠ XNH ;
            from av_bras0 import gen_bras_stage  # « main » = les cases du bras à moins d'une case et demie de la main (le reste du bras TOURNE : son déplacement moyen n'est pas celui de la main)
            w0 = gen_bras_stage(min(250, n_eval - c0), "0e", T, H, seed=555_000 + c0 // 250, **{**wkw, "nobj": (1, 1), "nohand": True}); nc = len(w0["X"])
            cas = lambda M_: M_.astype(np.float32).reshape(nc, T, nP, P_, nP, P_).mean((3, 5)).reshape(nc, T, npf)
            fo_, fa_ = cas(w0["XNH"].max(-1) > 0.05), cas(np.abs(w0["X"] - w0["XNH"]).max(-1) > 0.05)
            ctr = np.stack([(np.arange(npf) % nP + 0.5) / nP, (np.arange(npf) // nP + 0.5) / nP], -1); near_h = np.abs(ctr[None, None] - np.nan_to_num(w0["HAND"], nan=-9.0)[:, :, None]).max(-1) < 1.5 / nP
            EV.append((to_torch(to_np([w0])), torch.from_numpy(fo_), torch.from_numpy(np.where(near_h, fa_, np.minimum(fa_, 0.3))), torch.from_numpy(np.nan_to_num(w0["POS"][:, :, 0]) * H).float(), torch.from_numpy(np.nan_to_num(w0["HAND"]) * H).float(),
                       torch.from_numpy(np.abs(w0["TOUCH"]).sum(-1) > 0))); continue
        w0 = gen_world0(min(250, n_eval - c0), "0e", T, H, seed=555_000 + c0 // 250, nobj=(1, 1), masks=True, **{**we, "obj_scale": 1.0 if (c0 // 250) % 2 else sc}); MK = w0["MASK"]; nc = len(MK)
        fc = (MK.reshape(nc, T, MK.shape[2], nP, P_, nP, P_).mean((4, 6)) / 255).reshape(nc, T, MK.shape[2], npf)
        EV.append((to_torch(to_np([w0])), torch.from_numpy(fc[:, :, 0].astype(np.float32)), torch.from_numpy(fc[:, :, -1].astype(np.float32)), torch.from_numpy(w0["POS"][:, :, 0] * H).float(), torch.from_numpy(w0["HAND"] * H).float(),
                   torch.from_numpy(np.abs(w0["TOUCH"]).sum(-1) > 0)))
    log(f"   examen : {n_eval} scènes à un objet (tailles 1 et {sc}) | {time.time() - t0_:.0f}s")

    @torch.no_grad()
    def exam(tag):
        m.eval(); RES = {}; log(f"\n=== EXAMEN {tag} (image t -> t+k ; déplacements en px ; instruments = positions du monde) | {time.time() - t0_:.0f}s")
        for t, k in [(7, k_) for k_ in (1, 2, 4, 8) if k_ <= kmax] + ([(3, 12)] if kmax >= 12 else []):
            R = {x: [] for x in ("dt", "di", "ht", "hi", "ec", "es", "em", "oo", "ob", "oh", "tc")}
            for b, FO, FH, POS, HND, TCH in EV:
                for i in range(0, len(FO), 125):
                    sl = slice(i, i + 125); Z, cmd, prop, tch, Zs = latents({k_: x[sl] for k_, x in b.items()}); Za = Zs[:, 0]; cd = cond_of(cmd, prop, tch, t, k); au = Za[:, t] if audio else None; sn = Zs[:, :, t] if senses else None
                    if chain:
                        (pl, f, o, (AF, AB, SN)), (psl, _, _, _) = m.roll(Z[:, t], cmd, prop, tch, t, k, aud=au, sens=sn), m.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=True, aud=au, sens=sn); pr, ps_ = pl[-1], psl[-1]
                        if senses:                 # sens imaginés (k pas) et vrais, par sens ; « près » = main à moins de 10 px du centre de l'objet à t
                            SI = torch.stack(SN, 2); R.setdefault("near", []).append((HND[sl, t] - POS[sl, t]).norm(dim=-1) < 10)
                            for i_ in range(3):
                                R.setdefault(f"si{i_}", []).append(SI[:, i_].flatten(1).cpu()); R.setdefault(f"sr{i_}", []).append(Zs[:, i_, t + 1:t + k + 1].flatten(1).cpu())
                                R.setdefault(f"se{i_}", []).append((SI[:, i_] - Zs[:, i_, t + 1:t + k + 1]).abs().mean((1, 2)).cpu()); R.setdefault(f"sc{i_}", []).append((Zs[:, i_, t:t + 1] - Zs[:, i_, t + 1:t + k + 1]).abs().mean((1, 2)).cpu())
                        if audio:
                            R.setdefault("se", []).append(torch.stack([(x - y).abs().mean(-1) for x, y in zip(AF, AB)]).amax(0).cpu()); R.setdefault("sc", []).append(TCH[sl, t + 1:t + k + 1].any(1))
                            for nm_, q_ in (("af", AF[-1]), ("ab", AB[-1]), ("ac", Za[:, t])): R.setdefault(nm_, []).append((q_ - Za[:, t + k]).abs().mean(-1).cpu())
                    else: pr, f, o = m(Z[:, t], cd, t, k); ps_, _, _ = m(Z[:, t], cd, t, k, zero_flow=True)
                    f = f.cpu() * P_; o = o.cpu()
                    mv_ = m.last_move.amax(1).cpu() if chain and (getattr(m, "move", 0) or getattr(m, "head", 0)) else None   # « ça bouge maintenant » : le plus fort des k pas, par grain
                    fo, fh = FO[sl, t], FH[sl, t]; core = ((fo >= 0.5) & (fh < 0.1)).float(); hc = (fh >= 0.5).float(); bg = ((fo < 0.02) & (fh < 0.02)).float()
                    avg = lambda x, M: (x * M.unsqueeze(-1)).sum(1) / M.sum(1, keepdim=True).clamp_min(1) if x.dim() == 3 else (x * M).sum(1) / M.sum(1).clamp_min(1)
                    R["dt"].append(POS[sl, t + k] - POS[sl, t]); R["di"].append(avg(f, core)); R["ht"].append(HND[sl, t + k] - HND[sl, t]); R["hi"].append(avg(f, hc))
                    ev = (((fo >= 0.1) | (FO[sl, t + k] >= 0.1)) & (fh < 0.02) & (FH[sl, t + k] < 0.02)).float()
                    for nm, q in (("ec", Z[:, t]), ("es", ps_), ("em", pr)): R[nm].append(avg((q - Z[:, t + k]).abs().mean(-1).cpu(), ev))
                    if mv_ is not None: R.setdefault("mg", []).append(avg(mv_, core)); R.setdefault("mh", []).append(avg(mv_, hc)); R.setdefault("mb", []).append(avg(mv_, bg))
                    R["oo"].append(avg(o, core)); R["ob"].append(avg(o, bg)); R["oh"].append(avg(o, hc)); R["tc"].append(TCH[sl, t + 1:t + k + 1].any(1) & (core.sum(1) > 0) & (ev.sum(1) > 0))
            R = {x: torch.cat(y) for x, y in R.items()}; dn = R["dt"].norm(dim=-1); okc = R["oo"] > -1
            if "se" in R: log(f"   t={t} k={k} | OUÏE imaginée : erreur avec la scène {float(R['af'].mean()):.3f} | corps seul {float(R['ab'].mean()):.3f} | recopier {float(R['ac'].mean()):.3f} || "
                              f"« bruit fait avec quelque chose » (scène − corps seul) : dit-il qu'un CONTACT a lieu ? AUC {auc(R['se'].numpy(), R['sc'].numpy()):.2f} (contact dans {float(R['sc'].float().mean()):.0%} des cas)")
            if "si0" in R and k >= 4:              # ÉTAPE 6 : ses sens IMAGINÉS disent-ils que l'objet va bouger ? (instrument : sonde linéaire, moitié des scènes pour l'apprendre, l'autre pour lire)
                from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
                y = (dn > 0.5).numpy(); n_ = len(y); tr_ = np.arange(n_) % 2 == 0; te_ = ~tr_; nr = R["near"].numpy()
                def pa(X, X2=None, key=None):      # sonde apprise sur X (moitié des scènes), lue sur X2 (l'autre moitié ; par défaut X)
                    X = X.float().numpy(); X2 = X if X2 is None else X2.float().numpy(); sc_ = StandardScaler().fit(X[tr_]); pr_ = LogisticRegression(C=0.05, max_iter=300).fit(sc_.transform(X[tr_]), y[tr_]).predict_proba(sc_.transform(X2[te_]))[:, 1]
                    a2 = lambda m_: roc_auc_score(y[te_][m_], pr_[m_]) if 0 < y[te_][m_].sum() < m_.sum() else float("nan")
                    if key: RES[key] = a2(nr[te_])
                    return f"{a2(np.ones(te_.sum(), bool)):.2f} (main près de l'objet {a2(nr[te_]):.2f}, loin {a2(~nr[te_]):.2f})"
                for i_, nm_ in enumerate(("OUÏE", "TOUCHER", "BRAS")):
                    log(f"   t={t} k={k} | {nm_:>7s} imaginé(e) : erreur {float(R[f'se{i_}'].mean()):.3f} (recopier {float(R[f'sc{i_}'].mean()):.3f}) || sonde « l'objet va bouger » ({y.mean():.0%} des scènes, {nr.mean():.0%} près) : "
                        f"sens VRAI {pa(R[f'sr{i_}'])} | sens IMAGINÉ {pa(R[f'si{i_}'], key=f'sens{i_}_pres_k{k}')} | lecture apprise sur le VRAI, appliquée à l'IMAGINÉ {pa(R[f'sr{i_}'], R[f'si{i_}'], key=f'transport{i_}_pres_k{k}')}")
            log(f"   t={t} k={k} | « chose » dite sur : objet {float(R['oo'].mean()):.2f}, main {float(R['oh'][R['ht'].abs().sum(-1) >= 0].mean()):.2f}, fond {float(R['ob'].mean()):.2f} | "
                f"main : vrai {float(R['ht'].norm(dim=-1).mean()):.2f} px, imaginé {float(R['hi'].norm(dim=-1).mean()):.2f}, cos {float(F.cosine_similarity(R['hi'], R['ht'], dim=-1)[R['ht'].norm(dim=-1) > 0.5].mean()):+.2f}")
            if "mg" in R: log(f"   t={t} k={k} | « ça bouge maintenant » (le plus fort des {k} pas) dit sur : main {float(R['mh'].mean()):.2f}, fond {float(R['mb'].mean()):.2f}")
            for nm, s_ in (("objet jamais touché (immobile)", (dn < 0.3)), ("déplacé de 0.5–2 px", (dn >= 0.5) & (dn < 2)), ("déplacé de 2–4 px", (dn >= 2) & (dn < 4)), ("déplacé de 4–8 px", (dn >= 4) & (dn < 8)), ("déplacé de > 8 px", dn >= 8)):
                if int(s_.sum()) < 10: log(f"      {nm:>32s} | n={int(s_.sum()):4d} | trop peu"); continue
                cs = float(F.cosine_similarity(R["di"][s_], R["dt"][s_], dim=-1).mean()) if float(dn[s_].mean()) > 0.4 else float("nan")
                if nm.startswith("objet jamais"): RES[f"immobile_k{k}"] = float(R["di"][s_].norm(dim=-1).mean())
                if nm.startswith("déplacé de 4"): RES[f"amp_k{k}"] = float(R["di"][s_].norm(dim=-1).mean()) / float(dn[s_].mean()); RES[f"cos_k{k}"] = cs
                log(f"      {nm:>32s} | n={int(s_.sum()):4d} | vrai {float(dn[s_].mean()):5.2f} px | imaginé {float(R['di'][s_].norm(dim=-1).mean()):5.2f} | cos {cs:+.2f} | erreur de déplacement {float((R['di'][s_] - R['dt'][s_]).norm(dim=-1).mean()):5.2f} "
                    f"| erreur latente sur l'objet : recopier {float(R['ec'][s_].mean()):.3f} | recopier + horloge {float(R['es'][s_].mean()):.3f} | MODULE {float(R['em'][s_].mean()):.3f}"
                    + (f" | « ça bouge maintenant » {float(R['mg'][s_].mean()):.2f}" if "mg" in R else ""))
        m.train(); return RES

    return exam


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--out", type=str, default="/content/objimag.pt"); p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--kmax", type=int, default=4); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--contact", type=float, default=0.75, help="part du lot prise parmi les séquences où il a senti un contact"); p.add_argument("--n_eval", type=int, default=2000)
    p.add_argument("--warm", type=int, default=6000, help="pas SANS déplacement au début : l'horloge, le lissage et le gain s'apprennent d'abord (sinon un faux décalage global sert de flou)")
    p.add_argument("--audio", type=int, default=0, help="1 = OUÏE : le module entend (latent d'ouïe de son œil) et imagine le son de chaque pas (cible = latent d'ouïe, aucune étiquette) ; --chain 1")
    p.add_argument("--aud_w", type=float, default=1.0)
    p.add_argument("--senses", type=int, default=0, help="1 = TOUS LES SENS (bébé v2, étape 6) : à chaque pas le module imagine aussi l'ouïe, le toucher et le bras (cibles = latents de son œil-cible), "
                   "à partir de la même scène imaginée ; --chain 1"); p.add_argument("--sens_w", type=float, default=1.0)
    p.add_argument("--sens_nce", type=float, default=0.0, help="poids d'une perte de CONTRASTE sur les sens imaginés (pilote 2, 14 nov. 2026) : le sens imaginé d'une scène doit ressembler au vrai sens de CETTE scène "
                   "plus qu'à celui des autres scènes du lot (écarts à la moyenne du lot des VRAIS sens) — sans elle il imite le sens « en moyenne » et une lecture trouvée sur le vrai ne marche pas sur l'imaginé")
    p.add_argument("--scn_nce", type=float, default=0.0, help="poids d'une perte de CONTRASTE sur la SCÈNE imaginée (pilote du 11 déc. 2026, conception_reentrainement.md) : à chaque pas, la scène imaginée doit classer "
                   "les vraies images de SA séquence (toutes remises à la même date : « rien n'a bougé », le T à d'autres endroits de son vrai trajet…) comme le fait la vraie scène de ce pas — même distance que le coût du planificateur, "
                   "tout dans les latents ; une scène floue entre « pas bougé » et « poussé » ne suffit plus")
    p.add_argument("--scn_tau", type=float, default=0.5, help="température du contraste de scène, en part de l'écart moyen entre deux vraies images d'une séquence du lot")
    p.add_argument("--chain", type=int, default=0, help="1 = PAS À PAS : le module d'un pas enchaîné k fois avec le geste de chaque pas (perte latente à chaque pas)")
    p.add_argument("--init", type=str, default="", help="module de départ (ex. objimag_D17s_v5.pt : horloge, lissage, groupes déjà appris)")
    p.add_argument("--long_pow", type=float, default=0.0, help="tirage des horizons ∝ k^long_pow (0 = uniforme ; 1 = les longs plus souvent)")
    p.add_argument("--blur", type=int, default=0, help="1 = flou libre par case et par pas, sans déplacement (5 déc. 2026) ; --chain 1")
    p.add_argument("--anchor", type=int, default=0, help="1 = fond ancré + groupes nets (5 déc. 2026) ; 2 = pareil avec la part de « chose » relative à la plus nette de l'image ; 3 = pareil avec un facteur qui sature (tout ce qui est nettement plus « chose » que le fond fait son pas entier) : déplacement × « chose », borné par pas, moyenne de groupe sur les « choses » seulement ; --chain 1")
    p.add_argument("--move", type=int, default=0, help="1 = un 2e nombre par groupe et par pas, « ça bouge maintenant » (scène + sens imaginés), qui relève le frein « chose » vers 1 (6 déc. 2026) ; avec --anchor 2")
    p.add_argument("--chg_w", type=float, default=0.0, help="p > 0 = les cases qui ont VRAIMENT changé comptent plus (9 déc. 2026 ; av_alpha_diag : la perte récompense le vrai déplacement mais faiblement, sur ~1 % des cases) : chaque case cible pèse (son vrai changement latent, horloge retirée, moyenné comme --tavg, rapporté à la moyenne de l'image) ** p, borné à 20")
    p.add_argument("--mag_w", type=float, default=0.0, help="> 0 = AUTANT DE CHANGEMENT IMAGINÉ QUE RÉEL (idée user : rester en place doit coûter plus cher que s'éloigner) : coût quand une case a vraiment changé (au-delà du changement médian de l'image = tremblement) et que l'imaginée a moins changé ; à sens unique, sans regarder la direction")
    p.add_argument("--tavg", type=int, default=0, help="n > 1 = CIBLES MOYENNÉES (9 déc. 2026, idée user ; av_avg_diag : le tremblement d'un objet au repos est du hasard d'une image à l'autre, la moyenne de n images le divise par √n sans toucher au signal) : chaque pas vise la moyenne des n vrais latents suivants (moins en fin de film)")
    p.add_argument("--grp_w", type=int, default=0, help="1 = perte comptée PAR CHOSE : chaque case cible pèse l'inverse de la taille de son groupe (ses groupes, lus sur le vrai latent cible), normalisé par image")
    p.add_argument("--exam0", type=int, default=0, help="1 = examen au pas 0, avant tout entraînement ; 2 = cet examen seulement, puis fin")
    p.add_argument("--chg_floor", type=int, default=0, help="1 = le poids --chg_w ne descend pas sous 1 (9 déc. 2026 : sans plancher, les cases qui n'ont pas changé pèsent presque zéro et l'objet immobile dérive gratuitement)")
    p.add_argument("--chg_nohand", type=int, default=0, help="1 = le surpoids --chg_w ne s'applique pas aux cases où il sent sa main (9 déc. 2026 : ces cases changent le plus, le surpoids leur rendait le poids que --self_hand leur retire)")
    p.add_argument("--self_hand", type=int, default=0, help="1 = il n'imagine plus sa main avec ses yeux : les grains là où il la SENT suivent le geste, hors tête de déplacement, et ces cases pèsent 10× moins dans la perte")
    p.add_argument("--head", type=int, default=0, help="1 = tête « bouge × direction » : à chaque pas, correction de direction + « bouge » par groupe (scène + sens imaginés), ajouté en logit au frein « chose » (7 déc. 2026) ; 2 = « bouge » remplace le frein (contrôle : départ depuis la sonde, av_head_init.py) ; avec --anchor 2")
    p.add_argument("--init_baby", type=int, default=0, help="1 = part du module d'imagination déjà appris DANS le bébé (--ckpt)")
    p.add_argument("--gate", type=int, default=0, help="1 = v3 : déplacement × « chose » (échec, gardé pour mémoire)")
    p.add_argument("--thing_w", type=float, default=0.0, help="a priori « peu de choses, beaucoup de fond » : petit coût sur la part de cases dites « chose »")
    p.add_argument("--still_w", type=float, default=0.005, help="a priori « les choses restent en place » : petit coût sur le déplacement moyen (en cases)")
    p.add_argument("--obj_scale", type=float, default=0.0, help="taille des gros objets du monde d'entraînement / d'examen du module (0 = celle du monde vécu par le bébé)")
    p.add_argument("--eval_every", type=int, default=2000); p.add_argument("--seed", type=int, default=0); p.add_argument("--dev", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(); dev = a.dev; t_ = time.time(); log = lambda s_: print(s_, flush=True); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg, st = ck["cfg"], ck["norm"]; T = int(cfg.get("T", 16)); d = cfg["d"]
    baby = baby_from_cfg(cfg, dev); baby.load_state_dict(ck["m"]); tgt = copy.deepcopy(baby.enc); tgt.load_state_dict(ck["tgt"]); tgt.eval(); av_phase0.T = T
    br = int(cfg.get("bras", 0)); av_phase0.BRAS = bool(br)      # MONDE DU BRAS (28 déc. 2026) : le module seul sur l'œil gelé du bébé au bras (films, toucher à 16 valeurs, angles sentis) ; fixé AVANT les ouvriers
    for q in tgt.parameters(): q.requires_grad_(False)
    P_ = cfg["P"]; nP = H // P_; npf = nP * nP; nv = T * npf; v = VIEW["0e"]; ix = torch.arange(nv, device=dev)
    co = {"weight": ck["m"]["co_proj.weight"], "bias": ck["m"]["co_proj.bias"]} if "co_proj.weight" in ck["m"] else None
    assert a.chain or not (a.audio or a.senses), "--audio / --senses : avec --chain 1"
    m = ObjImag(d, nP, T, co=co, gate=a.gate, audio=a.audio, senses=a.senses, anchor=a.anchor, blur=a.blur, move=a.move, head=a.head, self_hand=a.self_hand, ntch=16 if br else 8, bras=br).to(dev)
    if a.init_baby: r_ = m.load_state_dict({k_[3:]: x_ for k_, x_ in ck["m"].items() if k_.startswith("oi.")}, strict=False); print(f"module de départ : celui du bébé (manquant : {r_.missing_keys}, en trop : {r_.unexpected_keys})", flush=True)
    if a.init: r_ = m.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["m"], strict=False); print(f"module de départ : {a.init} (neuf : {sorted({k.split('.')[0] for k in r_.missing_keys})})", flush=True)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=0.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    wkw = {k: x for k, x in cfg.get("wkw", {}).items() if k not in ("nohand", "same_col", "circ")}
    if a.obj_scale > 0: wkw["obj_scale"] = a.obj_scale                                                # (comparer des yeux de lignées différentes dans le MÊME monde)
    sc = float(wkw.get("obj_scale", 1.0))
    log(f"IMAGINATION PAR OBJET, purement latente (œil GELÉ, pas {ck['state']['it']}{', MONDE DU BRAS' if br else ''}) : paramètres qui APPRENNENT {sum(q.numel() for q in m.parameters() if q.requires_grad) / 1e6:.2f} M (le module seul ; œil {sum(q.numel() for q in tgt.parameters() if q.requires_grad)}), {a.steps} pas, lots de {a.bs}, horizons 1..{a.kmax}")

    @torch.no_grad()
    def latents(b):                              # lot -> vrais latents (B, T, npf, d), condition par instant
        tok, cmd = to_tok0(b, st, v, P_, dev); B = len(tok); za = F.layer_norm(tgt(tok, torch.arange(tok.size(1), device=dev).expand(B, -1)).float(), (d,))   # tous ses sens (la vue en sort identique)
        return za[:, :nv].view(B, T, npf, d), cmd, tok[:, nv + 2 * T:, :4], tok[:, nv + T:nv + 2 * T, :16 if br else 8], za[:, nv:nv + 3 * T].view(B, 3, T, d)   # + ouïe, toucher, bras (B, 3, T, d)

    exam = build_exam(m, latents, wkw, sc, T, nP, P_, npf, a.n_eval, a.kmax, a.chain, a.audio, a.senses, log, t_, bras=br)

    if a.exam0: exam("au pas 0 (avant tout entraînement)")
    if a.exam0 == 2: return
    S = Stream(0, a.bs, a.workers, 0.0, wkw=dict(wkw)); S.stage = "0e"; ma = None; msc = None
    kp_ = np.arange(1, a.kmax + 1, dtype=float) ** a.long_pow; kp_ /= kp_.sum()                       # horizons LONGS tirés plus souvent (plus gros déplacements = signal plus fort)
    for it in range(1, a.steps + 1):
        S.wkw["obj_scale"] = 1.0 if rng.random() < 0.5 else sc
        b1, b2 = S.next(), S.next(); b = {k_: torch.cat([b1[k_], b2[k_]]) for k_ in b1}; hc = b["TOUCH"].abs().sum((1, 2)) > 0
        ic, in_ = torch.where(hc)[0], torch.where(~hc)[0]; nc = min(len(ic), int(round(a.contact * a.bs))); pick = torch.cat([ic[torch.randperm(len(ic))[:nc]], in_[torch.randperm(len(in_))[:a.bs - nc]]])
        Z, cmd, prop, tch, Zs = latents({k_: x[pick] for k_, x in b.items()}); Za = Zs[:, 0]; au = Za[:, :] if a.audio else None; k = int(rng.choice(a.kmax, p=kp_)) + 1; t = int(rng.integers(3, T - k))
        cd = cond_of(cmd, prop, tch, t, k); ZT = torch.stack([Z[:, i:i + a.tavg].mean(1) for i in range(T)], 1) if a.tavg > 1 else Z
        if a.chain:
            pl, f, o, (AF, AB, SN) = m.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=it <= a.warm, aud=au[:, t] if a.audio else None, sens=Zs[:, :, t] if a.senses else None); pr = pl[-1]
            lw = m.last_lw if a.self_hand else None
            if a.grp_w:                                   # PAR CHOSE, pas par case (8 déc. 2026 ; av_share_diag : l'objet qui bouge = 0.7 % des cases, 1.2 % de la perte) : chaque case de la CIBLE pèse l'inverse de la taille
                with torch.no_grad():                     # de son groupe (ses propres groupes, lus sur le vrai latent cible ; Σ A² ≈ 1 / taille) -> un objet de 3 cases pèse autant que le fond ; normalisé par image
                    ut = F.normalize(m.proj(torch.stack([Z[:, t + j + 1] for j in range(k)], 1)), dim=-1); gw_ = (torch.softmax(m.ps.exp() * (ut @ ut.transpose(2, 3)), -1) ** 2).sum(-1)   # (B, k, npf)
                lw = gw_ * lw if lw is not None else gw_
            if a.chg_w > 0 or a.mag_w > 0:                # vrai changement de chaque case cible, dans les latents seulement : cible dé-datée (moyennée) contre le départ dé-daté (moyenne des images déjà vues)
                with torch.no_grad():
                    n_ = max(a.tavg, 1); ckd = m.clock.detach(); Dz = Z - ckd[None]; ckT = torch.stack([ckd[i:i + n_].mean(0) for i in range(T)]); ref = Dz[:, max(0, t - n_ + 1):t + 1].mean(1)
                    chg = torch.stack([(Dz[:, t + j + 1:t + j + 1 + n_].mean(1) - ref).abs().mean(-1) for j in range(k)], 1)                       # (B, k, npf)
                if a.chg_w > 0:
                    cw_ = (chg / chg.mean(-1, keepdim=True).clamp_min(1e-6)).clamp(max=20.0) ** a.chg_w
                    if a.chg_floor: cw_ = cw_.clamp_min(1.0)                                                       # plancher : une case qui n'a pas changé garde son poids normal (sinon y dériver ne coûte rien)
                    if a.chg_nohand and lw is not None: cw_ = torch.where(lw < 0.999, torch.ones_like(cw_), cw_)   # pas de surpoids là où il sent sa main (sinon il annule le ×0.1 de --self_hand)
                    lw = cw_ * lw if lw is not None else cw_
            loss = (sum(((F.smooth_l1_loss(q, ZT[:, t + j + 1], beta=0.1, reduction="none").mean(-1) * lw[:, j]).sum(1) / lw[:, j].sum(1)).mean() for j, q in enumerate(pl)) if lw is not None else sum(F.smooth_l1_loss(q, ZT[:, t + j + 1], beta=0.1) for j, q in enumerate(pl))) / k + a.still_w * f.abs().mean() / k + a.thing_w * o.mean()
            if a.mag_w > 0:
                need = (chg - chg.median(-1, keepdim=True).values).clamp_min(0); hw_ = m.last_lw if a.self_hand else torch.ones_like(chg)
                loss = loss + a.mag_w * sum(((need[:, j] - ((q - ckT[t + j + 1]) - ref).abs().mean(-1)).clamp_min(0) * hw_[:, j]).mean() for j, q in enumerate(pl)) / k
            if a.senses: loss = loss + a.sens_w * sum(F.smooth_l1_loss(x, Zs[:, :, t + j + 1], beta=0.1) for j, x in enumerate(SN)) / k
            if a.senses and a.sens_nce > 0:
                for j, x in enumerate(SN):
                    y_ = Zs[:, :, t + j + 1]; mu_ = y_.mean(0, keepdim=True); lg = torch.einsum("bsd,csd->sbc", F.normalize(x - mu_, dim=-1), F.normalize(y_ - mu_, dim=-1)) / 0.1
                    loss = loss + a.sens_nce * F.cross_entropy(lg.reshape(-1, lg.size(-1)), torch.arange(lg.size(-1), device=dev).repeat(3)) / k
            if a.audio: loss = loss + a.aud_w * sum(F.smooth_l1_loss(x, Za[:, t + j + 1], beta=0.1) + F.smooth_l1_loss(y, Za[:, t + j + 1], beta=0.1) for j, (x, y) in enumerate(zip(AF, AB))) / k
            if a.scn_nce > 0:                             # CONTRASTE DE SCÈNE : candidats = les T vraies images de sa séquence, dé-datées puis remises à la date du pas imaginé
                ckd = m.clock.detach(); Dz = (Z - ckd[None]).float(); B_ = len(Z); sc_ = []
                for j, q in enumerate(pl):
                    tj = t + j + 1; cand = Dz + ckd[tj].float(); wn = (m.last_lw[:, j] if a.self_hand else torch.ones(B_, npf, device=dev)).float(); wn = wn / wn.sum(1, keepdim=True)
                    di = (((q.float()[:, None] - cand) ** 2).sum(-1) * wn[:, None]).sum(-1)                              # (B, T) écart de la scène imaginée à chaque candidat (le coût du planificateur)
                    with torch.no_grad(): dr = (((Z[:, tj].float()[:, None] - cand) ** 2).sum(-1) * wn[:, None]).sum(-1); tau = a.scn_tau * dr.sum() / (B_ * (T - 1)) + 1e-6
                    loss = loss + a.scn_nce * F.kl_div(F.log_softmax(-di / tau, -1), F.softmax(-dr / tau, -1), reduction="batchmean") / k
                    with torch.no_grad(): mvd = dr[:, t] > 2 * tau; sc_.append((float((di.argmin(1) == tj).float().mean()), float((di[:, tj] < di[:, t])[mvd].float().mean()) if mvd.any() else np.nan, float(tau)))
                sc_ = np.nanmean(np.array(sc_), 0); msc = sc_ if msc is None else np.where(np.isnan(sc_), msc, 0.98 * msc + 0.02 * sc_)
        else:
            pr, f, o = m(Z[:, t], cd, t, k, zero_flow=it <= a.warm); loss = F.smooth_l1_loss(pr, Z[:, t + k], beta=0.1) + a.still_w * f.abs().mean() + a.thing_w * o.mean()   # + légers a priori
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        with torch.no_grad():
            ls = F.smooth_l1_loss(m.roll(Z[:, t], cmd, prop, tch, t, k, zero_flow=True)[0][-1] if a.chain else m(Z[:, t], cd, t, k, zero_flow=True)[0], Z[:, t + k], beta=0.1); lc = F.smooth_l1_loss(Z[:, t], Z[:, t + k], beta=0.1)
            cur = np.array([F.smooth_l1_loss(pr, Z[:, t + k], beta=0.1).item(), ls.item(), lc.item(), float(f.norm(dim=-1).mean()) * P_, float(f.norm(dim=-1).amax(1).mean()) * P_, float(o.mean())])
        ma = cur if ma is None else 0.98 * ma + 0.02 * cur
        if it % 250 == 0:
            log(f"  pas {it:5d} | perte {ma[0]:.4f} | sans déplacement (recopier + horloge) {ma[1]:.4f} | recopier {ma[2]:.4f} | déplacement moyen {ma[3]:.2f} px, plus grand de l'image {ma[4]:.2f} px | « chose » moyenne {ma[5]:.2f} | {time.time() - t_:.0f}s"
                + (f" || CONTRASTE de scène : la vraie image du pas est la plus proche de l'imaginé {msc[0]:.0%} (hasard {1 / T:.0%}) | quand la scène a vraiment changé, imaginé plus près du vrai que de « rien n'a bougé » {msc[1]:.0%} | température {msc[2]:.3f}" if msc is not None else ""))
        if it % a.eval_every == 0 or it == a.steps:
            exam(f"au pas {it}"); torch.save(dict(m=m.state_dict(), cfg=dict(d=d, nP=nP, T=T, gate=a.gate, audio=a.audio, senses=a.senses, anchor=a.anchor, blur=a.blur, move=a.move, head=a.head, self_hand=a.self_hand, ntch=16 if br else 8, bras=br), it=it, base=a.ckpt), a.out)
    log(f"total {time.time() - t_:.0f}s")


if __name__ == "__main__":
    main()
