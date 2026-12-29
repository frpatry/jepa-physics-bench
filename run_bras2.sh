#!/bin/bash
# BÉBÉ « MON BRAS », NOUVEAUX SENS — décisions user du 29 déc. 2026 (acquis_et_impasses.md, « les sens ne disaient plus OÙ ») : de ZÉRO.
# Même recette que run_bras.sh (œil local, jeu LIBRE, 4–5 objets), avec --bras 2 :
#   TOUCHER 32 zones × (choc, appui) : main en 16 secteurs, avant-bras et bras en 4 tronçons × 2 côtés ;
#   UN SEUL CORPS : mêmes longueurs de bras et même main dans tous les films et à toutes les étapes (plus de bras « grand au début ») ;
#   SENS DU BRAS à 6 valeurs : angles (épaule, coude), leurs vitesses, où est son corps (bas / gauche / droite).
# SANS l'imagination par objet (--oi_w 0 : le transport de cases ne marche pas sur l'œil local, mesuré le 28 déc.).
# Étapes : 0a mon bras (6000 pas) | 0b il entre et sort (8000) | 0c mobile (8000) | 0d je touche, 1–2 objets (12000) | 0e je joue, 4–5 objets (jusqu'à TOTAL).
# REPRISE : relancer la même commande.   bash run_bras2.sh [ckpt] [total] [options en plus…]
CKPT=${1:-/content/drive/MyDrive/jepa_runs/bras2/bras2.pt}; TOTAL=${2:-100000}; shift 2 2>/dev/null
cd "$(dirname "$0")"; mkdir -p "$(dirname "$CKPT")"
python -u av_phase0.py --bras 2 --ckpt "$CKPT" --total "$TOTAL" --budgets 6000,8000,8000,12000 --world_end 60000 \
  --touch_masks 1 --contact_w 4 --mob_size 0.16 --calm 2 --inv_clip 1 \
  --ctx_w 0.5 --ctx_on enc --causal 1 --fut_share 0.7 --curious 3 --echo 0.5 --damp 0.5 \
  --eyes_share 0.15 --replay 0.3 --motion_w 0 --roll_w 0 --hand_hidden 0 --solo_share 0 \
  --loc 1 --loc_layers 2 --oi_w 0 "$@"
