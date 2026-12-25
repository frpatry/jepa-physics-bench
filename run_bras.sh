#!/bin/bash
# BÉBÉ « MON BRAS » — décisions user du 25 déc. 2026 (conception_bras.md) : de ZÉRO, avec un vrai bras (visible, articulé, senti, commandé par les angles),
# jeu LIBRE (gestes sans rapport avec les objets), 4–5 objets à l'étape du jeu.
# Recette = celle de l'œil actuel (bebe5loc = bébé v4 + œil local) avec --bras 1, SANS l'imagination par objet pour l'instant (elle suppose l'ancien toucher).
# Les réglages de l'ancien jeu (visée d'objets, parent, hors champ, jeu de poussée) n'ont plus d'effet : le monde du bras les ignore.
# Étapes : 0a mon bras (6000 pas) | 0b il entre et sort (8000) | 0c mobile (8000) | 0d je touche, 1–2 objets (12000) | 0e je joue, 4–5 objets (jusqu'à TOTAL).
# REPRISE : relancer la même commande.   bash run_bras.sh [ckpt] [total] [options en plus…]   (ex. --stop_at 14000 = étape A de la page : 0a + 0b)
CKPT=${1:-/content/drive/MyDrive/jepa_runs/bras/bras.pt}; TOTAL=${2:-70000}; shift 2 2>/dev/null
cd "$(dirname "$0")"; mkdir -p "$(dirname "$CKPT")"
python -u av_phase0.py --bras 1 --ckpt "$CKPT" --total "$TOTAL" --budgets 6000,8000,8000,12000 --world_end 60000 \
  --touch_masks 1 --contact_w 4 --mob_size 0.16 --calm 2 --inv_clip 1 \
  --ctx_w 0.5 --ctx_on enc --causal 1 --fut_share 0.7 --curious 3 --echo 0.5 --damp 0.5 \
  --eyes_share 0.15 --replay 0.3 --motion_w 0 --roll_w 0 --hand_hidden 0 --solo_share 0 \
  --loc 1 --loc_layers 2 --oi_w 0 "$@"
