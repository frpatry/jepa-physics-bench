#!/bin/bash
# FILM À TROU sur COLAB (24 déc. 2026) : entraînement long, reprise sans sursaut, un petit jeu « départ derrière » à chaque copie.
#   NOM=trou_ferme_c STEPS=300000 EYE=/chemin/bebe5loc_0e_70k.pt nohup bash colab_trou.sh "<réglages av_trou_sens.py>" > /content/colab_trou.out 2>&1 &
# L'entraînement écrit en local (/content/runs/NOM) ; une boucle recopie tout sur Drive toutes les 2 minutes (un disque Drive qui hoquette ne tue pas le run).
# Relancer la même commande après une coupure : l'état complet est repris de Drive (--resume 1).
set -u
NOM=${NOM:?}; STEPS=${STEPS:-300000}; EYE=${EYE:?}; ARGS="$1"; EVERY=${EVERY:-5000}; BUL=${BUL:-25000}   # BUL : bulletin des gestes (av_bulletin.py) sur une copie tous les BUL pas ; 0 = jamais
REPO=$(cd "$(dirname "$0")" && pwd); L=/content/runs/$NOM; D=/content/drive/MyDrive/jepa_runs/$NOM; mkdir -p "$L" "$D"
[ -f "$L/${NOM}_etat.pt" ] || cp -n "$D"/* "$L"/ 2>/dev/null          # VM neuve : on reprend ce que Drive a gardé
cd "$REPO"
sync_drive() { cp -u "$L"/* "$D"/ 2>/dev/null; }
( while true; do sleep 120; sync_drive; done ) & SYNC=$!
(                                                                    # petit jeu « départ derrière » sur chaque nouvelle copie (regard tous les 4 gestes), dans l'ordre
  while true; do
    for f in $(ls "$L"/${NOM}_[0-9]*.pt 2>/dev/null | sort -t_ -k3 -V); do
      n=$(basename "$f" .pt); n=${n##*_}; j="$L/jeu_derriere_$n.log"
      [ -f "$j" ] && continue
      python -u av_trou_play.py --ckpt "$EYE" --pred "$f" --var B --easy derriere --n_ep 40 --steps 120 --mur 0.3 --n_exec 4 --meme 1 --viz_ep 6 --viz "$L/jeu_derriere_$n.png" 2>&1 | grep --line-buffered -v Warn > "$j.tmp"; mv "$j.tmp" "$j"
      if [ "$BUL" -gt 0 ] && [ $((10#$n % BUL)) -eq 0 ]; then k="$L/bulletin_$n.log"; python -u av_bulletin.py --ckpt "$EYE" --pred "$f" --n_ep 100 2>&1 | grep --line-buffered -v Warn > "$k.tmp"; mv "$k.tmp" "$k"; fi
    done
    sleep 60
  done
) & JEU=$!
python -u av_trou_sens.py --ckpt "$EYE" --out "$L/$NOM.pt" --steps "$STEPS" --every "$EVERY" --resume 1 $ARGS 2>&1 | grep --line-buffered -v Warn >> "$L/$NOM.log"
echo "ENTRAÎNEMENT TERMINÉ (code ${PIPESTATUS[0]})" >> "$L/$NOM.log"
sleep 900; kill $JEU 2>/dev/null; sync_drive; kill $SYNC 2>/dev/null   # laisse finir le dernier jeu, dernière recopie
