#!/bin/bash
# Pousse la reprise d'une tête « résumé » en session de fond Kaggle (T4).   bash kaggle_resume_push.sh <kernel> <NOM> "<ARGS>" [kernel_source_precedent]
K=${1:?nom du kernel}; NOM=${2:?préfixe de la tête}; ARGS=${3:?options}; PREV=${4:-}; DIR=$(mktemp -d); HERE="$(cd "$(dirname "$0")" && pwd)"
{ printf 'import os; os.environ.update(NOM=%s, ARGS=%s, HEURES=%s, STEPS=%s)\n' "'$NOM'" "'$ARGS'" "'${HEURES:-10.5}'" "'${STEPS:-20000}'"; cat "$HERE/kaggle_resume.py"; } > "$DIR/run.py"
cat > "$DIR/kernel-metadata.json" <<J
{"id": "francoispatry/$K", "title": "$K", "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["francoispatry/jepa-resume-tetes"], "kernel_sources": $([ -n "$PREV" ] && echo "[\"francoispatry/$PREV\"]" || echo "[]"), "competition_sources": []}
J
head -1 "$DIR/run.py"; "$HERE/arc3/.venv/bin/kaggle" kernels push -p "$DIR" --accelerator NvidiaTeslaT4
