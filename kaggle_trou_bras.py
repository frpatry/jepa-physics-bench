"""
FILM À TROU AU BRAS sur KAGGLE en session de fond (31 déc. 2026) : seulement l'ENTRAÎNEMENT (av_trou_sens.py, œil gelé = bébé au bras bras2b, pas 135 000).
Devinette : début du film (2 à 5 images, son bras, son toucher, son ouïe) + image de fin -> il remplit ses sens du milieu. Films = son jeu libre (4–5 objets).
Les sorties restent dans /kaggle/working (modèle, copies, journal). NOM = préfixe ; ARGS = options ; STEPS ; EVERY. Poussé par kaggle_trou_bras_push.sh.
"""
import glob, os, subprocess
NOM = os.environ["NOM"]; ARGS = os.environ["ARGS"]; STEPS = os.environ.get("STEPS", "30000"); EVERY = os.environ.get("EVERY", "5000")
REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bras2b_0e_135k.pt", recursive=True)[0]; print(f"ŒIL {eye}", flush=True)
INIT = os.environ.get("INIT", "")   # nom de fichier d'une imagination déjà entraînée (sortie d'un autre kernel, KSRC) : on repart d'elle
if INIT: f = glob.glob(f"/kaggle/input/**/{INIT}", recursive=True); assert f, f"{INIT} introuvable dans /kaggle/input"; ARGS += f" --init {f[0]}"; print(f"REPREND {f[0]}", flush=True)
sh(f"cd {REPO} && timeout 10h python -u av_trou_sens.py --ckpt {eye} --out {D}/{NOM}.pt --steps {STEPS} --every {EVERY} {ARGS} 2>&1 | grep --line-buffered -v Warn | tee {D}/{NOM}.log")
sh(f"ls -la {D}")
