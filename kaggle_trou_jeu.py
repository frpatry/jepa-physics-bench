"""
FILM À TROU sur KAGGLE, JEU SEUL (14 déc. 2026) : fait jouer une imagination déjà entraînée (sortie d'un autre kernel, ex. trou-contour-a/trou_contour.pt), sans rien apprendre.
PRED = nom du fichier .pt ; JEUX = lignes « nom|options de av_trou_play.py » séparées par « ;; ». Poussé par kaggle_trou_jeu_push.sh.
"""
import glob, os, subprocess
PRED = os.environ["PRED"]; JEUX = [j.split("|", 1) for j in os.environ["JEUX"].split(";;")]
REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bebe5loc_0e_70k.pt", recursive=True)[0]; pred = glob.glob(f"/kaggle/input/**/{PRED}", recursive=True)[0]; print(f"ŒIL {eye} | IMAGINATION {pred}", flush=True)
for nom, opts in JEUX:
    sh(f"cd {REPO} && python -u av_trou_play.py --ckpt {eye} --pred {pred} --var B {opts} --viz {D}/{nom}.png --gif {D}/gif_{nom} 2>&1 | grep --line-buffered -v Warn | tee {D}/{nom}.log")
sh(f"ls -la {D}")
