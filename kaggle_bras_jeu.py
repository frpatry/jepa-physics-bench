"""
JEU AU BRAS sur KAGGLE (1er janv. 2027) : fait jouer une imagination « film à trou au bras » déjà entraînée (sortie d'un autre kernel), sans rien apprendre.
PRED = nom du fichier .pt ; JEUX = lignes « nom|options de av_bras_jeu.py » séparées par « ;; ». Poussé par kaggle_bras_jeu_push.sh.
"""
import glob, os, subprocess
PRED = os.environ["PRED"]; JEUX = [[x.strip() for x in j.split("|", 1)] for j in os.environ["JEUX"].split(";;")]
REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bras2b_0e_135k.pt", recursive=True)[0]; pred = glob.glob(f"/kaggle/input/**/{PRED}", recursive=True)[0]; print(f"ŒIL {eye} | IMAGINATION {pred}", flush=True)
for nom, opts in JEUX:
    scr, opts = (opts.split(" ", 1) + [""])[:2] if opts.startswith("@") else ("@av_bras_jeu.py", f"{opts} --gif {D}/gif_{nom}")   # « nom|@autre_script.py options » : un autre examen avec le même œil et la même imagination
    sh(f"cd {REPO} && python -u {scr[1:]} --ckpt {eye} --pred {pred} {opts} 2>&1 | grep --line-buffered -v Warn | tee {D}/{nom}.log")
sh(f"ls -la {D}")
