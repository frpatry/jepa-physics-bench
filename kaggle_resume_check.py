"""
CONTRÔLE --check N des têtes « résumé » finales sur KAGGLE (aucun entraînement). Entrées : œil (jeu de données jepa-resume-tetes) + sorties des kernels resume4-a / resume5-a.
"""
import glob, os, subprocess
CHECK = os.environ.get("CHECK", "3"); NCH = os.environ.get("NCH", "16"); REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bebe5loc_0e_70k.pt", recursive=True)[0]
for nom in os.environ.get("NOMS", "resume4_nofut,resume5_nofut_sent").split(","):
    f = glob.glob(f"/kaggle/input/**/{nom}.pt", recursive=True)[0]; print(f"ŒIL {eye} | TÊTE {f}", flush=True)
    sh(f"cd {REPO} && python -u av_resume_plan.py --check {CHECK} --n_chunk {NCH} --ckpt {eye} --res {f} --task objet 2>&1 | grep --line-buffered -v Warn | tee {D}/{nom}_check{CHECK}.log")
