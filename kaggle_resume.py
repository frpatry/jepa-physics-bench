"""
TÊTE « RÉSUMÉ » sur KAGGLE (13 déc. 2026, crédits Colab épuisés) : reprend une tête av_resume.py là où elle s'est arrêtée, œil gelé bebe5loc_0e_70k.
Entrées : jeu de données privé francoispatry/jepa-resume-tetes (œil + têtes) et, pour un relais, la sortie du kernel précédent (la sauvegarde la plus avancée gagne).
NOM = préfixe de la tête (resume4_nofut | resume5_nofut_sent) ; ARGS = options d'entraînement ; HEURES = arrêt propre. Poussé par kaggle_resume_push.sh.
"""
import glob, os, subprocess, torch
NOM = os.environ["NOM"]; ARGS = os.environ["ARGS"]; HEURES = os.environ.get("HEURES", "10.5"); STEPS = os.environ.get("STEPS", "20000")
REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bebe5loc_0e_70k.pt", recursive=True)[0]
C = {f: int(torch.load(f, map_location="cpu", weights_only=False)["it"]) for f in glob.glob(f"/kaggle/input/**/{NOM}*.pt", recursive=True)}
init = max(C, key=C.get); print(f"ŒIL {eye} | REPRISE {init} (pas {C[init]})", flush=True)
sh(f"cd {REPO} && python -u av_resume.py --ckpt {eye} --init {init} --out {D}/{NOM}.pt --steps {STEPS} --eval_every 2000 --hours {HEURES} {ARGS} 2>&1 | grep --line-buffered -v Warn | tee {D}/{NOM}.log")
sh(f"cd {REPO} && python -u av_resume_plan.py --check 2 --ckpt {eye} --res {D}/{NOM}.pt --task objet 2>&1 | grep --line-buffered -v Warn | tee {D}/{NOM}_controle.log; ls -la {D}")
