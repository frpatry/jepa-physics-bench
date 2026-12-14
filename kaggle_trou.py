"""
FILM À TROU sur KAGGLE en session de fond (13 déc. 2026) : entraîne une imagination (av_trou_sens.py, œil gelé bebe5loc_0e_70k) puis la fait jouer (av_trou_play.py).
Les sorties restent dans /kaggle/working (modèle, journaux, GIF). NOM = préfixe ; ARGS = options d'entraînement ; STEPS. Poussé par kaggle_trou_push.sh.
"""
import glob, os, subprocess
NOM = os.environ["NOM"]; ARGS = os.environ["ARGS"]; STEPS = os.environ.get("STEPS", "30000")
REPO = "/tmp/jepa-physics-bench"; D = "/kaggle/working"; sh = lambda c: subprocess.run(c, shell=True, check=False)
sh(f"git clone -q https://github.com/frpatry/jepa-physics-bench {REPO}; git -C {REPO} log --oneline -1")
sh("pip -q install git+https://github.com/rbalestr-lab/lejepa && echo LEJEPA OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
eye = glob.glob("/kaggle/input/**/bebe5loc_0e_70k.pt", recursive=True)[0]; print(f"ŒIL {eye}", flush=True)
sh(f"cd {REPO} && python -u av_contour_diag.py --ckpt {eye} --vary 0.5 --contour 0.5 --n 1000 --out {D}/contour.png 2>&1 | grep --line-buffered -v Warn | tee {D}/contour.log")
sh(f"cd {REPO} && timeout 9h python -u av_trou_sens.py --ckpt {eye} --out {D}/{NOM}.pt --steps {STEPS} --every 5000 {ARGS} 2>&1 | grep --line-buffered -v Warn | tee {D}/{NOM}.log")
for scr in ("film", "phys"):                                       # ce qu'il imagine : l'objet voyage-t-il dans le film rempli ; où va l'objet avec les vrais gestes
    sh(f"cd {REPO} && python -u av_trou_{scr}.py --ckpt {eye} --pred {D}/{NOM}.pt 2>&1 | grep --line-buffered -v Warn | tee {D}/{scr}.log | grep -v '^   lot'")
for L in ("derriere", "cote", "devant"):                            # jeu d'objet : regard tous les 4 gestes (15 gestes par plan = pire, mesuré le 14 déc.)
    sh(f"cd {REPO} && python -u av_trou_play.py --ckpt {eye} --pred {D}/{NOM}.pt --var B --easy {L} --n_ep 40 --steps 120 --mur 0.3 --n_exec 4 --meme 1 --viz_ep 6 --viz {D}/jeu_{L}_4.png --gif {D}/gif_{L}_4 2>&1 | grep --line-buffered -v Warn | tee {D}/jeu_{L}_4.log | tail -5")
for nom, o in (("pusht", ""), ("pusht_loin", "--mur 0.3")):         # Push-T (jamais appris), T de taille normale
    sh(f"cd {REPO} && python -u av_trou_play.py --ckpt {eye} --pred {D}/{NOM}.pt --var B --task pusht --n_ep 40 --steps 200 --n_exec 4 {o} --meme 1 --viz_ep 6 --viz {D}/{nom}.png --gif {D}/gif_{nom} 2>&1 | grep --line-buffered -v Warn | tee {D}/{nom}.log | tail -5")
sh(f"ls -la {D}")
