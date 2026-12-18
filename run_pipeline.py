"""Régénère tous les artefacts sans ouvrir de fenêtres Matplotlib."""
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
if __name__ == "__main__":
    env = dict(os.environ, SEGMENTATION_HEADLESS="1", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # Le réglage précède le test. Le modèle métier est ensuite réajusté sur tous les clients.
    order = [1, 2, 3, 12, 11, 10, 13, 4, 5, 6, 7, 8, 9, 14]
    scripts = [next(BASE.glob(f"{i:02d}_*.py")) for i in order]
    for script in scripts:
        print(f"Exécution : {script.name}", flush=True)
        subprocess.run([sys.executable, str(script)], cwd=BASE, env=env, check=True)
    for script, args in [("test_cleaning.py", []), ("run_checks.py", ["--dashboard"])]:
        subprocess.run([sys.executable, str(BASE / script), *args], cwd=BASE, env=env, check=True)
    subprocess.run([sys.executable, str(BASE / "15_report_assets.py")], cwd=BASE, env=env, check=True)
