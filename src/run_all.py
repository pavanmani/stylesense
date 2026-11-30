"""Run the whole StyleSense pipeline in the right order (after src/make_sample.py).

    python src/run_all.py                 # everything, including fine-tuning (GPU recommended)
    python src/run_all.py --skip-finetune # everything except the fine-tuning extension
    python src/run_all.py --from 05a      # restart from a given notebook after fixing something

Each notebook is executed in place, so its tables and charts are saved inside the .ipynb file.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# (name, command). Notebook steps are run with nbconvert; others are plain scripts.
STEPS = [
    ("features",  [PY, "src/features.py"]),                       # ResNet-50 + colour histograms
    ("01", "01_eda"),
    ("02", "02_image_features"),
    ("03", "03_dim_reduction"),
    ("04", "04_visual_clustering"),
    ("05a", "05a_popularity"),
    ("05b", "05b_customer_segments"),
    ("05c", "05c_market_basket"),
    ("05d", "05d_collaborative_filtering"),
    ("05e", "05e_item2vec"),
    ("07", "07_autoencoder"),
    ("eval", [PY, "src/run_eval.py"]),
    ("06", "06_evaluation"),
    # --- extension: fine-tuning (skipped with --skip-finetune)
    ("finetune", [PY, "src/finetune.py"]),
    ("08", "08_finetuned_features"),
    ("eval-ft", [PY, "src/run_eval.py"]),
    ("06-ft", "06_evaluation"),
]
FINETUNE_STEPS = {"finetune", "08", "eval-ft", "06-ft"}


def notebook_cmd(name):
    return [PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=7200", f"notebooks/{name}.ipynb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--from", dest="start", default=None, help="step name to start from, e.g. 05a")
    a = ap.parse_args()

    names = [s[0] for s in STEPS]
    first = names.index(a.start) if a.start else 0
    t_all = time.time()
    for name, what in STEPS[first:]:
        if a.skip_finetune and name in FINETUNE_STEPS:
            continue
        cmd = notebook_cmd(what) if isinstance(what, str) else what
        print(f"\n=== {name}: {' '.join(cmd[-1:] if isinstance(what, str) else cmd[1:])}", flush=True)
        t = time.time()
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"\nStep '{name}' failed. Fix the problem, then continue with:\n"
                  f"    python src/run_all.py --from {name}", flush=True)
            sys.exit(1)
        print(f"=== {name} done in {(time.time() - t) / 60:.1f} min", flush=True)
    print(f"\nAll done in {(time.time() - t_all) / 60:.0f} min.")


if __name__ == "__main__":
    main()
