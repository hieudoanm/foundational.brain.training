"""Minimal end-to-end: fetch UCL -> preprocess -> train (xtiny, few steps)."""
import subprocess, sys

def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)

run("-m", "datasets", "fetch", "ucl_opm_auditory", "--yes")
run("-m", "preprocessing",
    "data/ucl_opm_auditory/extracted/auditory_OPM_stationary/sub-002/ses-001/meg",
    "data/ucl_opm_auditory/preprocessed/run-001",
    "--config", "preprocessing/configs/ucl_baseline.yaml")
run("-m", "training.pretrain",
    "--config", "configs/training/masked_reconstruction.yaml",
    "--recording", "data/ucl_opm_auditory/preprocessed/run-001",
    "--out", "runs/exp-quickstart")
