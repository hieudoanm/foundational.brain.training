"""Evaluate a trained checkpoint with the classical-PSD baseline."""
import subprocess, sys
subprocess.run([sys.executable, "-m", "foundational_bench.run_benchmark",
                "--help"], check=False)
