"""Reproduce everything: python run_all.py  (about 10-15 min on 1 CPU)."""
import subprocess, sys
for m in ["src.eda", "src.stage1_compare", "src.stage2_experiments", "src.stage3_final", "src.stage4_verify_extra"]:
    print(">>>", m, flush=True)
    subprocess.run([sys.executable, "-W", "ignore", "-m", m], check=True)
