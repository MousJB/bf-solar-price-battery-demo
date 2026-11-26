"""Cross-platform equivalent of `make all` (Windows has no make by default)."""
import subprocess
import sys

STEPS = [
    "src.data.download", "src.data.load", "src.features.build", "src.models.solar",
    "src.models.price", "src.battery.backtest", "src.reporting.figures", "src.reporting.report",
]

if __name__ == "__main__":
    for s in STEPS:
        print(f"==> {s}", flush=True)
        subprocess.run([sys.executable, "-m", s], check=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", "notebooks/demo.ipynb"], check=True)
