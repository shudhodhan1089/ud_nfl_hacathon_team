"""Run compute_joint_eligibility and its prerequisites."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution.consumer_cli import run

if __name__ == "__main__":
    run(3)
