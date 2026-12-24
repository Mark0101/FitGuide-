"""Check the published, dependency-free snapshot in the regular test suite."""
from pathlib import Path
import subprocess
import sys


def test_r9_summary():
    subprocess.run([sys.executable, str(Path(__file__).with_name("verify.py"))], check=True)
