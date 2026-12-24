"""The historical research scripts require the local evidence bundle and pose runtime."""
from pathlib import Path

# Use verify.py for the portable summary. Run the bundle's standalone test
# entry points in the restored folder as documented in README.md.
collect_ignore = [] if (Path(__file__).parent / "R9/SHA256SUMS_R9.txt").is_file() else ["R9"]
