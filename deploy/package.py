"""Create a source-only server bundle without local videos, records or research data."""
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[1]
target = root / "fitguide-server.tar.gz"
files = [root / "requirements.txt", *sorted((root / "backend").glob("*.py")),
         *sorted((root / "backend/form_specs").glob("*.json")),
         root / "backend/data/demo_videos.json", *sorted((root / "deploy").glob("*"))]
files = [file for file in files if file.is_file() and file.name != "fitguide.env"]
assert all(file.is_relative_to(root) for file in files)
with tarfile.open(target, "w:gz") as bundle:
    for file in files:
        bundle.add(file, arcname=file.relative_to(root).as_posix())
print(f"Created {target} ({len(files)} files)")
