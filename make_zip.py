"""Package all required app modules and preserved research/deployment sources."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "FitGuide_双项目整合升级版.zip"
ROOT_FILES = {".gitignore", ".gitattributes", "CONTRIBUTING.md", "README.md", "requirements.txt",
              "requirements-dev.txt", "project.config.json", "run_fitguide.py", "make_zip.py"}
DIRECTORIES = {"backend", "miniprogram", "docs", "tests", "training", "deploy", "assets"}


def include(path):
    rel = path.relative_to(ROOT)
    if not path.is_file() or any(part in {".git", ".venv", "__pycache__", "node_modules"} for part in rel.parts):
        return False
    if path.suffix.lower() in {".pyc", ".pyo", ".pem", ".key", ".pt", ".pth", ".pkl", ".onnx"}:
        return False
    if path.name in {".env", "fitguide.env", "sessions.json", "plans.json", "project.private.config.json"}:
        return False
    if rel.parts[:2] == ("backend", "data") and rel.as_posix() != "backend/data/demo_videos.json":
        return False
    return rel.as_posix() in ROOT_FILES or rel.parts[0] in DIRECTORIES


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    files = [path for path in ROOT.rglob("*") if include(path)]
    with ZipFile(OUT, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(OUT) as archive:
        assert archive.testzip() is None
        for name in ("backend/realtime_coach.py", "backend/video_review.py", "backend/equipment.py", "backend/auth.py",
                     "miniprogram/components/coaching-report/coaching-report.wxml", "miniprogram/pages/live/live.js"):
            assert name in archive.namelist(), name
    print(f"{OUT} ({len(files)} files)")
