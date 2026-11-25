"""Build a clean source archive for WeChat DevTools."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "FitGuide_微信小程序_移动版.zip"
FILES = [".gitignore", "README.md", "requirements.txt", "project.config.json",
         "run_fitguide.py", "make_zip.py", "backend/__init__.py", "backend/main.py",
         "backend/pose_engine.py", "backend/data/demo_videos.json"]

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    include = [ROOT / file for file in FILES]
    for directory in ("miniprogram", "docs", "tests"):
        include.extend(file for file in (ROOT/directory).rglob("*")
                       if file.is_file() and not any(
                           part.startswith(".") or part == "__pycache__"
                           for part in file.relative_to(ROOT).parts))
    with ZipFile(OUT, "w", ZIP_DEFLATED) as archive:
        for file in sorted(include):
            archive.write(file, file.relative_to(ROOT).as_posix())
    print(OUT)
