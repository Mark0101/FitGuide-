"""Verify the Git snapshot, then optionally restore one of the frozen local bundles."""
import argparse
import csv
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    "b88fa54aed5da25aab6c3439421eb814ec098f8b9691c96b47423b3f5c3c341b": "FitGuide_R9_深蹲前倾研究版/",
    "d3398e32e7e0586a5cf5c2b2c9755f874da46f59ea693b839cec600c60484e9f": "R9/",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    manifest = (ROOT / "snapshot.sha256").read_text(encoding="utf-8").splitlines()
    for entry in manifest:
        expected, name = entry.split("  ", 1)
        check(digest((ROOT / name).read_bytes()) == expected, name)
    folder = ROOT / "R9/study9"
    metrics = rows(folder / "combined_metrics.csv")
    check(len(metrics) == 48, "Missing comparisons")
    for row in metrics:
        tp, fp, fn, extra, pos = [int(row[k]) for k in ("tp", "fp", "fn", "extra", "positive")]
        check(tp + fn == pos, row)
        if pos:
            check(abs(float(row["recall"]) - tp / pos) < 1e-10, row)
            check(abs(float(row["f1"]) - 2 * tp / (tp + fp + extra + pos)) < 1e-10, row)
        if row["view"] == "diagonal" and row["scope"] == "all" and row["arm"] == "combined":
            print(row["mode"], row["split"], f"TP {tp}/{pos}, FP {fp}, extra {extra}")
    views = rows(folder / "view_guard.csv")
    check(sum(int(r["locked_samples"]) for r in views) == 9632, "View sample count")
    check(all(int(r["diagonal"]) == 0 for r in views if r["view"] != "diagonal"), "View veto")
    print(f"OK: {len(manifest)} files and stored summary metrics. No inference ran.")


def restore(archive, target):
    # Only materialize the original R9 tree, never arbitrary archive paths.
    prefix = ARCHIVES.get(digest(archive.read_bytes()))
    check(prefix, "Expected original 2026-12-21 R9 or handoff ZIP")
    target = target.resolve()
    check(not target.exists(), "Choose a new folder")
    with zipfile.ZipFile(archive) as z:
        manifest = z.read(prefix + "SHA256SUMS_R9.txt")
        entries = [line.split("  ", 1) for line in manifest.decode("utf-8").splitlines()]
        check(len(entries) == 291, "Unexpected manifest size")
        for expected, name in entries:
            check((target / name).resolve().is_relative_to(target), name)
            data = z.read(prefix + name)
            check(digest(data) == expected, name)
            if name.endswith(".py"):
                archived = data.replace(b"\r\n", b"\n").rstrip(b"\n")
                check((ROOT / "R9" / name).read_bytes().rstrip(b"\n") == archived, name)
        target.mkdir(parents=True)
        for _, name in entries:
            p = target / name
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as file:
                file.write(z.read(prefix + name))
        (target / "SHA256SUMS_R9.txt").write_bytes(manifest)
    print("Verified and restored the frozen R9 package to", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.out):
        parser.error("Use --archive and --out together")
    verify()
    if args.archive:
        restore(args.archive, args.out)
