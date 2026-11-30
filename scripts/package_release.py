#!/usr/bin/env python3
"""Package only project sources/configs/tests/docs; never raw data or environments."""
from pathlib import Path
import argparse
import hashlib
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing archive: {out}")
    files = []
    for name in ("src/umi2robot", "configs", "tests", "scripts", "docs", "evidence", "third_party"):
        files.extend(p for p in (root / name).rglob("*") if p.is_file()
                     and not any(part in ("__pycache__", ".DS_Store", ".pytest_cache", ".git") for part in p.parts)
                     and p.suffix not in (".pyc", ".log"))
    files.extend(root / name for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md", ".gitignore", "requirements.txt"))
    files.extend((root / "dist").glob("umi2robot-0.3.1-*.whl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(set(files)):
            archive.write(path, "umi2robot-0.3.1/" + path.relative_to(root).as_posix())
    with zipfile.ZipFile(out) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC error: {bad}")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(out.suffix + ".sha256").write_text(f"{digest}  {out.name}\n")
    print(f"{out}\n{out.stat().st_size} bytes; {len(set(files))} files\nSHA256 {digest}")


if __name__ == "__main__":
    main()
