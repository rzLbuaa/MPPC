"""Create a reproducible source-only archive from an explicitly reviewed manifest."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


MANIFEST = "PUBLIC.sha256"
ROOT = Path(__file__).resolve().parents[1]
PATH = re.compile(
    r"(?:(?:clinical_ai|tests)/[a-z0-9_]+\.py|docs/[a-z0-9_]+\.md|"
    r"tools/export_public\.py|\.github/workflows/reference\.yml|"
    r"README\.md|CODE_AVAILABILITY\.md|LICENSE|SECURITY\.md|"
    r"pyproject\.toml|\.gitignore|\.gitattributes)"
)


def _read(root: Path, name: str) -> bytes:
    p = root
    for part in name.split("/"):
        p = p / part
        if p.is_symlink():
            raise ValueError("Symlinks are excluded")
    if not p.is_file():
        raise ValueError("A reviewed file is missing")
    data = p.read_bytes()
    if b"\0" in data or b"\r" in data:
        raise ValueError("Only LF text files are supported")
    data.decode("utf-8")
    return data


def reviewed(root: Path) -> dict[str, bytes]:
    manifest = _read(root, MANIFEST)
    files = {MANIFEST: manifest}
    seen = set()
    for line in manifest.decode("ascii").splitlines():
        digest, sep, name = line.partition("  ")
        if (not sep or not re.fullmatch("[0-9a-f]{64}", digest) or
                not PATH.fullmatch(name) or name.casefold() in seen):
            raise ValueError("Unexpected or duplicate manifest entry")
        seen.add(name.casefold())
        data = _read(root, name)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Review required for modified file {name}")
        files[name] = data
    if not {"LICENSE", "README.md", "pyproject.toml", "tools/export_public.py",
            "clinical_ai/__init__.py"}.issubset(files):
        raise ValueError("Incomplete source manifest")
    return files


def archive(root: Path, target: Path) -> int:
    files = reviewed(root)
    if target.suffix != ".zip":
        raise ValueError("Use a new .zip path")
    with target.open("xb") as output:
        with ZipFile(output, "w") as bundle:
            for name, data in sorted(files.items()):
                entry = ZipInfo("MPPC-main/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                bundle.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.check:
            print("Verified", len(reviewed(ROOT)) - 1, "reviewed files")
        else:
            print("Archived", archive(ROOT, args.output), "files including the manifest")
    except ValueError as exc:
        print("Check failed:", str(exc) if type(exc) is ValueError else "Invalid text encoding",
              file=sys.stderr)
        return 1
    except OSError:
        print("Unable to read sources or create a new archive", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
