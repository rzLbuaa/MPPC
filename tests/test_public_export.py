"""Fixtures are disposable and contain no patient or deployment data."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.export_public import MANIFEST, archive, reviewed


class PublicExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "public.zip"
        self.files = ["LICENSE", "README.md", "pyproject.toml", "tools/export_public.py",
                      "clinical_ai/__init__.py"]
        for name in self.files:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"public")
        self.manifest = self.root / MANIFEST
        self.manifest.write_bytes("".join(sha256(b"public").hexdigest() + "  " + name + "\n"
                                          for name in self.files).encode())

    def test_exclude_extra_files_and_refuse_overwrite(self):
        for name in [".env", "clinical_ai/extra.py", "private.txt"]:
            (self.root / name).write_bytes(b"unlisted example")
        archive(self.root, self.output)
        with ZipFile(self.output) as z:
            self.assertEqual(sorted(z.namelist()),
                             sorted("MPPC-main/" + n for n in self.files + [MANIFEST]))
        with self.assertRaises(FileExistsError):
            archive(self.root, self.output)
        second = self.root / "other.zip"
        archive(self.root, second)
        self.assertEqual(self.output.read_bytes(), second.read_bytes())

    def test_changed_or_missing_input_stops_before_writing(self):
        path = self.root / "README.md"
        path.write_bytes(b"edited example")
        with self.assertRaises(ValueError):
            archive(self.root, self.output)
        path.unlink()
        with self.assertRaises(ValueError):
            archive(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_forbidden_path_and_duplicate(self):
        data = self.manifest.read_bytes()
        for name in [".env", "clinical_ai/../x.py", "../../README.md", "README.md",
                     "docs/export.csv", "/tmp/example.py"]:
            self.manifest.write_bytes(data + (sha256(b"x").hexdigest() + "  " + name).encode())
            with self.assertRaisesRegex(ValueError, "manifest entry"):
                reviewed(self.root)

    def test_no_symlinks(self):
        path = self.root / "README.md"
        path.unlink()
        try:
            path.symlink_to(self.root / "LICENSE")
        except OSError:
            self.skipTest("Symlinks are unavailable on this platform")
        with self.assertRaisesRegex(ValueError, "Symlinks"):
            reviewed(self.root)
