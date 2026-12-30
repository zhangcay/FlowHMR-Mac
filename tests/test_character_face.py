"""2D expression overlay metadata and atlas storage in the character library."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parents[1] / "blender" / "flowhmr_bridge"))

from flowhmr.character_files import CharacterFiles
from flowhmr.character_library import CharacterLibrary


SPEC = {
    "type": "overlay2d",
    "atlas": "face/expressions.png",
    "columns": 4,
    "rows": 4,
    "layers": ["blush", "browUp", "browDown", "blinkLeft", "blinkRight", "happyEyeLeft", "happyEyeRight",
               "mouthOpen", "mouthSmile", "mouthFrown", "mouthPucker", "mouthWide"],
    "skin": 12,
    "mask": 13,
    "projection": {"anchor": "head", "center": [0.0, 0.061755], "span": 0.136402},
}


class CharacterFaceLibraryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.source = root / "source"
        (self.source / "face").mkdir(parents=True)
        self.model = self.source / "hero.fbx"
        self.atlas = self.source / "face" / "expressions.png"
        self.model.write_bytes(b"fbx model")
        self.atlas.write_bytes(b"png atlas")
        self.library = CharacterLibrary(root / "library")
        self.files = CharacterFiles()

    def tearDown(self):
        self.temp.cleanup()

    def _ticket(self, with_atlas=True):
        ticket = self.files.register(str(self.model))["ticket"]
        if with_atlas:
            self.assertEqual(self.files.resource(ticket, SPEC["atlas"]), self.atlas.resolve())
        return ticket

    def test_face_metadata_and_atlas_round_trip(self):
        entry = self.library.save(self.files, self._ticket(), "Hero", face=SPEC)
        self.assertEqual(entry["face"]["atlas"], "face/expressions.png")
        directory = self.library.root / entry["id"]
        self.assertEqual((directory / "files/face/expressions.png").read_bytes(), b"png atlas")
        manifest = json.loads((directory / "character.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["face"]["layers"], SPEC["layers"])

        model = self.library.snapshot([])["models"][0]
        self.assertEqual(model["face"]["projection"]["span"], 0.136402)
        opened = self.library.open(entry["id"], self.files)
        self.assertEqual(opened["face"]["atlas"], "face/expressions.png")
        self.assertEqual(self.files.resource(opened["ticket"], "face/expressions.png"),
                         (directory / "files/face/expressions.png").resolve())

        self.atlas.unlink()
        self.assertEqual(self.library.snapshot([])["models"][0]["face"]["atlas"], "face/expressions.png")

    def test_missing_atlas_file_drops_face_metadata(self):
        entry = self.library.save(self.files, self._ticket(), "Hero", face=SPEC)
        (self.library.root / entry["id"] / "files/face/expressions.png").unlink()
        model = self.library.snapshot([])["models"][0]
        self.assertNotIn("face", model)
        self.assertNotIn("face", self.library.open(entry["id"], self.files))

    def test_face_requires_bundled_atlas_and_valid_spec(self):
        with self.assertRaises(ValueError):
            self.library.save(self.files, self._ticket(with_atlas=False), "Hero", face=SPEC)
        bad = dict(SPEC)
        bad["rows"] = 0
        with self.assertRaises(ValueError):
            self.library.save(self.files, self._ticket(), "Hero", face=bad)
        bad = json.loads(json.dumps(SPEC))
        bad["atlas"] = "../escape.png"
        with self.assertRaises(ValueError):
            self.library.save(self.files, self._ticket(), "Hero", face=bad)
        bad = json.loads(json.dumps(SPEC))
        bad["layers"] = ["blinkLeft", "blinkLeft"]
        with self.assertRaises(ValueError):
            self.library.save(self.files, self._ticket(), "Hero", face=bad)

        plain = self.library.save(self.files, self._ticket(with_atlas=False), "Plain")
        self.assertNotIn("face", plain)
        self.assertNotIn("face", self.library.open(plain["id"], self.files))

    def test_sync_registers_atlas_and_writes_metadata(self):
        import sync

        flowhmr_root = Path(self.temp.name) / "flowhmr-app"
        flowhmr_root.mkdir()
        (flowhmr_root / "flowhmr").symlink_to(REPO / "flowhmr", target_is_directory=True)
        spec_path = self.source / "hero_face.json"
        spec_path.write_text(json.dumps(SPEC), encoding="utf-8")
        entry, notes = sync.sync_to_library(
            self.model, "Hero Face", flowhmr_root, set_default=False,
            face_spec=str(spec_path), log=lambda *_: None,
        )
        self.assertEqual(entry["face"]["atlas"], "face/expressions.png")
        self.assertTrue(any("2D 表情" in line for line in notes))
        directory = flowhmr_root / "models/characters" / entry["id"]
        self.assertEqual((directory / "files/face/expressions.png").read_bytes(), b"png atlas")
        manifest = json.loads((directory / "character.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["face"]["skin"], 12)


if __name__ == "__main__":
    unittest.main()
