"""Runs tests/fbx_face_smoke.mjs for the 2D FBX expression weight mapping."""
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@unittest.skipUnless(NODE, "node is not installed")
class FbxFaceJsTest(unittest.TestCase):
    def test_overlay_mapping_and_presets(self):
        result = subprocess.run([NODE, str(REPO / "tests/fbx_face_smoke.mjs")],
                                cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("FBX_FACE_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
