"""Exercise all three client layouts without opening a microphone or reading a key."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import client_paths as paths


class ClientPaths(unittest.TestCase):
    def test_private_key_locations(self):
        home = Path.home()
        suffix = Path(paths.PROJECT) / "api-key.txt"
        for system, env, base in [
            ("win32", {"APPDATA": str(home / "Roaming")}, home / "Roaming"),
            ("darwin", {}, home / "Library" / "Application Support"),
            ("linux", {}, home / ".config"),
            ("linux", {"XDG_CONFIG_HOME": "relative"}, home / ".config"),
            ("linux", {"XDG_CONFIG_HOME": str(home / "cfg")}, home / "cfg"),
        ]:
            with self.subTest(system=system, base=base), patch.object(sys, "platform", system), \
                    patch.dict(os.environ, env, clear=True), patch.object(Path, "home", return_value=home):
                self.assertEqual(paths.key_file(), base / suffix)
                os.environ["SPLASH_API_KEY_FILE"] = str(home / "private" / "client-key")
                self.assertEqual(paths.key_file(), home / "private" / "client-key")

    def test_platform_specific_ffmpeg(self):
        with TemporaryDirectory() as td, patch.object(paths, "ROOT", Path(td)):
            for system, filename in [("win32", "ffmpeg.exe"), ("linux", "ffmpeg"), ("darwin", "ffmpeg")]:
                with self.subTest(system=system), patch.object(sys, "platform", system):
                    with patch.object(paths.shutil, "which", return_value=str(Path(td) / filename)) as which:
                        self.assertEqual(paths.ffmpeg_path(), Path(td) / filename)
                        which.assert_called_once_with(filename)
            with patch.object(paths.shutil, "which", return_value=None):
                with self.assertRaises(FileNotFoundError):
                    paths.ffmpeg_path()


if __name__ == "__main__":
    unittest.main()
