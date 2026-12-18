"""Find local client files on Windows, Linux and macOS. Never read a key from cwd."""
import os
from pathlib import Path
import shutil
import sys

PROJECT = "SEP-SPLASH"
ROOT = Path(__file__).resolve().parents[1]


def key_file():
    override = os.environ.get("SPLASH_API_KEY_FILE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ["APPDATA"])
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", ""))
        if not base.is_absolute():
            base = Path.home() / ".config"
    if not base.is_absolute():
        raise ValueError("Set SPLASH_API_KEY_FILE to the path of a private key file")
    return base / PROJECT / "api-key.txt"


def ffmpeg_path():
    name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    local = ROOT / "dist" / "media-tools" / name
    if local.is_file() and os.access(local, os.X_OK):
        return local
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError("Install FFmpeg under dist/media-tools or add it to PATH")
