"""Fetch verified public inputs for the offline audio packer, or optional speaker files.

Read docs/AUDIO.md and the upstream licenses first. This tool never starts the
server, uploads data, fetches the base LLM, or reads any Splash credential.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "sense": "mlx-community/SenseVoiceSmall/resolve/8ddd966bd96243cff196422f81f0c5d955814792",
    "sense-info": "FunAudioLLM/SenseVoiceSmall/resolve/4fc3c8672be577c524b60dc91b119a70f164ded1",
    "ast": "MIT/ast-finetuned-audioset-10-10-0.4593/resolve/f826b80d28226b62986cc218e5cec390b1096902",
    "qwen": "Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat",
    "speaker": "arbazsiddiqui/voxlock/resolve/1df3074af3359070ec1c08d9627f3a28d711b9b9",
}
EXPECTED = {
    "sense/model.safetensors": "7abe356045684ae374ea60e6b8dbc967222d7d1e35cc222be870c94630b1c38a",
    "sense-info/am.mvn": "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    "sense-info/chn_jpn_yue_eng_ko_spectok.bpe.model":
        "aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8",
    "ast/model.safetensors": "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d",
    "ast/config.json": "a93d525511d77e8ecc933d09674b85099815bbbb417c228a4edd655e252fb9ff",
}
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
VOXLOCK = {
    "onnx/v2/enroll.onnx": "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29",
    "onnx/v2/chunk_int8.onnx": "c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
RUNTIMES = {
    "win32": ("onnxruntime-win-x64-1.23.2", ".zip", "onnxruntime.dll",
              "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd"),
    "linux": ("onnxruntime-linux-x64-1.23.2", ".tgz", "libonnxruntime.so.1.23.2",
              "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, output, expected, offline):
    if output.is_file():
        if digest(output) != expected:
            raise ValueError(f"Unexpected SHA-256 for {output}. Move the file aside before retrying.")
        return
    if offline:
        raise FileNotFoundError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    print("Downloading", output.name, flush=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as t:
        tmp = Path(t) / "download"
        curl = "curl.exe" if os.name == "nt" else "curl"
        subprocess.run([curl, "--disable", "--proto", "=https", "--proto-redir", "=https",
                        "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
                        "--silent", "--show-error", "--output", tmp, url], check=True)
        if digest(tmp) != expected:
            raise ValueError(f"SHA-256 check failed for {output.name}")
        with tmp.open("rb") as source, output.open("xb") as dest:
            shutil.copyfileobj(source, dest, 1024 * 1024)


def hf(group, filename):
    return f"https://huggingface.co/{REPOS[group]}/{filename}"


def install_speaker(cache, dest, system, offline):
    name, extension, lib, expected = RUNTIMES[system]
    archive = cache / (name + extension)
    fetch(f"https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/{archive.name}",
          archive, expected, offline)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Copy only the checked files we use. Refuse to overwrite an existing installation.
    with tempfile.TemporaryDirectory(dir=dest.parent) as t:
        temp = Path(t)
        for rel, checksum in VOXLOCK.items():
            out = cache / "voxlock" / rel
            fetch(hf("speaker", rel), out, checksum, offline)
            shutil.copyfile(out, temp / ("VoxLock-LICENSE.txt" if rel == "LICENSE" else out.name))
        win = system == "win32"
        with (zipfile.ZipFile(archive) if win else tarfile.open(archive, "r:gz")) as src:
            for rel, filename in (("lib/" + lib, lib), ("LICENSE", "ORT-LICENSE.txt"),
                                  ("ThirdPartyNotices.txt", "ORT-ThirdPartyNotices.txt")):
                member = f"{name}/{rel}"
                reader = src.open(member) if win else src.extractfile(member)
                with reader, (temp / filename).open("xb") as f:
                    shutil.copyfileobj(reader, f)
        for item in temp.iterdir():
            old = dest / item.name
            if old.exists() and digest(old) != digest(item):
                raise ValueError(f"Refusing to replace {old}. Stop the server and move it aside first.")
        dest.mkdir(exist_ok=True)
        for item in temp.iterdir():
            if not (dest / item.name).exists():
                item.rename(dest / item.name)
    print("Verified speaker files in", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "build/audio-sources")
    parser.add_argument("--offline", action="store_true", help="Check cached inputs without downloading")
    parser.add_argument("--speaker", action="store_true", help="Only install optional VoxLock and ONNX Runtime")
    args = parser.parse_args()
    if args.speaker:
        if sys.platform not in RUNTIMES or platform.machine().lower() not in {"x86_64", "amd64"}:
            parser.error("Run --speaker on the Windows or Linux x86-64 inference host")
        install_speaker(args.cache, ROOT / "dist/media-tools/speaker", sys.platform, args.offline)
        return
    for rel, checksum in {**EXPECTED, "qwen/tokenizer.json": TOKENIZER}.items():
        group, filename = rel.split("/", 1)
        fetch(hf(group, filename), args.cache / rel, checksum, args.offline)
    print("Verified audio sources in", args.cache)


if __name__ == "__main__":
    main()
