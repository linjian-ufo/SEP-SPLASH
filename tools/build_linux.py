"""Build and test SEP-SPLASH on x86-64 Linux. Existing models.json is preserved."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from stage import ROOT, stage

TESTS = ["splash_video_test", "splash_ple_test",
         "check_tiles", "check_layer", "check_dense", "check_hc", "check_quant",
         "check_qsa", "check_iq", "check_gate", "check_fp8", "check_scan",
         "check_gqa", "check_route", "check_gdn", "check_head", "check_fold"]


def run(*cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="Use cached Cargo dependencies")
    parser.add_argument("--no-stage", action="store_true", help="Build and test without changing dist")
    parser.add_argument("--no-gpu-tests", action="store_true", help="Compile only the CUDA library on a build host without a GPU")
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("Build on x86-64 Linux. For Windows use tools/build.ps1.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDAToolkit_ROOT")
    nvcc = Path(home) / "bin" / "nvcc" if home else Path(shutil.which("nvcc") or "nvcc")
    if not nvcc.is_file():
        parser.error("Set CUDA_HOME or put the CUDA toolkit on PATH")
    nvcc = nvcc.resolve()
    toolkit = nvcc.parents[1]
    build = ROOT / "build" / "linux"
    flags = ["--release", "--locked", "--jobs", str(args.jobs)]
    if args.offline:
        flags.append("--offline")
    run("cargo", "test", *flags)
    run("cargo", "build", *flags)
    arch = ["-DCMAKE_CUDA_ARCHITECTURES:STRING=89"]
    run("cmake", "-S", "native", "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={toolkit}", *arch)
    tests = [] if args.no_gpu_tests else TESTS
    run("cmake", "--build", build, "--parallel", str(args.jobs), "--target", "splash_cuda", *tests)
    for test in tests:
        run(build / test)
    if tests:
        run(build / "check_layer", "packed")
    if not args.no_stage:
        stage("linux")
        run(ROOT / "dist" / "splash", "--version")


if __name__ == "__main__":
    main()
