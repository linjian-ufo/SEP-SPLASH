"""Assemble an isolated Windows CUDA SDK from NVIDIA's versioned, hashed archives."""
import argparse, concurrent.futures, hashlib, json, pathlib, shutil, subprocess, zipfile
ROOT = pathlib.Path(__file__).resolve().parents[1] / '.cuda'
ROOT.mkdir(exist_ok=True)
SDK = ROOT / 'v13.5'
BASE = 'https://developer.download.nvidia.com/compute/cuda/redist/'
def download(path, dest):
    subprocess.run(['curl.exe','--proto','=https','--proto-redir','=https','-fLsS','--retry','4','--retry-all-errors','--connect-timeout','20','--speed-limit','4096','--speed-time','60','-C','-',BASE+path,'-o',str(dest)],check=True)
def fetch(name):
    obj=manifest[name]['windows-x86_64']
    file=ROOT/pathlib.Path(obj['relative_path']).name
    if not file.exists() or file.stat().st_size!=int(obj['size']):
        download(obj['relative_path'],file)
    with file.open('rb') as src:
        if hashlib.file_digest(src,'sha256').hexdigest()!=obj['sha256']:
            raise RuntimeError('SHA256 mismatch: '+str(file))
    print(name, 'SHA256 OK',flush=True)
    with zipfile.ZipFile(file) as pkg:
        for member in pkg.infolist():
            path=pathlib.PurePosixPath(member.filename)
            if member.is_dir() or len(path.parts)<2: continue
            rel=pathlib.Path(*path.parts[1:])
            if len(rel.parts)==1:
                rel=pathlib.Path('redist-notices')/name/rel
            dest=SDK/rel
            if not dest.resolve().is_relative_to(SDK.resolve()): raise ValueError(path)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with pkg.open(member) as src, dest.open('wb') as out:
                shutil.copyfileobj(src,out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--inspection',action='store_true',help='Only fetch optional CUDA binary analysis and profiling components')
    ap.add_argument('--sanitizer',action='store_true',help='Fetch the optional NVIDIA Compute Sanitizer under build')
    opts=ap.parse_args()
    path=ROOT/'redistrib_13.5.1.json'
    if not path.exists(): download(path.name,path)
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!='81f1329f2a63653bbc90ca8c4bdbb818490faa2f44073e48085fb72fe8bff443':
        raise RuntimeError('Unexpected NVIDIA 13.5.1 manifest. Check download before updating the pin.')
    manifest=json.loads(blob)
    if opts.sanitizer:
        ROOT=ROOT.parent/'build/sanitize-kit'
        ROOT.mkdir(parents=True,exist_ok=True)
        SDK=ROOT/'v13.5'
        fetch('cuda_sanitizer_api')
        print(SDK)
        raise SystemExit(0)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        components=('cuda_cuobjdump cuda_nvdisasm cuda_cupti' if opts.inspection else
                    'cuda_nvdisasm cuda_nvcc cuda_cudart cccl cuda_crt libnvvm libcublas cuda_nvml_dev cuda_nvtx cuda_profiler_api')
        list(pool.map(fetch,components.split()))
    print(SDK)
