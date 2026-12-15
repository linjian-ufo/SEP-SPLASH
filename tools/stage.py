"""Build a local runtime from the pinned sources. Preserve edits to dist/models.json."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1]
DIST=ROOT/'dist'
LICENSES=DIST/'licenses'
SDK=ROOT/'.cuda/v13.5'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(source,dest):
    if not source.is_file():raise FileNotFoundError(source)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.is_file() and digest(source)==digest(dest):return
    with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='splash-stage-',suffix='.tmp',delete=False) as f:
        name=Path(f.name)
        with source.open('rb') as src:shutil.copyfileobj(src,f)
    try:
        if digest(name)!=digest(source):raise RuntimeError('Incomplete copy')
        os.replace(name,dest)
    finally:
        if name.exists():name.unlink()
def rust():
    meta=json.loads(subprocess.check_output(['cargo','metadata','--locked','--offline',
            '--format-version','1','--filter-platform','x86_64-pc-windows-msvc'],cwd=ROOT))
    notices=['Rust crates (including build-time dependencies). See Cargo.lock for provenance.']
    for package in sorted(meta['packages'],key=lambda x:x['id']):
        if package['source'] is None:continue
        tag=package['name']+'-'+package['version']
        notices.append(f"{tag}    {package['license']}    {package.get('repository') or ''}")
        src=Path(package['manifest_path']).parent
        for path in src.iterdir():
            if path.is_file() and path.name.upper().startswith(('LICENSE','NOTICE','COPYING','COPYRIGHT')):
                copy(path,LICENSES/'rust'/tag/path.name)
    (LICENSES/'Rust.txt').write_text('\n'.join(notices)+'\n',encoding='utf-8')
def stage(build_name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',build_name):raise ValueError('Invalid build name')
    items={
        'splash.exe':ROOT/'target/release/splash.exe',
        'splash_cuda.dll':ROOT/'build'/build_name/'splash_cuda.dll',
        'cublasLt64_13.dll':SDK/'bin/x64/cublasLt64_13.dll',
    }
    # Keep only the module and its build manifest. Runtime loads the exact same cubin from
    # its embedded byte array and never depends on an editable external file.
    native=ROOT/'build'/build_name/'native89'
    manifest=json.loads((native/'ada89.json').read_bytes())
    code=(native/'ada89.cubin').read_bytes()
    if (manifest['sha256']!=hashlib.sha256(code).hexdigest() or manifest['arch']!='sm_89'
            or items['splash_cuda.dll'].read_bytes().count(code)!=1):
        raise RuntimeError('Mismatched embedded SM89 image')
    notices={
        'Splash-LICENSE.txt':ROOT/'LICENSE-Splash',
        'Splash-NOTICE.txt':ROOT/'NOTICE-Splash.txt',
        'Seppia-LICENSE.txt':ROOT/'vendor/seppia/LICENSE',
        'Seppia-THIRD_PARTY_NOTICES.txt':ROOT/'vendor/seppia/THIRD_PARTY_NOTICES.txt',
        'NVIDIA-cuBLAS.txt':SDK/'redist-notices/libcublas/LICENSE',
        'NVIDIA-cudart.txt':SDK/'redist-notices/cuda_cudart/LICENSE',
        'NVIDIA-CCCL.txt':SDK/'redist-notices/cccl/LICENSE',
        'NOTICE.md':ROOT/'NOTICE.md'
    }
    for p in [*items.values(),*notices.values()]:
        if not p.is_file():raise FileNotFoundError(p)
    DIST.mkdir(exist_ok=True)
    LICENSES.mkdir(exist_ok=True)
    for dest,src in notices.items():copy(src,LICENSES/dest)
    for filename in ['ada89.cubin','ada89.json']:copy(native/filename,DIST/'sm89'/filename)
    rust()
    for dest,src in reversed(list(items.items())):copy(src,DIST/dest)
    if not (DIST/'models.json').exists():copy(ROOT/'config/models.example.json',DIST/'models.json')
    elif digest(DIST/'models.json')!=digest(ROOT/'config/models.example.json'):
        print('Preserving custom dist/models.json')
    # User-installed local media dependencies stay in dist/media-tools.
    # Include their integrity hashes without packaging uploads or temp files.
    digests={p:digest(DIST/p) for p in items}
    media=DIST/'media-tools'
    if media.is_dir():
        for p in sorted(media.rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.exe','.dll','.bin'}:
                digests[p.relative_to(DIST).as_posix()]=digest(p)
    (DIST/'SHA256SUMS.txt').write_text(''.join(f'{v}  {f}\n' for f,v in digests.items()),encoding='utf-8')
    print('Runtime staged at',DIST)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name',default='cuda89-release',nargs='?')
    stage(ap.parse_args().name)
