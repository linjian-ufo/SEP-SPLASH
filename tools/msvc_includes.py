"""Work around CMake double-decoding localized MSVC include output on Windows."""
from pathlib import Path
import re, subprocess, sys

def main(build):
    rules=build/'CMakeFiles/rules.ninja'
    h=build/'splash_probe.h'
    src=build/'splash_probe.cpp'
    h.write_text('// Probe\n',encoding='ascii')
    src.write_text('#include "splash_probe.h"\n',encoding='ascii')
    # Byte-for-byte detection matters. cl.exe can speak UTF-8 even with a GBK ACP.
    out=subprocess.check_output(['cl.exe','/nologo','/utf-8','/showIncludes','/EP',str(src)],stderr=subprocess.STDOUT)
    line=next(s for s in out.splitlines() if b'splash_probe.h' in s)
    prefix=line[:line.index(b':\\')-1].rstrip()+b' '
    if b':' not in prefix or len(prefix)>160:
        raise ValueError('Cannot detect localized /showIncludes prefix')
    raw=rules.read_bytes()
    fixed,n=re.subn(rb'(?m)^msvc_deps_prefix =[^\r\n]*',lambda _:b'msvc_deps_prefix = '+prefix,raw)
    if not n:
        if prefix!=b'Note: including file: ':raise ValueError('Ninja rules file has no include prefix')
    elif fixed!=raw:
        rules.write_bytes(fixed)
        print('Restored MSVC dependency tracking for the local Windows locale.')
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
