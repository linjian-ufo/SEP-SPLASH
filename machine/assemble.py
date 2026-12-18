"""Emit and verify the SM89 SASS fragments in our own CUDA scheduling shell.

Only the named, project-built functions are accepted. The input uses
IMAD allocation slots with an invalid arithmetic meaning for this operator.
NEVER load the intermediate file. A single wrong or missing binding is fatal.
The CUDA driver receives only the final, audited native cubin.
"""
from pathlib import Path
import argparse,collections,hashlib,json,os,re,struct,subprocess,sys

MACHINE=Path(__file__).resolve().parent
ROOT=MACHINE.parent
BIN=ROOT/'.cuda/v13.5/bin'
NVCC=BIN/'nvcc.exe'
DISASM=BIN/'nvdisasm.exe'
HEADER=struct.Struct('<16sHHIQQQIHHHHHH')
SECTION=struct.Struct('<IIQQQQIIQQ')
INSN=struct.Struct('<QQ')
EXPECTED={'ada89_moe_down':64,'ada89_moe_down_tree':64,'ada89_moe_up':64,
          'ada89_validate':64,'ada89_pack_up':0,'ada89_pack_down':0}
DOTS={'ada89_s8tc_'+str(k):4 for k in (512,1024,2048,4096)}
DOTS.update(ada89_hc_reduce=12,ada89_shared_gate=6,ada89_s8tc_2048=8)
EXPECTED.update(ada89_iq4_up=0,ada89_e4m3_test=2,ada89_e4m3_gate=160,ada89_e4m3_output=40)
DOTS.update(ada89_vocab_upper=4,ada89_vocab_seed=4,ada89_vocab_finish=4)
EXPECTED.update(ada89_scale_mix=0,ada89_vocab_pack=0,ada89_vocab_begin=0,ada89_vocab_compact=0)
EXPECTED.update(DOTS)
EXPECTED.update({f'ada89_route_{m}':16 for m in (4,6,8)})
EXPECTED.update(ada89_qsa_small=0,ada89_qsa_tensor=16,ada89_qsa_scan=32,ada89_attn_fp8=32)
EXPECTED.update({f'ada89_prefill_{d}_{m}':32 for d in ('up','down') for m in (32,128)})
CACHED={k for k in EXPECTED if k.startswith(('ada89_moe_','ada89_prefill_')) or k=='ada89_validate'}
for k in CACHED:EXPECTED[k]+=4
TAG0=0x6eab1001
def check(v,why):
    if not v:raise ValueError(why)

def sha(b):return hashlib.sha256(b).hexdigest()

def code_sections(image):
    ident,typ,arch,ver,_,_,offset,flags,_,_,_,size,n,strings=HEADER.unpack_from(image)
    check(ident[:7]==b'\x7fELF\x02\x01\x01' and (typ,arch,ver)==(2,190,1),'not a CUDA ELF64 executable')
    check((flags>>8)&255==89,'expected an Ada SM89 image')
    check(size==SECTION.size and offset+n*size<=len(image) and strings<n,'invalid section directory')
    headers=[SECTION.unpack_from(image,offset+i*size) for i in range(n)]
    loc,length=headers[strings][4:6]
    table=image[loc:loc+length]
    sections={}
    for s in headers:
        if s[1]!=1 or not (s[2]&4):continue
        name=table[s[0]:table.index(0,s[0])].decode()
        check(name.startswith('.text.ada89_'),'unexpected code section '+name)
        name=name[6:]
        start,length=s[4:6]
        check(name not in sections and start+length<=len(image) and start%16==length%16==0,'invalid text layout')
        sections[name]=(start,length)
    check(set(sections)==set(EXPECTED),'different kernel set from the checked shell')
    return sections

def rules():
    ops={}
    for s in (MACHINE/'convert.sass').read_text('utf8').splitlines():
        s=s.partition('//')[0].strip()
        if not s:continue
        t=re.fullmatch(r'BYTE([0-3])\s+PRMT D, Q, (0x[0-9a-f]{4}), B',s)
        check(t,'unsupported SM89 instruction: '+s)
        index=int(t[1])
        sel=int(t[2],0)
        check(index not in ops and sel==(0x7604|(index<<4)),'invalid selector')
        ops[index]=sel
    check(len(ops)==4,'missing byte lane')
    return ops

def prmt89(dst,src,selector,base,control,predicate=7):
    # SM89 PRMT Rd, Ra, imm16, Rc. The three read/write positions match
    # the IMAD-immediate allocation slots. No carry or predication side effects.
    check(0<=dst<255 and 0<=src<255 and 0<=base<255,'invalid register binding')
    check(predicate==7 and 0<=selector<65536,'unexpected predication/selector')
    check(not (control&((1<<41)-1)),'unexpected low control bits')
    lo=0x816 | (predicate<<12) | (dst<<16) | (src<<24) | (selector<<32)
    hi=base|control
    return lo,hi

def disassemble(path):
    listing=subprocess.check_output([str(DISASM),'-hex','-c',str(path)]).decode()
    check('.target\tsm_89' in listing,'wrong architecture in NVIDIA disassembly')
    parsed={}
    current=None
    for line in listing.splitlines():
        m=re.search(r'\.section\s+\.text\.(ada89_\w+),',line)
        if m:current=m[1]
        m=re.search(r'/\*([0-9a-fA-F]+)\*/\s+([^;]+?)\s*;',line)
        if current and m:parsed[current,int(m[1],16)]=m[2].replace('.reuse','')
    return listing,parsed

def latency(image,parsed,name,start,off,d,ctl):
    # Tighten only the fixed latency hazard from PRMT to the first read.
    # The SM89 IMAD allocation slot by itself can leave too short a gap.
    # Scan backward during assembly so subsequent stalls are already final.
    # On control-flow, unrecognized wide operations or missing disassembly
    # fall back to a full stall on the emitter. Never relax existing stalls.
    minimum=8
    old=(ctl>>41)&15
    delta=0
    for j in range(off+16,off+16*(minimum+1),16):
        op=parsed.get((name,j),'')
        if not op or re.search(r'\b(BRA|BSYNC|BRX|CALL|EXIT|RET|JMP|BREAK|BSSY|WARPSYNC)\b',op):break
        if re.search(r'\bR%d\b'%d,op):break
        if re.search(r'\b(HMMA|IMMA|DMMA|MMA|D[A-Z]+)\b|[.](64|128)\b',op):break
        ctrl=INSN.unpack_from(image,start+j)[1]
        delta+=(ctrl>>41)&15
        if old+delta>=minimum:break
    new=max(old,minimum-delta)
    check(old<=new<=15,'invalid issue gap')
    return (ctl&~(15<<41))|(new<<41)

def immadot89(dst,a,b,control):
    # SM89 signed integer tensor instruction with zero accumulator.
    check(0<=dst<=248 and 0<=a<=248 and 0<=b<=252,'invalid IMMA register')
    check(dst%4==a%4==b%2==0 and not (control&((1<<41)-1)),'bad tensor tuple alignment')
    lo=0x7237|(dst<<16)|(a<<24)|(b<<32)
    hi=control | 0x405cff
    return lo,hi

def assemble_dot(final,parsed,name,start,length):
    rules=[x.strip() for x in (MACHINE/'dot.sass').read_text('utf8').splitlines()
           if x.strip() and not x.strip().startswith('//')]
    check(len(rules)==1 and rules[0].split()==['DOT32','IMMA.16832.S8.S8','ACC,','A.ROW,','B.COL,','RZ'],
          'unexpected dot product definition')
    out=[]
    for off in range(0,length,16):
        op=parsed.get((name,off),'')
        lo,hi=INSN.unpack_from(final,start+off)
        if 'IMMA' not in op and lo&0xfff!=0x237:continue
        m=re.fullmatch(r'IMMA\.16832\.U8\.U8 R(\d+), R(\d+)\.ROW, R(\d+)\.COL, RZ',op)
        check(m,'ambiguous IMMA')
        d,a,b=map(int,m.groups())
        check(lo==0x7237|(d<<16)|(a<<24)|(b<<32) and hi&((1<<41)-1)==0x400cff,
              'unexpected IMMA slot encoding')
        lo,hi=immadot89(d,a,b,hi&0xfffffe0000000000)
        INSN.pack_into(final,start+off,lo,hi)
        text=f'IMMA.16832.S8.S8 R{d}, R{a}.ROW, R{b}.COL, RZ'
        out.append(dict(kernel=name,offset=off,slot='dot32',sass=text,lo=f'{lo:016x}',hi=f'{hi:016x}'))
    check(len(out)==DOTS[name],f'unresolved dot slots for {name}, got {len(out)}')
    return out

def assemble_e4m3(final,parsed,name,start,length):
    rules=[s.partition('//')[0].strip() for s in (MACHINE/'e4m3.sass').read_text('utf8').splitlines()]
    rules=[s.split() for s in rules if s]
    check(len(rules)==3 and rules[2]==['PRODUCT16','HMMA.16816.F32.BF16','D,','A,','B,','ACC'],
          'expected E4M3 tensor product')
    tags={0x3120:('EXPAND01',0x9180),0x2031:('EXPAND23',0xb3a2)}
    for rule,(label,sel) in zip(rules,tags.values()):
        check(rule==[label,'PRMT','D,','Q,',f'0x{sel:04x},','RZ'],'wrong E4M3 expansion')
    out=[]
    counts=collections.Counter()
    for off in range(0,length,16):
        lo,hi=INSN.unpack_from(final,start+off)
        if lo&0xfff!=0x816 or (lo>>32) not in tags:continue
        d,x=(lo>>16)&255,(lo>>24)&255
        code=lo>>32
        check(d<255 and x<255 and lo&0xffff==0x7816 and hi&((1<<41)-1)==255,
              'invalid PRMT slot')
        check(parsed.get((name,off))==f'PRMT R{d}, R{x}, 0x{code:04x}, RZ','invalid byte registers')
        kind,sel=tags[code]
        # Both the placeholder and the final instruction run on the same
        # PRMT unit and have the same register dependencies, including RZ.
        low=0x7816|(d<<16)|(x<<24)|(sel<<32)
        high=(hi&0xfffffe0000000000)|255
        INSN.pack_into(final,start+off,low,high)
        counts[kind]+=1
        op=f'PRMT R{d}, R{x}, 0x{sel:04x}, RZ'
        out.append(dict(kernel=name,offset=off,slot=kind,sass=op,lo=f'{low:016x}',hi=f'{high:016x}'))
    n={'ada89_e4m3_test':0,'ada89_e4m3_gate':32,'ada89_e4m3_output':8}[name]
    check(counts['EXPAND01']==counts['EXPAND23']==(n*2 if n else 1),'wrong E4M3 slot counts')
    out.extend(assemble_hmma(final,parsed,name,start,length,n,'product16'))
    check(len(out)==EXPECTED[name],'incomplete E4M3 module')
    return out

def assemble_query(final,parsed,name,start,length):
    rules=[x.strip() for x in (MACHINE/'query.sass').read_text('utf8').splitlines()
           if x.strip() and not x.strip().startswith('//')]
    check(len(rules)==1 and rules[0].split()==['SCORE16','HMMA.16816.F32.BF16','D,','Q,','K,','ACC'],
          'unexpected query instruction')
    return assemble_hmma(final,parsed,name,start,length,EXPECTED[name],'score16')

def assemble_hmma(final,parsed,name,start,length,n,label):
    out=[]
    for off in range(0,length,16):
        op=parsed.get((name,off),'')
        lo,hi=INSN.unpack_from(final,start+off)
        if 'HMMA' not in op and lo&0xfff!=0x23c:continue
        m=re.fullmatch(r'HMMA\.16816\.F32 R(\d+), R(\d+), R(\d+), R(\d+|Z)',op)
        check(m,'ambiguous HMMA')
        d,q,k=map(int,m.groups()[:3])
        acc=255 if m[4]=='Z' else int(m[4])
        check(d%4==q%4==k%2==0 and max(d,q)<=248 and k<=252 and
              (acc==255 or acc<=248 and acc%4==0),'misaligned HMMA register tuple')
        check(lo==0x723c|(d<<16)|(q<<24)|(k<<32) and hi&((1<<41)-1)==0x1800|acc,
              'unexpected HMMA slot encoding')
        low=0x723c|(d<<16)|(q<<24)|(k<<32)
        high=hi&0xfffffe0000000000 | 0x41800 | acc
        INSN.pack_into(final,start+off,low,high)
        text=f'HMMA.16816.F32.BF16 R{d}, R{q}, R{k}, R{m[4]}'
        out.append(dict(kernel=name,offset=off,slot=label,sass=text,lo=f'{low:016x}',hi=f'{high:016x}'))
    check(len(out)==n,f'expected {n} HMMA sites for {name}, got {len(out)}')
    return out

def assemble_rank(final,parsed,name,start,length):
    rules=[x.strip() for x in (MACHINE/'route.sass').read_text('utf8').splitlines()
           if x.strip() and not x.strip().startswith('//')]
    check(len(rules)==1 and rules[0].split()==['MAX32','REDUX.MAX','U,','R'],
          'unexpected integer reduction')
    out=[]
    for off in range(0,length,16):
        op=parsed.get((name,off),'')
        lo,hi=INSN.unpack_from(final,start+off)
        if 'REDUX' not in op and lo&0xfff!=0x3c4:continue
        match=re.fullmatch(r'REDUX\.MIN UR(\d+), R(\d+)',op)
        check(match,'ambiguous warp reduction')
        d,x=map(int,match.groups())
        check(0<=d<63 and 0<=x<255,'invalid reduction registers')
        check(lo==0x73c4|(d<<16)|(x<<24) and hi&((1<<41)-1)==0x10000,
              'unexpected REDUX slot encoding')
        lo=0x73c4|(d<<16)|(x<<24)
        hi=(hi&0xfffffe0000000000)|0x14000
        INSN.pack_into(final,start+off,lo,hi)
        out.append(dict(kernel=name,offset=off,slot='max32',sass=f'REDUX.MAX UR{d}, R{x}',
                        lo=f'{lo:016x}',hi=f'{hi:016x}'))
    check(len(out)==EXPECTED[name],f'unresolved REDUX slots for {name}, got {len(out)}')
    return out

# Encode the two weight reads separately from the arithmetic rules. Validate
# the *entire* allocation word and both address operands. Keep the original
# descriptor selector and scheduler bits. Refuse every unexpected binding.
def cache_ops(final,parsed,name,start,length):
    src=(MACHINE/'stream.sass').read_text('utf8').splitlines()
    rules=[s.split() for s in src if s.strip() and not s.lstrip().startswith('//')]
    check(rules==[['STREAM','LDG.E.NA.128.CONSTANT','D,','[BASE.64+IMM]'],
                  ['STAGE','LDGSTS.E.BYPASS.LTC128B.128','[SM+OFF],','[BASE.64+IMM]']],
          'unsupported cache policy')
    staged=name.startswith('ada89_prefill_')
    origin='LDGSTS.E.BYPASS.LTC64B.128' if staged else 'LDG.E.EL.128.CONSTANT'
    offsets=[]
    result=[]
    for off in range(0,length,16):
        text=parsed.get((name,off),'')
        if not text.startswith(origin+' '):continue
        operands=text[len(origin)+1:]
        at=start+off
        lo,hi=INSN.unpack_from(final,at)
        control=hi & 0xfffffe0000000000
        addr=r'\[R(\d+)\.64(?:\+(0x[0-9a-f]+))?\]'
        if staged:
            match=re.fullmatch(r'\[R(\d+)\+(0x[0-9a-f]+)\], '+addr,operands)
            check(match,'invalid asynchronous address')
            sm,disp,g,delta=int(match[1]),int(match[2],0),int(match[3]),int(match[4] or '0',0)
            base=0x8000 if name.endswith('_128') else 0x2000
            check(disp in (base,base+4096) and sm<255,'unrecognized shared buffer')
            low=0x7fae | (sm<<16) | (g<<24) | (delta<<32) | (disp<<44)
            check((lo,hi)==(low,control|0x0b901cc8),'unsupported asynchronous allocation word')
            high=control|0x0b901d48
        else:
            match=re.fullmatch(r'R(\d+), '+addr,operands)
            check(match,'invalid register load')
            dst,g,delta=int(match[1]),int(match[2]),int(match[3] or '0',0)
            selector={'ada89_validate':4,'ada89_moe_up':6,'ada89_moe_down':8,'ada89_moe_down_tree':8}[name]
            check(dst%4==0 and dst<=248,'bad vector destination')
            low=0x7981 | (dst<<16) | (g<<24) | (selector<<32) | (delta<<40)
            check((lo,hi)==(low,control|0x0c2e9d00),'unsupported vector allocation word')
            high=control|0x0c5e9d00
        check(g<=252 and g%2==0 and delta in (0,0x100,0x400),'out-of-range packed row')
        offsets.append(delta)
        INSN.pack_into(final,at,low,high)
        kind,op=rules[int(staged)][:2]
        result.append(dict(kernel=name,offset=off,slot=kind.lower(),sass=op+' '+operands,
                           lo=f'{low:016x}',hi=f'{high:016x}'))
    second=0x400 if '_up' in name else 0x100
    needed=[0,0,0x100,0x400] if name=='ada89_validate' else [0,0,second,second]
    check(sorted(offsets)==needed,'mismatched cache targets for '+name)
    return result


def assemble(shell,parsed):
    final=bytearray(shell)
    sections=code_sections(shell)
    ops=rules()
    fragments=[]
    slots=collections.Counter()
    for name,(start,length) in sections.items():
        if name.startswith('ada89_route_'):
            fragments.extend(assemble_rank(final,parsed,name,start,length))
            continue
        if name.startswith('ada89_e4m3_'):
            fragments.extend(assemble_e4m3(final,parsed,name,start,length))
            continue
        if name=='ada89_attn_fp8':
            rule=[x.strip() for x in (MACHINE/'attention.sass').read_text('utf8').splitlines()
                  if x.strip() and not x.strip().startswith('//')]
            check(len(rule)==1 and rule[0].split()==['ATTEND16','HMMA.16816.F32.BF16','D,','KV,','QP,','ACC'],
                  'unexpected attention instruction')
            fragments.extend(assemble_hmma(final,parsed,name,start,length,EXPECTED[name],'attend16'))
            continue
        if name in ('ada89_qsa_tensor','ada89_qsa_scan'):
            fragments.extend(assemble_query(final,parsed,name,start,length))
            continue
        if name in DOTS:
            fragments.extend(assemble_dot(final,parsed,name,start,length))
            continue
        counts=collections.Counter()
        for off in range(length-16,-1,-16):
            low,high=INSN.unpack_from(shell,start+off)
            key=(low>>32)-TAG0
            if key not in ops:continue
            check(low&0xffff==0x7824 and high&0x1ffffffff00==0x078e0200,'different scheduling slot '+name)
            d,x,b=(low>>16)&255,(low>>24)&255,high&255
            ctl=high&0xfffffe0000000000
            ctl=latency(final,parsed,name,start,off,d,ctl)
            lo,hi=prmt89(d,x,ops[key],b,ctl)
            INSN.pack_into(final,start+off,lo,hi)
            text=f'PRMT R{d}, R{x}, 0x{ops[key]:04x}, R{b}'
            fragments.append(dict(kernel=name,offset=off,slot=key,sass=text,lo=f'{lo:016x}',hi=f'{hi:016x}'))
            counts[key]+=1
            slots[name]+=1
        extra=cache_ops(final,parsed,name,start,length) if name in CACHED else []
        fragments.extend(extra)
        check(slots[name]+len(extra)==EXPECTED[name] and all(counts[i]*4==slots[name] for i in ops),
              f'unresolved machine bindings for {name}: {counts}')
    check(fragments,'empty assembly')
    return bytes(final),sorted(fragments,key=lambda f:(f['kernel'],f['offset']))

def audit(out,fragments):
    # Require the independent NVIDIA disassembler to decode every inserted
    # instruction exactly, including the two source registers and destination.
    listing,parsed=disassemble(out)
    check('0x6eab100' not in listing and 'IMMA.16832.U8.U8' not in listing,'unresolved slot')
    for f in fragments:
        op=parsed.get((f['kernel'],f['offset']))
        check(op==f['sass'],f"Verification failed in {f['kernel']} at offset {f['offset']}")
    check('HMMA.16816.F32.BF16' in listing,'missing BF16 tensor operations')

def build(where):
    where=where.resolve()
    check(where.is_relative_to(ROOT/'build'),'assembly output must be local to build/')
    where.mkdir(exist_ok=True,parents=True)
    shell=where/'ada89.alloc.cubin'
    code=where/'ada89.cubin'
    command=[str(NVCC),'--cubin','-std=c++20','-O3','-arch=sm_89',
        *(['-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj'] if os.name=='nt' else []),
        '-Ivendor/seppia/src','-Ivendor/seppia/include','-Xptxas=-v',
        str(MACHINE/'tiles.cu'),'-o',str(shell)]
    ver=subprocess.check_output([str(NVCC),'--version']).decode().splitlines()
    check(any('V13.5.79' in l for l in ver),'unexpected NVCC, revalidate the SM89 encodings')
    result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (where/'nvcc.log').write_bytes(result.stdout)
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        raise SystemExit(result.returncode)
    original=shell.read_bytes()
    _,parsed=disassemble(shell)
    data,fragments=assemble(original,parsed)
    code.write_bytes(data)
    audit(code,fragments)
    meta=dict(arch='sm_89',nvcc=ver[-2:],input=sha(original),sha256=sha(data),size=len(data),
           counts=dict(collections.Counter(f['kernel'] for f in fragments)),slots=len(fragments),
           source={s:sha((MACHINE/s).read_bytes()) for s in ['assemble.py','tiles.cu','convert.sass','stream.sass','dense.cuh','dot.sass','prefill.cuh','hc.cuh','qsa.cuh','scan.cuh','attention.cuh','attention.sass','query.sass','gate.cuh','iq4.cuh','e4m3.cuh','e4m3.sass','route.cuh','route.sass','bounds.cuh','bounds.hpp','fold.cuh']})
    text='\n'.join('    '+','.join(f'0x{x:02x}' for x in data[i:i+24])+',' for i in range(0,len(data),24))
    inc='// Generated by machine/assemble.py. Never edit.\n'
    inc+=f'constexpr const char* kImageSHA256="{meta["sha256"]}";\nconstexpr unsigned kAssembledSites={len(fragments)};\n'
    inc+='alignas(16) constexpr unsigned char kImage[]={\n'+text+'\n};\n'
    (where/'ada89.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (where/'ada89_blob.inc').write_text(inc,encoding='ascii')
    print('SM89:',len(fragments),'native instruction sites verified,',len(data),'bytes',sha(data))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--nvcc', type=Path, default=NVCC)
    args=ap.parse_args()
    NVCC=args.nvcc.resolve(strict=True)
    DISASM=NVCC.with_name('nvdisasm.exe' if os.name=='nt' else 'nvdisasm')
    build(args.out)
