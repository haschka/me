#!/usr/bin/env python3
# Parse a GGUF header from a (possibly truncated) prefix: metadata + tensor table.
import struct, sys, collections, re

T = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',
     12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',
     20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',
     29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4'}
# (block elems, block bytes)
BS = {'F32':(1,4),'F16':(1,2),'BF16':(1,2),'Q4_0':(32,18),'Q4_1':(32,20),'Q5_0':(32,22),'Q5_1':(32,24),
      'Q8_0':(32,34),'Q2_K':(256,84),'Q3_K':(256,110),'Q4_K':(256,144),'Q5_K':(256,176),'Q6_K':(256,210),
      'Q8_K':(256,292),'IQ2_XXS':(256,66),'IQ2_XS':(256,74),'IQ3_XXS':(256,98),'IQ1_S':(256,50),
      'IQ4_NL':(32,18),'IQ3_S':(256,110),'IQ2_S':(256,82),'IQ4_XS':(256,136),'IQ1_M':(256,56),
      'MXFP4':(32,17),'I32':(1,4),'I8':(1,1)}

class R:
    def __init__(s,b): s.b=b; s.o=0
    def u(s,f): v=struct.unpack_from('<'+f,s.b,s.o); s.o+=struct.calcsize('<'+f); return v[0]
    def str(s): n=s.u('Q'); v=s.b[s.o:s.o+n]; s.o+=n; return v.decode('utf-8','replace')
    def val(s,t):
        if t==8: return s.str()
        if t==9:
            et=s.u('I'); n=s.u('Q'); return [s.val(et) for _ in range(n)]
        return s.u({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])

def main(p, full=False):
    r=R(open(p,'rb').read())
    assert r.b[:4]==b'GGUF'; r.o=4
    ver=r.u('I'); nt=r.u('Q'); nkv=r.u('Q')
    kv={}
    for _ in range(nkv):
        k=r.str(); t=r.u('I'); kv[k]=r.val(t)
    tens=[]
    for _ in range(nt):
        n=r.str(); nd=r.u('I'); sh=[r.u('Q') for _ in range(nd)]; t=T.get(r.u('I'),'?'); off=r.u('Q')
        tens.append((n,sh,t,off))
    print(f'## {p}: v{ver} tensors={nt} kv={nkv} header_end={r.o}')
    for k,v in kv.items():
        if isinstance(v,list):
            if len(v)>64 and not full: v=f'[{len(v)} x {type(v[0]).__name__}] first={v[:4]!r}'
        elif isinstance(v,str) and len(v)>200 and not full: v=f'<str {len(v)} chars>'
        print(f'  {k} = {v}')
    groups=collections.OrderedDict(); tot=0; bytype=collections.Counter()
    for n,sh,t,off in tens:
        ne=1
        for d in sh: ne*=d
        be,bb=BS.get(t,(1,0)); sz=ne//be*bb; tot+=sz; bytype[t]+=sz
        key=re.sub(r'blk\.\d+\.','blk.N.',n)
        g=groups.setdefault((key,t,tuple(sh)),[0,0,[]]); g[0]+=1; g[1]+=sz
        m=re.match(r'blk\.(\d+)\.',n)
        if m: g[2].append(int(m.group(1)))
    print(f'  total {tot/2**30:.2f} GiB; by type: '+', '.join(f'{t} {s/2**30:.2f}' for t,s in bytype.most_common()))
    def rng(l):
        if not l: return ''
        l=sorted(set(l)); out=[]; a=b=l[0]
        for x in l[1:]:
            if x==b+1: b=x
            else: out.append(f'{a}-{b}' if a!=b else f'{a}'); a=b=x
        out.append(f'{a}-{b}' if a!=b else f'{a}'); return ','.join(out)
    for (key,t,sh),(c,sz,ls) in groups.items():
        print(f'  {c:3d} {key:45s} {t:8s} {"x".join(map(str,sh)):22s} {sz/2**20:10.1f} MiB  [{rng(ls)}]')

if __name__=='__main__':
    main(sys.argv[1], '--full' in sys.argv)
