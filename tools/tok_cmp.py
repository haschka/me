#!/usr/bin/env python3
"""The engine's tokenizer against llama.cpp's, case by case.

    python3 tools/tok_cmp.py MODEL [LLAMA_TOKENIZE]

Control tokens are never spelled in this file (AGENTS.md §3): the case that checks they
are matched literally reads their text out of the GGUF at run time.
"""
import os, struct, subprocess, sys, tempfile

def gguf_tokens(path):
    with open(path, 'rb') as f:
        b = f.read(64 << 20)
    o = 8
    nt, nkv = struct.unpack_from('<QQ', b, o); o += 16
    def rs():
        nonlocal o
        n, = struct.unpack_from('<Q', b, o); o += 8
        s = b[o:o+n]; o += n; return s
    def rv(t):
        nonlocal o
        if t == 8: return rs()
        if t == 9:
            et, n = struct.unpack_from('<IQ', b, o); o += 12
            return [rv(et) for _ in range(n)]
        fmt = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t]
        v, = struct.unpack_from('<'+fmt, b, o); o += struct.calcsize(fmt); return v
    kv = {}
    for _ in range(nkv):
        k = rs().decode(); t, = struct.unpack_from('<I', b, o); o += 4
        kv[k] = rv(t)
        if k == 'tokenizer.ggml.token_type': break
    return kv['tokenizer.ggml.tokens'], kv['tokenizer.ggml.token_type']

CASES = [
    "Hello world", "hello  world", " leading space", "trailing space ", "two\n\nnewlines\n",
    "HTTPServer and getHTTPResponseCode and iPhone and McDonald's", "ALLCAPS WORDS here",
    "Numbers: 1 12 123 1234 12345 123456 1234567 3.14159 2026-12-21 +43 1 58801",
    "I'm can't won't they're we've she'll he'd It's", "x = foo(bar[0], {'a': 1}) // comment\n\tindent\r\nend",
    "Ünïcödé façade naïve Straße Ελληνικά Русский текст",
    "日本語のテキストと中文混合，还有标点。", "한국어 텍스트입니다", "emoji 😀👍🏽 👨‍👩‍👧 done",
    "combining: é à ñ", "tabs\tand   spaces    \n   indented\n",
    "path/to/file.txt and http://example.com/a?b=c", "​zero width　space",
    "...!!!???---***", "  \n  \n", "The capital of Austria is Vienna.",
    "def f(x):\n    return x**2  # square\n\n\nprint(f(3))\n", "मराठी हिन्दी বাংলা தமிழ்",
    "mixedCASE_snake_case kebab-case CamelCase", "a" * 300, "١٢٣ ٤٥٦ arabic digits",
]

def main():
    model = sys.argv[1]
    lt = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser('~/llama.cpp/build/bin/llama-tokenize')
    toks, types = gguf_tokens(model)
    ctl = [toks[i].decode('utf-8', 'replace') for i in range(len(toks)) if types[i] == 3][:6]
    cases = CASES + ["%sinside%s text %s" % (ctl[3], ctl[4], ctl[1])]
    me = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin', 'me-tok')
    with tempfile.NamedTemporaryFile('wb', delete=False) as f:
        f.write('\x1e'.join(cases).encode())
        path = f.name
    got = subprocess.run([me, model, path], capture_output=True, text=True, check=True).stdout.split('\n')
    fails = 0
    for i, c in enumerate(cases):
        r = subprocess.run([lt, '-m', model, '-p', c, '--ids', '--no-bos', '--log-disable'],
                           capture_output=True, text=True)
        want = r.stdout.strip().splitlines()[-1].strip('[]').replace(',', ' ').split()
        mine = got[i].split()
        ok = want == mine
        fails += not ok
        print('%-4s %s' % ('ok' if ok else 'FAIL', repr(c[:60])))
        if not ok:
            print('   llama:', ' '.join(want)); print('   me:   ', ' '.join(mine))
    os.unlink(path)
    print('%s (%d of %d differ)' % ('PASS' if not fails else 'FAIL', fails, len(cases)))
    sys.exit(1 if fails else 0)

main()
