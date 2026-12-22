#!/usr/bin/env python3
"""Hold src/chat.c's renderer against the checkpoint's own Jinja chat template.

Every case below is rendered twice - by the template, read out of the GGUF at run time
(so no control-token text lives in this file), under the settings transformers renders
chat templates with, and by bin/render_dump - and the two prompts must be the same
bytes. A mismatch prints where they part.

    python3 tools/check_template.py <volume1.gguf> [bin/render_dump]
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import jinja2
from jinja2.ext import Extension
from jinja2 import nodes


def gguf_str(path, key):
    """One string value out of a GGUF header."""
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    o = 4 + 4
    nt, nkv = struct.unpack_from("<QQ", buf, o)
    o += 16

    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]
        return buf[o + 8:o + 8 + n].decode("utf-8"), o + 8 + n

    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t, o):
        if t == 8:
            return rstr(o)[1]
        if t == 9:
            et, n = struct.unpack_from("<IQ", buf, o)
            o += 12
            if et == 8:
                for _ in range(n):
                    o = rstr(o)[1]
                return o
            return o + size[et] * n
        return o + size[t]

    for _ in range(nkv):
        k, o = rstr(o)
        t = struct.unpack_from("<I", buf, o)[0]
        o += 4
        if k == key and t == 8:
            return rstr(o)[0]
        o = skip(t, o)
    raise KeyError(key)


def gguf_tokens(path):
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    o = 8
    nt, nkv = struct.unpack_from("<QQ", buf, o)
    o += 16
    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]
        return buf[o + 8:o + 8 + n].decode("utf-8"), o + 8 + n
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nkv):
        k, o = rstr(o)
        t = struct.unpack_from("<I", buf, o)[0]
        o += 4
        if t == 9:
            et, n = struct.unpack_from("<IQ", buf, o)
            o += 12
            if k == "tokenizer.ggml.tokens":
                out = []
                for _ in range(64):
                    s, o = rstr(o)
                    out.append(s)
                return out
            if et == 8:
                for _ in range(n):
                    o = rstr(o)[1]
            else:
                o += size[et] * n
        elif t == 8:
            o = rstr(o)[1]
        else:
            o += size[t]
    raise KeyError("tokenizer.ggml.tokens")


class Generation(Extension):
    """transformers' {% generation %} block: it only marks assistant tokens, so for a
    prompt it renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys)


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from disk.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "absolute path"},
            "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}},
    {"name": "grep", "description": "Search.", "parameters": {"type": "object"}},
]

IMG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to read"},
                    "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command. Unicode: éè — ok",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "number", "default": 1.5}}}}},
    {"type": "function", "function": {"name": "noargs"}},
]
CASES = {
    "plain": {"messages": [{"role": "user", "content": "What is the capital of Austria?"}]},
    "system": {"messages": [{"role": "system", "content": "You are terse."},
                            {"role": "user", "content": "Hi"}]},
    "effort-low": {"reasoning_effort": "low", "messages": [{"role": "user", "content": "2+2?"}]},
    "effort-max": {"reasoning_effort": "max", "messages": [{"role": "user", "content": "Prove it."}]},
    "multi-turn": {"messages": [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help?   "},
        {"role": "user", "content": "Tell me a joke"},
        {"role": "assistant", "reasoning_content": "A pun works.", "content": "Why did the chicken ...  "},
        {"role": "user", "content": "Another"}]},
    "consecutive-users": {"messages": [
        {"role": "user", "content": "first"}, {"role": "user", "content": "second"},
        {"role": "user", "content": [{"type": "text", "text": "third a"}, {"type": "text", "text": "third b"}]}]},
    "system-mid": {"messages": [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
        {"role": "system", "content": "new rule"}, {"role": "user", "content": "c"}]},
    "tools": {"tools": TOOLS, "messages": [{"role": "user", "content": "List the files."}]},
    "tool-round": {"tools": TOOLS, "messages": [
        {"role": "user", "content": "Read a.txt and b.txt"},
        {"role": "assistant", "content": "", "reasoning_content": "I need both files.",
         "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"b.txt\", \"limit\": 10}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "B contents"},
        {"role": "tool", "tool_call_id": "c1", "content": "A contents\nline 2"},
        {"role": "assistant", "content": "Both read.  "},
        {"role": "user", "content": "Thanks"}]},
    "tool-args-object": {"tools": TOOLS, "messages": [
        {"role": "user", "content": "run ls"},
        {"role": "assistant", "content": "Running it.", "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "bash", "arguments": {"cmd": "ls -la", "timeout": 2}}},
            {"id": "y", "type": "function", "function": {"name": "noargs", "arguments": ""}}]},
        {"role": "tool", "tool_call_id": "x", "content": [{"type": "text", "text": "file1\nfile2"}]},
        {"role": "tool", "tool_call_id": "zzz", "content": "orphan"},
        {"role": "tool", "tool_call_id": "y", "content": "done"}]},
    "tool-pending": {"tools": TOOLS, "messages": [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "tool_calls": [
            {"id": "q", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"pwd\"}"}}]},
        {"role": "tool", "tool_call_id": "q", "content": "/home"}]},
    "json-schema": {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema":
        {"type": "object", "properties": {"a": {"type": "number"}}, "required": ["a"]}}},
        "messages": [{"role": "user", "content": "give a"}]},
    "json-object": {"response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "json"}]},
    "thinking-part": {"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "answer  "}]},
        {"role": "user", "content": "q2"}]},
    "image-trailing": {"vision": 1, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": IMG}}]}]},
    "image-leading": {"vision": 1, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": IMG}}, {"type": "text", "text": "Describe."},
        {"type": "image_url", "image_url": {"url": IMG}}]}]},
    "unicode": {"messages": [{"role": "user", "content": "Grüß Gott — 日本語 \U0001F600 \"quotes\" \\ back"}]},
    "assistant-prefix": {"messages": [{"role": "user", "content": "Write"},
                                      {"role": "assistant", "content": "Once upon", "prefix": True}]},
}


def main():
    vol = sys.argv[1]
    dump = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "bin", "render_dump")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    # CHAT_TEMPLATE_FILE: hold the renderer against a template saved beside the vocabulary
    # it is given (the vocabularies of the two checkpoints are identical, the templates not)
    tf = os.environ.get("CHAT_TEMPLATE_FILE")
    src = open(tf).read() if tf else gguf_str(vol, "tokenizer.chat_template")
    tpl = env.from_string(src)
    fails = 0
    toks = gguf_tokens(vol)
    bos, eos, img, img_end = toks[1], toks[2], toks[10], toks[13]
    for name, body in CASES.items():
        kw = {k: v for k, v in body.items() if k not in ("messages", "vision")}
        want = tpl.render(messages=body["messages"], add_generation_prompt=True,
                          bos_token=bos, eos_token=eos, **kw)
        if body.get("vision"):
            # llama.cpp's mtmd puts the image-end mark after a pixtral image's rows
            want = want.replace(img, img + img_end)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(body, f)
            path = f.name
        try:
            env2 = dict(os.environ, RENDER_VISION="1" if body.get("vision") else "0")
            p = subprocess.run([dump, vol, path], capture_output=True, env=env2)
        finally:
            os.unlink(path)
        got = p.stdout.decode("utf-8", "replace")
        if p.returncode or got != want:
            fails += 1
            at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                      min(len(got), len(want)))
            print(f"FAIL {name}: rc={p.returncode} {p.stderr.decode().strip()}")
            print(f"  parts at byte {at}:\n  qe:       {got[max(0, at - 60):at + 60]!r}\n"
                  f"  template: {want[max(0, at - 60):at + 60]!r}")
        else:
            print(f"ok   {name} ({len(want)} bytes)")
    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
