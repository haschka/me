#!/usr/bin/env python3
"""Tensor-name contract check for src/forward.c, against Qwen4-35B-A3B.

Reads the GGUF tensor tables of every split volume (metadata only, no weight bytes) and
checks that every tensor the forward pass looks up exists, with the type it asks for. The
engine only finds out at open, after the load, so a name or a type that drifted is cheaper
to catch here.

The checkpoint ships three matrix pairs fused - attn_qkv_gate, ssm_beta_alpha and
hc_*_down_inject - and src/gguf.c exposes each half as a row view under the split name the
forward pass asks for; a split name is therefore satisfied by its fused parent, as it is
in the engine.

    python3 tools/check_tensors.py [volume1.gguf volume2.gguf ...]
"""
import glob
import re
import struct
import sys

# GGUF type ids (ggml.h)
T = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K",
     11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS",
     18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
     29: "IQ1_M", 30: "BF16"}


def rstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rval(f, kind):
    if kind == 8:
        return rstr(f)
    if kind == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        return [rval(f, et) for _ in range(n)]
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q",
           12: "d"}[kind]
    return struct.unpack("<" + fmt, f.read(SIZE[kind]))[0]


def table(path, kv_out):
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", path
        f.read(4)
        nt, nkv = struct.unpack("<QQ", f.read(16))
        for _ in range(nkv):
            k = rstr(f)
            v = rval(f, struct.unpack("<I", f.read(4))[0])
            if not isinstance(v, list) or len(v) < 64:
                kv_out.setdefault(k, v)
        for _ in range(nt):
            name = rstr(f)
            n = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n)]
            typ = struct.unpack("<I", f.read(4))[0]
            f.read(8)
            out[name] = (T.get(typ, str(typ)), dims)
    return out


# Split names the loader serves out of a fused tensor: name suffix -> fused suffix.
FUSED = {
    "attn_qkv.weight": "attn_qkv_gate.weight", "attn_gate.weight": "attn_qkv_gate.weight",
    "ssm_beta.weight": "ssm_beta_alpha.weight", "ssm_alpha.weight": "ssm_beta_alpha.weight",
    "hc_attn_down.weight": "hc_attn_down_inject.weight",
    "hc_attn_inject.weight": "hc_attn_down_inject.weight",
    "hc_ffn_down.weight": "hc_ffn_down_inject.weight",
    "hc_ffn_inject.weight": "hc_ffn_down_inject.weight",
}

# What src/forward.c asks for, per layer kind: (suffix, required type or None).
COMMON = [("hc_attn_norm.weight", None), ("hc_attn_down.weight", None),
          ("hc_attn_up.weight", None), ("hc_attn_inject.weight", None),
          ("hc_ffn_norm.weight", None), ("hc_ffn_down.weight", None),
          ("hc_ffn_up.weight", None), ("hc_ffn_inject.weight", None),
          ("ffn_gate_inp.weight", "F32"), ("ffn_gate_exps.weight", None),
          ("ffn_up_exps.weight", None), ("ffn_down_exps.weight", None),
          ("ffn_gate_shexp.weight", None), ("ffn_up_shexp.weight", None),
          ("ffn_down_shexp.weight", None), ("ffn_gate_inp_shexp.weight", None)]
GDN = [("attn_qkv.weight", "Q8_0"), ("attn_gate.weight", "Q8_0"),
       ("ssm_conv1d.weight", "F32"), ("ssm_out.weight", "Q8_0"), ("ssm_alpha.weight", None),
       ("ssm_beta.weight", None), ("ssm_norm.weight", "F32"), ("ssm_a", None),
       ("ssm_dt.bias", None)]
QSA = [("attn_q.weight", "Q8_0"), ("attn_k.weight", "Q8_0"), ("attn_v.weight", "Q8_0"),
       ("attn_output.weight", "Q8_0"), ("attn_q_norm.weight", "F32"),
       ("attn_k_norm.weight", "F32"), ("indexer.q_proj.weight", "BF16"),
       ("indexer.k_proj.weight", "BF16"), ("indexer.q_norm.weight", "F32"),
       ("indexer.k_norm.weight", "F32")]
PLE = [("ple_key.weight", None), ("ple_value.weight", None), ("ple_norm_key.weight", None),
       ("ple_norm_query.weight", None), ("ple_norm_conv.weight", None),
       ("ple_conv1d.weight", None)]
NEXTN = [("nextn.eh_proj.weight", None), ("nextn.enorm.weight", None),
         ("nextn.hnorm.weight", None), ("nextn.hc_head_norm.weight", None),
         ("nextn.hc_head_down.weight", None), ("nextn.hc_head_up.weight", None)]
GLOBAL = [("token_embd.weight", "Q8_0"), ("output.weight", None),
          ("output_hc_norm.weight", None), ("output_hc_down.weight", None),
          ("output_hc_up.weight", None), ("per_layer_token_embd.weight", None)]


def main():
    vols = sys.argv[1:] or sorted(glob.glob(
        "/mnt/data/data/ai-models/llama-cpp/llm/Qwen4-35B-A3B-Q8_0-0000?-of-00002.gguf"))
    kv, ts = {}, {}
    for v in vols:
        ts.update(table(v, kv))
    nblk = int(kv.get("qwen4exp.block_count", 0))
    nn = int(kv.get("qwen4exp.nextn_predict_layers", 0))
    if nn and "blk.%d.nextn.eh_proj.weight" % (nblk - nn) not in ts:
        nn = 0
    trunk = nblk - nn
    print("%d tensors across %d volumes; %d trunk layers, %d nextn" % (len(ts), len(vols),
                                                                      trunk, nn))
    missing = []

    def need(name, want):
        got = ts.get(name)
        if got is None:
            m = re.match(r"(blk\.\d+\.)(.+)", name)
            if m and m.group(2) in FUSED:
                got = ts.get(m.group(1) + FUSED[m.group(2)])
        if got is None:
            missing.append(name)
        elif want and got[0] != want:
            missing.append("%s is %s, wanted %s" % (name, got[0], want))

    for name, want in GLOBAL:
        need(name, want)
    for il in range(nblk):
        qsa = "blk.%d.attn_qkv_gate.weight" % il not in ts and \
              "blk.%d.attn_qkv.weight" % il not in ts
        groups = COMMON + (QSA if qsa else GDN)
        if "blk.%d.ple_key.weight" % il in ts:
            groups = groups + PLE
        if il >= trunk:
            groups = groups + NEXTN
        for suf, want in groups:
            need("blk.%d.%s" % (il, suf), want)
    if missing:
        print("MISSING %d:" % len(missing))
        for m in missing[:40]:
            print("  " + m)
        return 1
    print("every tensor the forward pass asks for is in the file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
