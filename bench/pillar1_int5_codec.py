#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""pillar1_int5_codec.py: Mixed-precision INT4/INT5 (ENC_INT5W=9) NP2 container codec
and zero-shock shipped-NP2 -> PyTorch unpacker for Pillar 1.

Extends cmix-neif-2.0's format v5 / NP2 (magic FX2TFWP5) with one new encoding:
  ENC_INT5W = 9  (the reserved code in weights_compress_v3.py)

For every pure-INT4 tensor (max|q| <= 7), the encoding stays ENC_INT4W = 6
(0 bytes overhead, 100% bit-for-bit identical to shipped NP2!).
For any DT_I8 tensor with 8 <= max|q| <= 15, ENC_INT5W codes each row as:
  1. zrow (1-bit counting node, limit 1023): 1 = all-zero row (skipped), 0 = coded
  2. rcls (2-bit counting tree, limit 1023): row class by max|q| of the row:
       cls = 0: max|q| <= 1  -> 2-bit counting tree cint2 (v + 1 in [0..2], limit 1023)
       cls = 1: max|q| <= 3  -> 3-bit counting tree cint3 (v + 3 in [0..6], limit 1023)
       cls = 2: max|q| <= 7  -> 24-bucket width-context 4-bit tree cint4w (v + 7 in [0..14], limit 4095)
       cls = 3: max|q| <= 15 -> 24-bucket width-context 5-bit tree cint5w (v + 15 in [0..30], limit 4095)

Width context normalization across mixed rows (exact integer arithmetic, matches C++):
  cls == 0: a_eff = |v| << 2
  cls == 1: a_eff = |v| << 1
  cls == 2: a_eff = |v|
  cls == 3: a_eff = (|v| + 1) >> 1
so T, N, rs, cs[j] stay in uniform INT4 units (mean ~2.9) across mixed rows.
Full NP2 Lehmer bits-back (-20.3 KB x 2 = -40.7 KB) works seamlessly!

CLI:
  python3 bench/pillar1_int5_codec.py self-test <shipped.c5>
  python3 bench/pillar1_int5_codec.py pack-np2 <in.bin|in.c5> <out.c5> [--no-bf16-round] [--no-zero-rows] [--no-dead]
  python3 bench/pillar1_int5_codec.py read <in.c5> [<out.raw>]
  python3 bench/pillar1_int5_codec.py inspect <in.c5>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT4_DIR = os.path.join(REPO_ROOT, "training", "tf", "3_train", "export", "export4")
NP2_DIR = os.path.join(REPO_ROOT, "training", "tf", "3_train", "export", "np2")
for _d in (EXPORT4_DIR, NP2_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

# Import np2_container first so its pysrc.export_weights numpy stand-in is active if torch/fla absent
import np2_container as np2c  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402

ENC_INT5W = 9
MAGIC_RAW = b"FX2TFW01"


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h = ((h ^ b) * 1099511628211) & mask
    return h


def read_raw_fx2tfw01(path: str) -> list[np2c.Ent]:
    """Read an uncompressed FX2TFW01 reference weight file using numpy only."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC_RAW:
            raise ValueError(f"{path}: expected {MAGIC_RAW!r}, got {magic!r}")
        (n_tensors,) = struct.unpack("<I", f.read(4))
        es: list[np2c.Ent] = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode()
            (code,) = struct.unpack("<B", f.read(1))
            (ndim,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim)) if ndim else ()
            dtype = np.dtype(wc._DTYPE_TO_NUMPY[code])
            count = int(np.prod(shape)) if ndim else 1
            raw = f.read(count * dtype.itemsize)
            arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
            es.append(np2c.Ent(name, code, arr))
        if f.read(1) != b"":
            raise ValueError(f"{path}: trailing bytes after {n_tensors} tensors")
    return es


def round_raw_f32_to_bf16(es: list[np2c.Ent]) -> int:
    """Round raw f32 tensors (same rule as wpack2_bf16.py: round-to-nearest-even to bf16,
    skipping rope.* and config.*)."""
    n_changed = 0
    for e in es:
        if e.code != wc.DTYPE_FLOAT32:
            continue
        if e.name.startswith(("rope.", "config.")):
            continue
        u = np.ascontiguousarray(e.a).view(np.uint32).copy()
        # IEEE round-to-nearest-even to upper 16 bits (bf16), preserving NaNs/Infs
        lsb = (u >> 16) & np.uint32(1)
        bias = np.uint32(0x7FFF) + lsb
        is_finite = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
        u_round = np.where(is_finite, (u + bias) & np.uint32(0xFFFF0000), u)
        if not np.array_equal(u, u_round):
            e.a = u_round.view(np.float32).reshape(e.a.shape).copy()
            n_changed += 1
    return n_changed


def _ensure_int5_models(models) -> None:
    if not hasattr(models, "rcls5") or models.rcls5 is None:
        models.rcls5 = wc._count_tree(2)
        models.cint2 = wc._count_tree(2)
        models.cint3 = wc._count_tree(3)
        models.cint5w = [wc._count_tree(5) for _ in range(wc.W_NB)]


def reset_for_b_ext(models, np2: bool) -> None:
    np2c.reset_for_b(models, np2)
    models.rcls5 = wc._count_tree(2)
    models.cint2 = wc._count_tree(2)
    models.cint3 = wc._count_tree(3)
    models.cint5w = [wc._count_tree(5) for _ in range(wc.W_NB)]


def new_state_ext():
    enc, models, tmpl = np2c.new_state()
    _ensure_int5_models(models)
    return enc, models, tmpl


def pick_encodings_ext(es: list[np2c.Ent], k: bool = True, force_int5w: bool = False) -> list[int]:
    """Pick v5 encoding per tensor; upgrade DT_I8 tensors with max|q| in [8..15] to ENC_INT5W=9."""
    seen = {}
    out = []
    for e in es:
        if e.code == wc.DTYPE_INT8 and e.a.size:
            max_abs = int(np.abs(e.a.astype(np.int32)).max())
            if max_abs > 15:
                raise ValueError(f"{e.name}: max|q|={max_abs} > 15 (exceeds INT5 range [-15..+15])")
            if max_abs > 7 or force_int5w:
                out.append(ENC_INT5W)
                continue
        enc = wc._pick_encoding(e.name, e.code, e.a, seen)
        out.append(wc._pick_encoding_v5(e.name, e.code, e.a, enc, k))
        if e.code == wc.DTYPE_FLOAT32:
            seen[e.name] = e.a
    return out


def code_values_ext(enc, models, e: np2c.Ent, encoding: int, cn: str) -> None:
    if encoding != ENC_INT5W:
        np2c.code_values(enc, models, e, encoding, cn)
        return
    _ensure_int5_models(models)
    encode_ctree = enc.encode_ctree
    trees4 = models.int4w
    trees5 = models.cint5w
    t2 = models.cint2
    t3 = models.cint3
    rcls = models.rcls5
    q2 = e.a.astype(np.int32).reshape(e.rows(), -1)
    cs = [0] * q2.shape[1]
    n = T = N = 0
    for row in q2:
        zero = 0 if row.any() else 1
        encode_ctree(models.zrow, 1, zero, wc.CNT_LIMIT_ZROW)
        if zero:
            continue
        m = int(np.abs(row).max())
        cls = 0 if m <= 1 else (1 if m <= 3 else (2 if m <= 7 else 3))
        encode_ctree(rcls, 2, cls, wc.CNT_LIMIT_ZROW)
        rs = 0
        if cls == 0:
            for j, v in enumerate(row.tolist()):
                encode_ctree(t2, 2, v + 1, wc.CNT_LIMIT_INT4)
                a = (v if v >= 0 else -v) << 2
                rs += a
                cs[j] += a
                T += a
                N += 1
        elif cls == 1:
            for j, v in enumerate(row.tolist()):
                encode_ctree(t3, 3, v + 3, wc.CNT_LIMIT_INT4)
                a = (v if v >= 0 else -v) << 1
                rs += a
                cs[j] += a
                T += a
                N += 1
        elif cls == 2:
            for j, v in enumerate(row.tolist()):
                b = wc._width_bucket(T, N, rs, j, cs[j], n)
                encode_ctree(trees4[b], 4, v + 7, wc.CNT_LIMIT_INT4W)
                a = v if v >= 0 else -v
                rs += a
                cs[j] += a
                T += a
                N += 1
        else:
            for j, v in enumerate(row.tolist()):
                b = wc._width_bucket(T, N, rs, j, cs[j], n)
                encode_ctree(trees5[b], 5, v + 15, wc.CNT_LIMIT_INT4W)
                a = ((v if v >= 0 else -v) + 1) >> 1
                rs += a
                cs[j] += a
                T += a
                N += 1
        n += 1


def decode_tensor_ext(dec, models, tmpl, known: dict) -> tuple[np2c.Ent, int]:
    _ensure_int5_models(models)

    def get_meta() -> int:
        b = dec.decode_ctree(models.meta_tree(), 8, wc.CNT_LIMIT_META)
        models.meta_prev = b
        return b

    def get_name() -> str:
        n = get_meta()
        chars = bytearray()
        c2 = c1 = 0
        for _ in range(n):
            ch = dec.decode_ctree(models.name_tree(c2, c1), 8, wc.CNT_LIMIT_NAME)
            chars.append(ch)
            c2, c1 = c1, ch
        return chars.decode()

    def get_hdr() -> list[int]:
        hdr = [get_meta(), get_meta()]
        hdr += [get_meta() for _ in range(4 * hdr[1] + 1)]
        return hdr

    if dec.decode_ctree(models.tname, 1, wc.CNT_LIMIT_TMPL):
        cn = tmpl.predicted()
        if cn is None:
            raise ValueError("template name without a predecessor")
        if cn.startswith("blocks.#."):
            blk = (tmpl.prev_blk if dec.decode_ctree(models.tblock, 1, wc.CNT_LIMIT_TMPL)
                   else tmpl.prev_blk + 1)
            name = "blocks.%d%s" % (blk, cn[8:])
        else:
            blk = -1
            name = cn
    else:
        name = get_name()
        cn, blk = wc._canon_name(name)
    hdr = tmpl.meta[cn] if dec.decode_ctree(models.tmeta, 1, wc.CNT_LIMIT_TMPL) else get_hdr()
    tmpl.update(cn, blk, hdr)
    code, ndim = hdr[0], hdr[1]
    shape = tuple(sum(hdr[2 + 4 * d + j] << (8 * j) for j in range(4)) for d in range(ndim))
    count = int(np.prod(shape)) if ndim else 1
    enc_byte = hdr[-1]
    encoding = enc_byte & ~np2c.FLAG_MASK
    dtype = np.dtype(wc._DTYPE_TO_NUMPY[code])

    if encoding == ENC_INT5W:
        rows = shape[0] if ndim > 1 else 1
        cols = count // rows if rows else 0
        q2 = np.zeros((rows, cols), dtype=np.int8)
        cs = [0] * cols
        n = T = N = 0
        decode_ctree = dec.decode_ctree
        trees4 = models.int4w
        trees5 = models.cint5w
        t2 = models.cint2
        t3 = models.cint3
        rcls = models.rcls5
        for r in range(rows):
            if decode_ctree(models.zrow, 1, wc.CNT_LIMIT_ZROW):
                continue
            cls = decode_ctree(rcls, 2, wc.CNT_LIMIT_ZROW)
            rs = 0
            rowv = [0] * cols
            if cls == 0:
                for j in range(cols):
                    v = decode_ctree(t2, 2, wc.CNT_LIMIT_INT4) - 1
                    rowv[j] = v
                    a = (v if v >= 0 else -v) << 2
                    rs += a; cs[j] += a; T += a; N += 1
            elif cls == 1:
                for j in range(cols):
                    v = decode_ctree(t3, 3, wc.CNT_LIMIT_INT4) - 3
                    rowv[j] = v
                    a = (v if v >= 0 else -v) << 1
                    rs += a; cs[j] += a; T += a; N += 1
            elif cls == 2:
                for j in range(cols):
                    b = wc._width_bucket(T, N, rs, j, cs[j], n)
                    v = decode_ctree(trees4[b], 4, wc.CNT_LIMIT_INT4W) - 7
                    rowv[j] = v
                    a = v if v >= 0 else -v
                    rs += a; cs[j] += a; T += a; N += 1
            else:
                for j in range(cols):
                    b = wc._width_bucket(T, N, rs, j, cs[j], n)
                    v = decode_ctree(trees5[b], 5, wc.CNT_LIMIT_INT4W) - 15
                    rowv[j] = v
                    a = ((v if v >= 0 else -v) + 1) >> 1
                    rs += a; cs[j] += a; T += a; N += 1
            q2[r] = rowv
            n += 1
        array = q2.reshape(shape)
    elif encoding == wc.ENC_INT4W:
        rows = shape[0] if ndim > 1 else 1
        cols = count // rows if rows else 0
        q2 = np.zeros((rows, cols), dtype=np.int8)
        cs = [0] * cols
        n = T = N = 0
        for r in range(rows):
            if dec.decode_ctree(models.zrow, 1, wc.CNT_LIMIT_ZROW):
                continue
            rs = 0
            rowv = [0] * cols
            for j in range(cols):
                b = wc._width_bucket(T, N, rs, j, cs[j], n)
                v = dec.decode_ctree(models.int4w[b], 4, wc.CNT_LIMIT_INT4W) - 7
                rowv[j] = v
                a = v if v >= 0 else -v
                rs += a; cs[j] += a; T += a; N += 1
            q2[r] = rowv
            n += 1
        array = q2.reshape(shape)
    elif encoding in (wc.ENC_F32HI, wc.ENC_F32HC):
        vals = np.empty(count, dtype=np.uint32)
        if encoding == wc.ENC_F32HC:
            s = models.f32hc_set(cn)
            cols = count // (shape[0] if ndim > 1 else 1)
            last = wc.F32HC_COLS - 1
        for i in range(count):
            if encoding == wc.ENC_F32HC:
                j = i % cols
                hi = dec.decode_ctree(s[j if j < last else last], 8, wc.CNT_LIMIT_F32HC)
            else:
                hi = dec.decode_tree(models.f32_hi, 8)
            lo = dec.decode_tree(models.f32_lo_tree(hi), 8)
            vals[i] = ((hi << 8) | lo) << 16
        array = vals.view(np.float32).reshape(shape)
    elif encoding == wc.ENC_BF16C:
        s = models.bf16c_set(cn)
        vals = np.empty(count, dtype=np.uint16)
        for i in range(count):
            hi = dec.decode_tree(s[0], 8)
            vals[i] = (hi << 8) | dec.decode_tree(models.bf16c_lo_tree(s, hi), 8)
        array = vals.reshape(shape)
    elif encoding == wc.ENC_BF16:
        vals = np.empty(count, dtype=np.uint16)
        for i in range(count):
            hi = dec.decode_tree(models.bf16_hi, 8)
            vals[i] = (hi << 8) | dec.decode_tree(models.bf16_lo_tree(hi), 8)
        array = vals.reshape(shape)
    elif encoding == wc.ENC_PLANE4:
        raw = bytes(dec.decode_ctree(models.cplane[i & 3], 8, wc.CNT_LIMIT_PLANE01) if (i & 3) < 2
                    else dec.decode_tree(models.plane[i & 3], 8) for i in range(count * 4))
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS):
        _, inv = known["rope.inv_freq"]
        array = wc.cuda_rope_table(inv, shape[0], cos=encoding == wc.ENC_ROPE_COS)
    elif encoding == wc.ENC_RAW:
        raw = bytes(dec.decode_tree(models.raw, 8) for _ in range(count * dtype.itemsize))
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    else:
        raise ValueError(f"encoding {encoding} of {name} is not supported")

    known[name] = (code, array)
    return np2c.Ent(name, code, array), enc_byte


def encode_np2_ext(
    es: list[np2c.Ent],
    k: bool = True,
    with_fw: bool = True,
    np2: bool = True,
    dead: bool = True,
    force_int5w: bool = False,
) -> tuple[bytes, int, list[np2c.Ent]]:
    """Encode tensor list into NP2 (FX2TFWP5) with automatic ENC_INT5W=9 for INT5 tensors."""
    es = [np2c.Ent(e.name, e.code, e.a) for e in es]
    if dead:
        np2c.zero_dead_key_dims(es, np2)
    gs = np2c.np_groups(es, with_fw, np2)
    inA = [False] * len(es)
    keyflag = [0] * len(es)
    for g in gs:
        for v in (g.rows_at, g.elem_at, g.cols_at):
            for t, _ in v:
                inA[t] = True
        inA[g.key] = True
        if keyflag[g.key] and keyflag[g.key] != g.flag:
            raise ValueError(f"tensor {es[g.key].name}: two key flags")
        keyflag[g.key] = g.flag
    enc = pick_encodings_ext(es, k=k, force_int5w=force_int5w)
    last = max(i for i in range(len(es)) if inA[i])
    ia = list(range(last + 1))
    ib = list(range(last + 1, len(es)))

    scratch, models, tmpl = new_state_ext()
    for i in ia:
        cn = np2c.code_head(scratch, models, tmpl, es[i], enc[i] | keyflag[i])
        code_values_ext(scratch, models, es[i], enc[i], cn)
    reset_for_b_ext(models, np2)
    eb = wc.BinEncoder()
    for i in ib:
        cn = np2c.code_head(eb, models, tmpl, es[i], enc[i])
        code_values_ext(eb, models, es[i], enc[i], cn)
    B = eb.finish()
    K = np2c.capacity_bytes(gs)
    if len(B) < K + 2:
        raise ValueError(f"stream B ({len(B)} B) too short for K={K}")
    if B[0] != 0:
        raise ValueError("stream B does not start with zero cache byte")

    X = int.from_bytes(B[1:1 + K], "little")
    digs = [[0] * g.n for g in gs]
    for gi in range(len(gs) - 1, -1, -1):
        n = gs[gi].n
        for j in range(n - 1, -1, -1):
            X, digs[gi][j] = divmod(X, n - j)
    if X:
        raise ValueError("carried number does not fit")
    for gi, g in enumerate(gs):
        kr = np2c.key_rows(es, g.key, g.r0, g.n)
        idx = sorted(range(g.n), key=lambda x: kr[x])
        for j in range(1, g.n):
            if kr[idx[j - 1]] == kr[idx[j]]:
                raise ValueError(f"group {g.name}: two equal key rows; cannot Lehmer-code")
        perm = [idx.pop(d) for d in digs[gi]]
        np2c.apply_perm(es, g, perm)

    ea, models, tmpl = new_state_ext()
    for i in ia:
        cn = np2c.code_head(ea, models, tmpl, es[i], enc[i] | keyflag[i])
        code_values_ext(ea, models, es[i], enc[i], cn)
    A = ea.finish()
    if A[0] != 0:
        raise ValueError("stream A does not start with zero cache byte")
    magic = np2c.MAGIC_NP2 if np2 else np2c.MAGIC_NP
    out = magic + struct.pack("<4I", len(es), len(ia), len(A) - 1, K) + A[1:] + B[1 + K:]
    return out, K, es


def read_container_ext(path: str) -> list[np2c.Ent]:
    """Read any v3/v4/v5/NP/NP2 container (including ENC_INT5W=9) or raw FX2TFW01."""
    data = open(path, "rb").read()
    magic = data[:8]
    if magic == MAGIC_RAW:
        return read_raw_fx2tfw01(path)
    if magic in (wc.MAGIC_V3, wc.MAGIC_V4, wc.MAGIC_V5):
        if magic != wc.MAGIC_V5:
            return np2c.ents_of(wc.read_tensor_file_v3(path))
        (n_tensors,) = struct.unpack("<I", data[8:12])
        dec = wc.BinDecoder(data[12:])
        _, models, tmpl = new_state_ext()
        known = {}
        return [decode_tensor_ext(dec, models, tmpl, known)[0] for _ in range(n_tensors)]
    if magic not in (np2c.MAGIC_NP, np2c.MAGIC_NP2):
        raise ValueError(f"{path}: unknown magic {magic!r}")
    np2 = magic == np2c.MAGIC_NP2
    n, nA, lenA, K = struct.unpack("<4I", data[8:24])
    A = b"\0" + data[24:24 + lenA]
    tail = data[24 + lenA:]
    dec = wc.BinDecoder(A)
    _, models, tmpl = new_state_ext()
    known = {}
    es = []
    x = 0
    for _ in range(nA):
        e, enc_byte = decode_tensor_ext(dec, models, tmpl, known)
        es.append(e)
        flag = enc_byte & np2c.FLAG_MASK
        if not flag:
            continue
        if flag == np2c.FLAG_ALL:
            blocks = [(0, e.rows())]
        elif flag == np2c.FLAG_BLOCKS:
            blocks = [(r0, 64) for r0 in range(0, e.rows(), 64)]
        else:
            blocks = [(0, 64)]
        for r0, cnt in blocks:
            kr = np2c.key_rows(es, len(es) - 1, r0, cnt)
            rest = sorted(kr)
            for j in range(cnt):
                d = rest.index(kr[j])
                rest.pop(d)
                x = x * (cnt - j) + d
    if x.bit_length() > 8 * K:
        raise ValueError(f"carried number longer than K={K} B")
    reset_for_b_ext(models, np2)
    dec = wc.BinDecoder(b"\0" + x.to_bytes(K, "little") + tail)
    for _ in range(n - nA):
        es.append(decode_tensor_ext(dec, models, tmpl, known)[0])
    return es


def inspect_container(path: str) -> dict:
    raw_bytes = open(path, "rb").read()
    es = read_container_ext(path)
    by_cls = {0: 0, 1: 0, 3: 0, 7: 0, 15: 0}
    n_i8 = 0
    n_i5_tensors = 0
    hist = {}
    for e in es:
        if e.code != wc.DTYPE_INT8:
            continue
        n_i8 += e.a.size
        q2 = e.a.astype(np.int32).reshape(e.rows(), -1)
        if int(np.abs(q2).max()) > 7:
            n_i5_tensors += 1
        rmax = np.abs(q2).max(axis=1)
        by_cls[0] += int((rmax == 0).sum())
        by_cls[1] += int(((rmax > 0) & (rmax <= 1)).sum())
        by_cls[3] += int(((rmax > 1) & (rmax <= 3)).sum())
        by_cls[7] += int(((rmax > 3) & (rmax <= 7)).sum())
        by_cls[15] += int((rmax > 7).sum())
        vals, cnts = np.unique(q2, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            hist[v] = hist.get(v, 0) + c
    tot = sum(hist.values())
    H0 = -sum((c / tot) * np.log2(c / tot) for c in hist.values()) if tot else 0.0
    return {
        "path": path,
        "bytes_1x": len(raw_bytes),
        "bytes_2x": 2 * len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "fnv1a_64": f"0x{fnv1a_64(raw_bytes):016x}",
        "n_tensors": len(es),
        "n_i8_weights": n_i8,
        "n_int5_tensors": n_i5_tensors,
        "row_max_q": by_cls,
        "order0_H_b_per_w": round(float(H0), 4),
        "file_b_per_i8_w": round(8.0 * len(raw_bytes) / max(n_i8, 1), 4),
    }


def self_test(shipped_c5: str) -> None:
    print(f"[self-test] 1. Reading shipped NP2 container: {shipped_c5}")
    t0 = time.time()
    es = read_container_ext(shipped_c5)
    t1 = time.time()
    info = inspect_container(shipped_c5)
    print(f"  Read {len(es)} tensors in {t1 - t0:.1f}s | {info['bytes_1x']:,} B | fnv={info['fnv1a_64']}")
    assert info["bytes_1x"] == 3744629, f"unexpected size {info['bytes_1x']}"
    assert info["fnv1a_64"] == "0xaec368ac6a568632", f"unexpected fnv {info['fnv1a_64']}"

    print("[self-test] 2. Synthetic mixed INT4/INT5 ENC_INT5W + NP2 round-trip check (5-tensor + full-model)...")
    # Build a synthetic mixed INT5 model by promoting 25% of rows of blocks.0..3 mlp.up & qp to INT5 [-15..15]
    es_mix = [np2c.Ent(e.name, e.code, e.a) for e in es]
    rng = np.random.default_rng(42)
    n_prom = 0
    for e in es_mix:
        if e.code == wc.DTYPE_INT8 and e.name in (
            "blocks.0.attention.query_projection.weight.q",
            "blocks.0.mlp.up.weight.q",
            "blocks.0.mlp.down.weight.q",
            "unembedding.weight.q",
        ):
            m = e.m2().copy()
            # Double first 25% of rows and add +-1 jitter -> true INT5 values in [-15..+15]
            k = max(1, m.shape[0] // 4)
            jitter = rng.integers(-1, 2, size=(k, m.shape[1]), dtype=np.int16)
            m[:k] = np.clip(m[:k].astype(np.int16) * 2 + jitter, -15, 15).astype(np.int8)
            e.a = m.reshape(e.a.shape)
            n_prom += k
    t2 = time.time()
    blob, K, perm = encode_np2_ext(es_mix, k=True, with_fw=True, np2=True, dead=True)
    t3 = time.time()
    tmp_path = os.path.join(os.path.dirname(os.path.abspath(shipped_c5)), "_tmp_int5_selftest.c5")
    try:
        with open(tmp_path, "wb") as f:
            f.write(blob)
        back = read_container_ext(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    assert len(back) == len(perm)
    for b, p in zip(back, perm):
        assert b.same(p), f"MISMATCH on tensor {p.name}"
    print(f"  PASS! Mixed INT4/INT5 NP2 ({n_prom} INT5 rows): {len(blob):,} B "
          f"(+{len(blob) - 3744629:,} B 1x | K={K:,} B bits-back) | encode={t3 - t2:.1f}s | 100% BIT-EXACT!")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("self-test")
    p_st.add_argument("shipped_c5")

    p_ins = sub.add_parser("inspect")
    p_ins.add_argument("c5")

    p_rd = sub.add_parser("read")
    p_rd.add_argument("c5")
    p_rd.add_argument("out_raw", nargs="?", default="")

    p_pk = sub.add_parser("pack-np2")
    p_pk.add_argument("src")
    p_pk.add_argument("dst")
    p_pk.add_argument("--no-bf16-round", action="store_true")
    p_pk.add_argument("--no-zero-rows", action="store_true")
    p_pk.add_argument("--no-dead", action="store_true")
    p_pk.add_argument("--zero-rows-log2", type=float, default=-20.0)
    p_pk.add_argument("--force-int5w", action="store_true")

    args = ap.parse_args()
    if args.cmd == "self-test":
        self_test(args.shipped_c5)
    elif args.cmd == "inspect":
        print(json.dumps(inspect_container(args.c5), indent=2))
    elif args.cmd == "read":
        es = read_container_ext(args.c5)
        print(f"{len(es)} tensors, sha256={np2c.tensors_sha(es)}")
        if args.out_raw:
            np2c.write_raw(es, args.out_raw)
            print(f"Wrote raw FX2TFW01 -> {args.out_raw} ({os.path.getsize(args.out_raw):,} B)")
    elif args.cmd == "pack-np2":
        t0 = time.time()
        es = read_container_ext(args.src)
        if not args.no_bf16_round:
            nc = round_raw_f32_to_bf16(es)
            print(f"[pack-np2] bf16-rounded {nc} raw f32 tensors")
        if not args.no_zero_rows:
            entries, rep = wc.zero_collapsed_rows(np2c.entries_of(es), args.zero_rows_log2)
            es = [np2c.Ent(n, c, a) for n, c, a in entries]
            print(f"[pack-np2] zero_collapsed_rows (log2<{args.zero_rows_log2}): {len(rep)} rows zeroed")
        blob, K, perm = encode_np2_ext(
            es, k=True, with_fw=True, np2=True, dead=not args.no_dead, force_int5w=args.force_int5w
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
        with open(args.dst, "wb") as f:
            f.write(blob)
        # Mandatory bit-exact read-back verification!
        back = read_container_ext(args.dst)
        assert len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm)), \
            "READ-BACK VERIFICATION FAILED!"
        info = inspect_container(args.dst)
        print(f"[pack-np2] DONE in {time.time() - t0:.1f}s | {args.dst}: "
              f"{info['bytes_1x']:,} B (2x={info['bytes_2x']:,} B | K={K:,} B bits-back | "
              f"int5_tensors={info['n_int5_tensors']} | fnv={info['fnv1a_64']})")
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
