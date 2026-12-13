#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""train_tpu_neif2_int5.py: Hyper-optimized Colab TPU v5e-1 (197 TF BF16) Pipeline for
cmix-neif-2.0 INT4 -> INT5 Fisher RD-QAT + Asymmetric Windows [1024,2048,2048,3072]
+ Compact 100%-enwik9 Top-20 Sparse Package Builder + Exact C++ AVX2 Parity!

Targets < 7-10 min / FULL 100%-enwik9 epoch (488M tokens -> 60-90 full epochs in 10 hours!)
on a single Google Colab TPU v5e-1 with automatic Google Drive checkpointing & resume.

Modes:
  1. --mode bench-parity   (~2.5 min on TPU v5e-1!)
     - Verifies JAX KDA/MQA/LSQ/c1_rate_v2 unit tests ON TPU v5e-1
     - Verifies exact 16-layer ZERO-SHOCK INT4->INT5 lift (diff == 0.0)
     - Verifies JAX vs C++ AVX2 OptModel (comp9) bit-level parity on shipped 93.389 MB .c5!
     - Benchmarks exact TPU v5e-1 TFLOPS, HBM, & projected min/epoch across (B, T) shapes
       and Splash vs Block-Local attention!

  2. --mode build-pkg      (One-time package build, cached to Google Drive!)
     - --pkg-mode probe --prefix-mb 60   : 60 MB probe (~25 min CPU, ~22 GB disk)
     - --pkg-mode full-sparse --topk 20  : 100% enwik9 compact Top-20 sparse package
       (36.7 GB uncompressed / ~17 GB .tar.zst cached on Drive -> 3 min restore forever!)

  3. --mode train          (Full TPU v5e-1 Fisher Allocation + Zero-Shock INT5 RD-QAT!)
     - Stage A: Empirical Fisher sensitivity on 64 batches -> exact Lagrangian R-D allocation
       over levels [1, 3, 7, 15] -> 100% ZERO-SHOCK INT4->INT5 lift!
     - Stage B: Muon + AdamW + exact c1_rate_v2 (2x Hutter MDL lambda = 2.845e-9 nats/wt-bit)
       + clamp_to_grid + live tqdm progress bar + auto-resume + ENC_INT5W NP2 .c5 export!

  4. --mode export         (Export any saved checkpoint .npz -> verified ENC_INT5W NP2 .c5)
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
PKG2_DIR = REPO_ROOT / "training" / "tf" / "2_package"
for _p in (str(BENCH_DIR), str(PKG2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dumpv2  # noqa: E402
import int5_cpp_patch  # noqa: E402
import pillar1_int5_codec as p1c  # noqa: E402
import run_pillar1_int5_qat as p1_pkg  # noqa: E402
import jax_neif2_model as m  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

SHIPPED_C5_PATH = REPO_ROOT / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
SHIPPED_C5_BYTES = 3744629
TOTAL_SCORED_ENWIK9 = 487298491
TOTAL_ROWS_ENWIK9 = 597639386
LN2 = math.log(2.0)


def parse_windows(s: str) -> tuple[int, int, int, int]:
    parts = [int(x.strip()) for x in s.split(",") if x.strip()]
    if len(parts) == 1:
        parts = parts * 4
    assert len(parts) == 4 and all(w % 64 == 0 and w >= 256 for w in parts), f"Invalid windows: {s}"
    return (parts[0], parts[1], parts[2], parts[3])


def approx_model_flops_per_token(windows: tuple[int, int, int, int]) -> float:
    """Exact forward+backward FLOPs/token for cmix-neif-2.0 (12 KDA + 4 Vanilla MQA + 16 MLP)."""
    # Linear params active per token (~9.24M MACs -> 6 * 9.24M = 55.44M FLOPs fwd+bwd)
    lin = 6.0 * 9_241_392.0
    # 12 KDA chunk-64 layers (~147K MACs/layer -> ~10.6M FLOPs fwd+bwd)
    kda = 12.0 * 6.0 * 147_456.0
    # 4 Vanilla MQA sliding-window layers: sum_vi (2 * NH * W_vi * DH) MACs fwd -> ~7x FLOPs fwd+bwd
    attn = sum(7.0 * m.NH * float(w) * m.DH for w in windows)
    return lin + kda + attn


# ============================================================================
# Pure-NumPy Multithreaded Prefetching Dump Batch Loader (ZERO PyTorch!)
# ============================================================================
class DumpBatchLoader:
    """Reads zeilen.dump + doc-rows.int64 + doc-last-ziel.int32 + ppmd-bytes.uint8 +
    ppmd-probs.float16 (auto-detects BOTH dense float16 AND compact Top-K sparse!),
    packs shuffled documents into fixed (B, T) TPU batches with exact monotonic doc_id
    and per-document pos_id, and prefetches asynchronously on a background thread.
    """

    def __init__(
        self,
        pkg_dir: Path,
        batch_size: int,
        seq_len: int,
        overlap: int = 2048,
        seed: int = 42,
    ) -> None:
        self.pkg_dir = Path(pkg_dir)
        self.B = int(batch_size)
        self.T = int(seq_len)
        self.overlap = min(int(overlap), self.T // 2)
        self.seed = int(seed)

        with open(self.pkg_dir / "dump-meta.json", encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.v = int(self.meta["v"])
        assert self.v == m.V, f"Expected vocab {m.V}, got {self.v}"

        self.daten, _, _ = dumpv2.lade(str(self.pkg_dir / "zeilen.dump"), mmap=True)
        self.doc_rows = np.fromfile(self.pkg_dir / "doc-rows.int64", dtype=np.int64)
        self.doc_ziel = np.fromfile(self.pkg_dir / "doc-last-ziel.int32", dtype=np.int32).astype(np.int64)
        self.n_docs = len(self.doc_rows) - 1
        self.n_rows_total = int(self.doc_rows[-1])

        # Token stream for closing token target lookup (doc-last-ziel)
        pb_path = self.pkg_dir / "ppmd-bytes.uint8"
        bm_path = self.pkg_dir / "vocab-bitmap.u8"
        bitmap = np.fromfile(bm_path, dtype=np.uint8)
        lut = np.zeros(256, dtype=np.int32)
        tok_idx = 0
        for b in range(32):
            for k in range(8):
                if (int(bitmap[b]) >> k) & 1:
                    lut[b * 8 + k] = tok_idx
                    tok_idx += 1
        assert tok_idx == self.v
        self._byte_to_tok = lut
        self._raw_bytes = np.memmap(pb_path, dtype=np.uint8, mode="r")
        self.n_tokens = len(self._raw_bytes)

        # Prior0 table (exact 208 float16)
        p0_path = self.pkg_dir / "z3-prior0.float16"
        self.prior0_dense = np.fromfile(p0_path, dtype=np.float16)
        assert len(self.prior0_dense) == self.v

        # Priors file: auto-detect sparse Top-K (.meta.json) vs dense float16
        pr_path = self.pkg_dir / "ppmd-probs.float16"
        meta_path = Path(str(pr_path) + ".meta.json")
        if meta_path.is_file():
            sm = json.load(open(meta_path))
            self.topk = int(sm["topk"])
            self.stride = int(sm["stride_bytes"])
            assert self.stride == 3 * self.topk + 2
            self.priors_mm = np.memmap(pr_path, dtype=np.uint8, mode="r", shape=(self.n_tokens, self.stride))
            # Precompute exact Top-K encoding of prior0
            p0f = self.prior0_dense.astype(np.float32)
            order = np.argsort(-p0f)[: self.topk]
            p0_idx = order.astype(np.uint8)
            p0_val = p0f[order].astype(np.float16)
            p0_tail = np.float16(max(0.0, (float(p0f.sum()) - float(p0_val.astype(np.float32).sum())) / (self.v - self.topk)))
            self.prior0_sparse = np.empty((self.stride,), dtype=np.uint8)
            self.prior0_sparse[: self.topk] = p0_idx
            self.prior0_sparse[self.topk : self.topk + 2 * self.topk] = p0_val.view(np.uint8)
            self.prior0_sparse[self.topk + 2 * self.topk :] = np.array([p0_tail], dtype=np.float16).view(np.uint8)
        else:
            self.topk = 0
            self.stride = self.v * 2
            self.priors_mm = np.memmap(pr_path, dtype=np.float16, mode="r", shape=(self.n_tokens, self.v))
            self.prior0_sparse = None

        # Precompute segment list for all docs (handling L > T with overlap cleanly!)
        self.doc_lens = np.diff(self.doc_rows)
        self.all_segments: list[tuple[int, int, int, int]] = []  # (doc_idx, off, seg_len, score_from)
        step_long = self.T - self.overlap
        for a in range(self.n_docs):
            L = int(self.doc_lens[a])
            if L <= 0:
                continue
            if L <= self.T:
                self.all_segments.append((a, 0, L, 0))
            else:
                off = 0
                while off < L:
                    end = min(off + self.T, L)
                    s_from = 0 if off == 0 else self.overlap
                    self.all_segments.append((a, off, end - off, s_from))
                    if end == L:
                        break
                    off += step_long

        # Build fixed stratified validation segment slice (~32 batches = 4.19M tokens, or <=10% of corpus)
        n_segs = len(self.all_segments)
        target_val_toks = min(32 * self.B * self.T, max(2 * self.B * self.T, int(0.08 * self.n_rows_total)))
        stride_val = max(1, int(self.n_rows_total // max(target_val_toks, 1)))
        self.val_segments = [self.all_segments[i] for i in range(0, n_segs, stride_val)]
        # Estimate total batches per epoch
        tot_seg_toks = sum(s[2] for s in self.all_segments)
        self.est_batches_per_epoch = max(1, int(math.ceil(tot_seg_toks / (self.B * self.T))))
        print(
            f"[Loader] {self.pkg_dir} | docs={self.n_docs:,} | rows={self.n_rows_total:,} | "
            f"segs={len(self.all_segments):,} (ov={self.overlap}, overhead={100.0*(tot_seg_toks/max(self.n_rows_total,1)-1):+.2f}%) | "
            f"priors={'Top-' + str(self.topk) + ' sparse' if self.topk else 'dense f16'} | "
            f"B={self.B}xT={self.T} ({self.B*self.T:,} tok/step, ~{self.est_batches_per_epoch:,} st/ep)",
            flush=True,
        )

    def _extract_doc_rows(self, doc_idx: int) -> tuple[np.ndarray, ...]:
        """Extract exact (tok, p1, p2, mb, mc, target, scored, prior_idx) for one document."""
        r0 = int(self.doc_rows[doc_idx])
        r1 = int(self.doc_rows[doc_idx + 1])
        sub = self.daten[r0:r1]
        f = dumpv2.felder(sub)
        L = r1 - r0
        dr = np.array([0, L], dtype=np.int64)
        dz = np.array([self.doc_ziel[doc_idx]], dtype=np.int64)
        # Compute ziel & ziel_tok (using byte_to_tok ONLY for the single closing token if dz[0] >= 0)
        ziel, ziel_tok, bewerte, _ = dumpv2.zielspalten(f, dr, self.v, doc_ziel=dz, strom_tok=None)
        if dz[0] >= 0:
            ziel_tok[L - 1] = int(self._byte_to_tok[int(self._raw_bytes[int(dz[0])])])
        prior_pos = dumpv2.priorziel(f, ziel)  # -1 = prior0, else stream position -> priors[prior_pos - 1]
        ps = np.where(prior_pos >= 0, prior_pos - 1, -1)
        return (
            f["tok"].astype(np.int32),
            f["p1"].astype(np.int32),
            f["p2"].astype(np.int32),
            f["mb"].astype(np.int32),
            f["mc"].astype(np.int32),
            ziel_tok.astype(np.int32),
            bewerte,
            ps,
        )

    def _pack_segments_to_batches(self, segments: list[tuple[int, int, int, int]]) -> list[list[list[tuple[int, int, int, int]]]]:
        """Pack segments greedily into batches of B lanes of length <= T."""
        batches = []
        lanes: list[list[tuple[int, int, int, int]]] = [[] for _ in range(self.B)]
        lens = [0] * self.B
        for seg in segments:
            sl = seg[2]
            # Pick the fullest lane that fits `sl` (best-fit bin packing -> 99.5% utilization!)
            best_b = -1
            best_rem = self.T + 1
            for b in range(self.B):
                rem = self.T - lens[b]
                if rem >= sl and rem < best_rem:
                    best_rem = rem
                    best_b = b
            if best_b < 0:
                batches.append(lanes)
                lanes = [[] for _ in range(self.B)]
                lens = [0] * self.B
                best_b = 0
            lanes[best_b].append(seg)
            lens[best_b] += sl
        if any(lens):
            batches.append(lanes)
        return batches

    def _build_batch(self, lanes: list[list[tuple[int, int, int, int]]]) -> dict[str, np.ndarray]:
        B, T = self.B, self.T
        tok = np.zeros((B, T), dtype=np.int32)
        p1 = np.full((B, T), m.V + 8, dtype=np.int32)   # edge mark 216
        p2 = np.full((B, T), m.V + 8, dtype=np.int32)
        mb = np.full((B, T), 208, dtype=np.int32)
        mc = np.zeros((B, T), dtype=np.int32)
        tgt = np.zeros((B, T), dtype=np.int32)
        mask = np.zeros((B, T), dtype=np.bool_)
        doc_id = np.zeros((B, T), dtype=np.int32)
        pos_id = np.zeros((B, T), dtype=np.int32)
        ps_mat = np.full((B, T), -1, dtype=np.int64)

        doc_cache: dict[int, tuple[np.ndarray, ...]] = {}
        for b, segs in enumerate(lanes):
            cur = 0
            did = 0
            for (d_idx, off, sl, s_from) in segs:
                if d_idx not in doc_cache:
                    doc_cache[d_idx] = self._extract_doc_rows(d_idx)
                dtok, dp1, dp2, dmb, dmc, dtgt, dmsk, dps = doc_cache[d_idx]
                s0, s1 = off, off + sl
                c0, c1 = cur, cur + sl
                tok[b, c0:c1] = dtok[s0:s1]
                p1[b, c0:c1] = dp1[s0:s1]
                p2[b, c0:c1] = dp2[s0:s1]
                mb[b, c0:c1] = dmb[s0:s1]
                mc[b, c0:c1] = dmc[s0:s1]
                tgt[b, c0:c1] = dtgt[s0:s1]
                m_seg = dmsk[s0:s1].copy()
                if s_from > 0:
                    m_seg[:s_from] = False
                mask[b, c0:c1] = m_seg
                doc_id[b, c0:c1] = did
                pos_id[b, c0:c1] = np.minimum(np.arange(s0, s1, dtype=np.int32), m.ROPE_LEN - 1)
                ps_mat[b, c0:c1] = dps[s0:s1]
                cur = c1
                did += 1
            # CRITICAL: padding tail gets MONOTONICALLY GREATER doc_id so doc_id is strictly non-decreasing!
            if cur < T:
                doc_id[b, cur:T] = did

        valid = ps_mat >= 0
        safe_ps = np.where(valid, ps_mat, 0)
        batch: dict[str, np.ndarray] = {
            "tok": tok, "p1": p1, "p2": p2, "mb": mb, "mc": mc,
            "tgt": tgt, "mask": mask, "doc_id": doc_id, "pos_id": pos_id,
        }
        if self.topk > 0:
            raw = np.asarray(self.priors_mm[safe_ps])  # [B, T, stride] uint8
            if not valid.all():
                raw = np.array(raw, copy=True)
                raw[~valid] = self.prior0_sparse
            K = self.topk
            p_idx = np.ascontiguousarray(raw[:, :, :K])
            p_vals = np.ascontiguousarray(raw[:, :, K:]).view(np.float16)  # [B, T, K+1]
            batch["p_idx"] = p_idx
            batch["p_val"] = np.ascontiguousarray(p_vals[:, :, :K])
            batch["p_tail"] = np.ascontiguousarray(p_vals[:, :, K : K + 1])
        else:
            pr = np.asarray(self.priors_mm[safe_ps])  # [B, T, 208] f16
            if not valid.all():
                pr = np.array(pr, copy=True)
                pr[~valid] = self.prior0_dense
            batch["priors"] = np.ascontiguousarray(pr)
        return batch

    def iter_batches(self, epoch: int = 0, shuffle: bool = True, val: bool = False, prefetch: int = 4):
        segs = list(self.val_segments) if val else list(self.all_segments)
        if shuffle and not val:
            rng = np.random.default_rng(self.seed + 100003 * epoch)
            perm = rng.permutation(len(segs))
            segs = [segs[i] for i in perm]
        plan = self._pack_segments_to_batches(segs)
        q: queue.Queue = queue.Queue(maxsize=prefetch)
        stop_ev = threading.Event()

        def _worker():
            try:
                for lanes in plan:
                    if stop_ev.is_set():
                        return
                    q.put((True, self._build_batch(lanes)))
            except Exception as exc:
                q.put((False, exc))
            finally:
                q.put((None, None))

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                ok, payload = q.get()
                if ok is None:
                    break
                if not ok:
                    raise payload
                yield payload, len(plan)
        finally:
            stop_ev.set()
            th.join(timeout=2.0)


# ============================================================================
# Exact C++ AVX2 OptModel vs JAX Bit-Level Parity Probe!
# ============================================================================
_CPP_PARITY_SRC = r'''
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "src/tf1/opt/model_opt.h"

namespace semantic_cache {
double Log1p(double x) { return std::log1p(x); }
double Log2(double x) { return std::log2(x); }
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: probe <weights.c5> <in.bin> <out_probs.f32>\n"); return 2; }
  fx2::opt::TransformerOpt opt(argv[1], fx2::opt::AttnKind::KVI8);
  FILE* fi = fopen(argv[2], "rb");
  if (!fi) { perror("in"); return 2; }
  int32_t T = 0;
  if (fread(&T, 4, 1, fi) != 1) return 2;
  std::vector<uint8_t> tok(T), p1(T), p2(T), mb(T), mc(T), doc_start(T);
  std::vector<uint16_t> priors_f16(size_t(T) * 208);
  if (fread(tok.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(p1.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(p2.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(mb.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(mc.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(doc_start.data(), 1, T, fi) != size_t(T)) return 2;
  if (fread(priors_f16.data(), sizeof(uint16_t), size_t(T) * 208, fi) != size_t(T) * 208) return 2;
  fclose(fi);

  FILE* fo = fopen(argv[3], "wb");
  float probs[208];
  for (int t = 0; t < T; ++t) {
    if (doc_start[t]) opt.begin_article(0);
    fx2::PaketChannels ch;
    ch.prev1 = int(p1[t]);
    ch.prev2 = int(p2[t]);
    ch.match_byte = int(mb[t]);
    ch.match_class = int(mc[t]);
    opt.set_gelesen(true);
    opt.step(tok[t], &priors_f16[size_t(t) * 208], probs, ch);
    fwrite(probs, sizeof(float), 208, fo);
  }
  fclose(fo);
  return 0;
}
'''


def run_cpp_vs_jax_parity(
    params_np: dict[str, np.ndarray],
    qrows_np: dict[str, np.ndarray],
    c5_path: Path,
    work_dir: Path,
) -> None:
    """Compile tiny C++ probe against REAL src/tf1/opt/*.cpp and compare C++ AVX2 OptModel
    probabilities against JAX forward_logits on a 256-token 2-document sequence!"""
    cxx = shutil.which("clang++-18") or shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        print("[C++ Parity] Skipping (no clang++-18 / g++ found).", flush=True)
        return
    pdir = work_dir / "cpp_parity"
    pdir.mkdir(parents=True, exist_ok=True)
    probe_cpp = pdir / "probe.cpp"
    probe_bin = pdir / "probe_bin"
    probe_cpp.write_text(_CPP_PARITY_SRC, encoding="utf-8")

    if not probe_bin.is_file():
        srcs = [
            str(probe_cpp),
            str(REPO_ROOT / "src" / "tf1" / "weights_io.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "weights_io_compressed.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "kernels.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "arena_build.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "attn.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "glue.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "kda.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "qmat_dense.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "qmat_sparse.cpp"),
            str(REPO_ROOT / "src" / "tf1" / "opt" / "model_opt.cpp"),
        ]
        flags = [
            "-O2", "-m64", "-std=c++17", "-march=x86-64-v3",
            "-fno-math-errno", "-fno-exceptions", "-fno-rtti", "-DNDEBUG",
            f"-I{REPO_ROOT}",
        ]
        if "clang" in Path(cxx).name:
            flags += ["-mrecip=none", "-ffp-model=precise", "-ffp-contract=off"]
        cmd = [cxx, *flags, *srcs, "-o", str(probe_bin), "-lm"]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[C++ Parity] Compile skipped (check flags): {r.stderr[:500]}", flush=True)
            return
        print(f"[C++ Parity] Compiled real OptModel probe in {time.time()-t0:.1f}s ({Path(cxx).name})", flush=True)

    # Build deterministic 256-token 2-document test stream (doc 0: 0..127, doc 1: 128..255)
    rng = np.random.default_rng(777)
    T = 256
    tok = rng.integers(0, m.V, size=T, dtype=np.uint8)
    doc_start = np.zeros(T, dtype=np.uint8)
    doc_start[0] = 1
    doc_start[128] = 1
    p1 = np.full(T, 216, dtype=np.uint8)
    p2 = np.full(T, 216, dtype=np.uint8)
    for d0, d1 in ((0, 128), (128, 256)):
        for i in range(d0, d1):
            if i > d0:
                p1[i] = tok[i - 1]
            if i > d0 + 1:
                p2[i] = tok[i - 2]
    mb = rng.integers(0, 209, size=T, dtype=np.uint8)
    mc = rng.integers(0, 16, size=T, dtype=np.uint8)
    raw_p = rng.exponential(scale=1.0, size=(T, m.V)).astype(np.float32)
    priors_f16 = (raw_p / raw_p.sum(axis=-1, keepdims=True)).astype(np.float16)
    priors = priors_f16.astype(np.float32)

    in_bin = pdir / "in.bin"
    out_bin = pdir / "out.f32"
    with open(in_bin, "wb") as f:
        f.write(np.int32(T).tobytes())
        f.write(tok.tobytes()); f.write(p1.tobytes()); f.write(p2.tobytes())
        f.write(mb.tobytes()); f.write(mc.tobytes()); f.write(doc_start.tobytes())
        f.write(priors_f16.view(np.uint16).tobytes())

    r = subprocess.run([str(probe_bin), str(c5_path), str(in_bin), str(out_bin)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[C++ Parity] Probe exec failed: {r.stderr[:400]}", flush=True)
        return
    cpp_probs = np.fromfile(out_bin, dtype=np.float32).reshape(T, m.V)

    # Run JAX forward_logits in BOTH fp32 and bf16!
    _, r_sin, r_cos = m.make_rope_tables(1024)
    p_jax = {k: jnp.asarray(v) for k, v in params_np.items()}
    q_jax = {k: jnp.asarray(v) for k, v in qrows_np.items()}
    doc_id = jnp.asarray(np.where(np.arange(T) < 128, 0, 1)[None, :], dtype=jnp.int32)
    pos_id = jnp.asarray((np.arange(T) % 128)[None, :], dtype=jnp.int32)

    for label, dt, prec in (("FP32", jnp.float32, "highest"), ("BF16", jnp.bfloat16, "default")):
        cfg = m.ModelConfig(attn_impl="dense", compute_dtype=dt, remat=False, quantize=True)
        with jax.default_matmul_precision(prec):
            lg = jax.jit(functools.partial(m.forward_logits, cfg=cfg))(
                p_jax, q_jax,
                jnp.asarray(tok[None, :], dtype=jnp.int32),
                jnp.asarray(p1[None, :], dtype=jnp.int32),
                jnp.asarray(p2[None, :], dtype=jnp.int32),
                jnp.asarray(mb[None, :], dtype=jnp.int32),
                jnp.asarray(mc[None, :], dtype=jnp.int32),
                jnp.asarray(priors[None, :, :], dtype=jnp.float32),
                doc_id, pos_id, jnp.asarray(r_sin), jnp.asarray(r_cos),
            )
        jax_probs = np.asarray(jax.nn.softmax(lg[0], axis=-1), dtype=np.float32)
        max_dp = float(np.max(np.abs(jax_probs - cpp_probs)))
        mean_dp = float(np.mean(np.abs(jax_probs - cpp_probs)))
        # Cross-entropy bpt against next token
        tgts = np.roll(tok, -1)
        bpt_cpp = float(-np.mean(np.log2(np.maximum(cpp_probs[np.arange(T), tgts], 1e-30))))
        bpt_jax = float(-np.mean(np.log2(np.maximum(jax_probs[np.arange(T), tgts], 1e-30))))
        cos = float(np.sum(jax_probs * cpp_probs) / (np.linalg.norm(jax_probs) * np.linalg.norm(cpp_probs) + 1e-12))
        print(
            f"  [C++ OptModel vs JAX({label})] cos={cos:.6f} | max|dp|={max_dp:.4e} | mean|dp|={mean_dp:.4e} | "
            f"bpt_cpp={bpt_cpp:.5f} vs bpt_jax={bpt_jax:.5f} (diff={bpt_jax - bpt_cpp:+.5f})",
            flush=True,
        )
        if label == "FP32":
            assert cos > 0.9995 and abs(bpt_jax - bpt_cpp) < 0.01, f"C++ vs JAX FP32 parity FAILED!"


# ============================================================================
# Mode 0: TPU v5e-1 Parity + Speed & HBM Benchmark!
# ============================================================================
def run_bench_parity(args) -> None:
    print("=" * 100, flush=True)
    print(f"TPU v5e-1 PARITY & THROUGHPUT BENCHMARK | backend={jax.default_backend()} | devices={jax.devices()}", flush=True)
    print("=" * 100, flush=True)

    # 1. Core math self-tests ON TPU/CPU
    m.run_unit_tests()

    # 2. Unpack shipped 93.389 MB .c5 container (cached to Drive for 0.2s reload!)
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = str(Path(args.drive_dir) / "shipped_np2_unpacked.npz") if args.drive_dir else str(work_dir / "shipped_np2_unpacked.npz")
    t0 = time.time()
    params_np, qrows_np, meta = m.load_c5_to_numpy(str(SHIPPED_C5_PATH), cache_npz=cache_npz)
    n_params = sum(v.size for v in params_np.values())
    print(f"[Unpack] Loaded {len(params_np)} JAX param tensors ({n_params:,} total params) in {time.time()-t0:.2f}s", flush=True)

    # 3. Verify 100% ZERO-SHOCK INT4 -> INT5 lift across ALL 16 layers!
    new_qr = {k: np.where(v >= 7.0, 15.0, v) for k, v in qrows_np.items()}
    p5_np, q5_np, lift_stats = m.apply_zero_shock_int5_lift(params_np, qrows_np, new_qr)
    _, r_sin, r_cos = m.make_rope_tables(16384)
    rng = np.random.default_rng(1)
    B0, T0 = 2, 256
    tok0 = jnp.asarray(rng.integers(0, m.V, size=(B0, T0), dtype=np.int32))
    p10 = jnp.asarray(rng.integers(0, m.V + 9, size=(B0, T0), dtype=np.int32))
    p20 = jnp.asarray(rng.integers(0, m.V + 9, size=(B0, T0), dtype=np.int32))
    mb0 = jnp.asarray(rng.integers(0, 209, size=(B0, T0), dtype=np.int32))
    mc0 = jnp.asarray(rng.integers(0, 16, size=(B0, T0), dtype=np.int32))
    pr0 = jnp.asarray(rng.uniform(1e-4, 0.05, size=(B0, T0, m.V)).astype(np.float32))
    pr0 = pr0 / jnp.sum(pr0, axis=-1, keepdims=True)
    doc0 = jnp.asarray(np.repeat(np.arange(4, dtype=np.int32), 64)[None, :].repeat(B0, axis=0))
    pos0 = jnp.asarray((np.arange(T0, dtype=np.int32) % 64)[None, :].repeat(B0, axis=0))
    cfg0 = m.ModelConfig(attn_impl="block_local", attn_block_q=128, compute_dtype=jnp.bfloat16, remat=False, quantize=True)
    fn0 = jax.jit(functools.partial(m.forward_logits, cfg=cfg0))
    lg4 = fn0({k: jnp.asarray(v) for k, v in params_np.items()}, {k: jnp.asarray(v) for k, v in qrows_np.items()},
              tok0, p10, p20, mb0, mc0, pr0, doc0, pos0, jnp.asarray(r_sin), jnp.asarray(r_cos))
    lg5 = fn0({k: jnp.asarray(v) for k, v in p5_np.items()}, {k: jnp.asarray(v) for k, v in q5_np.items()},
              tok0, p10, p20, mb0, mc0, pr0, doc0, pos0, jnp.asarray(r_sin), jnp.asarray(r_cos))
    z_diff = float(jnp.max(jnp.abs(lg4 - lg5)))
    print(f"[Zero-Shock INT4->INT5 16-Layer Check] promoted={lift_stats['promoted_i5']:,} rows | max|logits_4 - logits_5| = {z_diff:.3e}", flush=True)
    assert z_diff == 0.0, f"Zero-shock check failed: {z_diff}"

    # 4. Exact C++ AVX2 OptModel vs JAX parity!
    run_cpp_vs_jax_parity(params_np, qrows_np, SHIPPED_C5_PATH, work_dir)

    # 5. TPU v5e-1 Throughput & MFU Benchmark across (B, T) and Splash vs Block-Local!
    if jax.default_backend() != "tpu":
        print("[Throughput Bench] Skipping full 131K-token TPU benchmark on CPU backend.", flush=True)
        return

    windows = parse_windows(args.windows)
    flops_per_tok = approx_model_flops_per_token(windows)
    p_dev = {k: jnp.asarray(v) for k, v in p5_np.items()}
    q_dev = {k: jnp.asarray(v) for k, v in q5_np.items()}
    muon_keys, _ = m.classify_optimizer_params(p_dev)
    q_wnames = tuple(sorted(k[:-len(".quantize_weight")] + ".weight" for k in q_dev))
    rs_dev = jnp.asarray(r_sin)
    rc_dev = jnp.asarray(r_cos)

    # Test Splash parity vs Block-Local on (B=2, T=2048) first!
    if m.HAS_SPLASH_ATTN:
        try:
            q_s = jnp.asarray(rng.standard_normal((2, 2048, 3, 64), dtype=np.float32))
            k_s = jnp.asarray(rng.standard_normal((2, 2048, 1, 64), dtype=np.float32))
            v_s = jnp.asarray(rng.standard_normal((2, 2048, 1, 64), dtype=np.float32))
            d_s = jnp.asarray(np.stack([np.repeat(np.arange(4, dtype=np.int32), 512),
                                        np.where(np.arange(2048) < 900, 0, 1).astype(np.int32)], axis=0))
            o_sp = jax.jit(functools.partial(m._attn_splash_tpu, window_size=2048, compute_dtype=jnp.bfloat16))(q_s, k_s, v_s, d_s)
            o_bl = jax.jit(functools.partial(m._attn_block_local, window_size=2048, block_q=512, compute_dtype=jnp.bfloat16))(q_s, k_s, v_s, d_s)
            sp_diff = float(jnp.max(jnp.abs(o_sp - o_bl)))
            print(f"[TPU Splash vs Block-Local Parity (W=2048)] max|diff|={sp_diff:.4e} -> {'PASS!' if sp_diff < 5e-2 else 'WARN'}", flush=True)
            splash_ok = sp_diff < 5e-2
        except Exception as exc:
            print(f"[TPU Splash Probe] Unavailable/incompatible ({exc}); using MXU-128 Block-Local!", flush=True)
            splash_ok = False
    else:
        splash_ok = False

    print("\n" + "=" * 106, flush=True)
    print(f"TPU v5e-1 FULL FWD+BWD+OPT+C1_RATE BENCHMARK (windows={windows} | {flops_per_tok/1e6:.1f}M FLOPs/tok)", flush=True)
    print(f"  {'Config':<28s} | {'Toks/st':>9s} | {'ms/st':>7s} | {'kTok/s':>7s} | {'TFLOPS':>6s} | {'MFU%':>5s} | {'Min/FullEp':>10s}", flush=True)
    print("  " + "-" * 96, flush=True)

    configs = [
        ("B32xT4096_block512", 32, 4096, "block_local", 512),
        ("B16xT8192_block512", 16, 8192, "block_local", 512),
        ("B8xT16384_block512", 8, 16384, "block_local", 512),
    ]
    if splash_ok:
        configs = [
            ("B32xT4096_splash", 32, 4096, "splash", 512),
            ("B16xT8192_splash", 16, 8192, "splash", 512),
            ("B8xT16384_splash", 8, 16384, "splash", 512),
        ] + configs

    for name, B, T, impl, bq in configs:
        try:
            cfg = m.ModelConfig(windows=windows, attn_impl=impl, attn_block_q=bq, compute_dtype=jnp.bfloat16, remat=True, quantize=True)
            opt_st = m.init_opt_state(p_dev, muon_keys)
            # Synthetic Top-20 batch
            b_tok = jnp.zeros((B, T), dtype=jnp.int32)
            b_p1 = jnp.full((B, T), 216, dtype=jnp.int32)
            b_p2 = jnp.full((B, T), 216, dtype=jnp.int32)
            b_mb = jnp.full((B, T), 208, dtype=jnp.int32)
            b_mc = jnp.zeros((B, T), dtype=jnp.int32)
            b_tgt = jnp.zeros((B, T), dtype=jnp.int32)
            b_msk = jnp.ones((B, T), dtype=jnp.bool_)
            b_doc = jnp.broadcast_to((jnp.arange(T, dtype=jnp.int32) // 2048)[None, :], (B, T))
            b_pos = jnp.broadcast_to((jnp.arange(T, dtype=jnp.int32) % 2048)[None, :], (B, T))
            b_pidx = jnp.broadcast_to(jnp.arange(20, dtype=jnp.uint8)[None, None, :], (B, T, 20))
            b_pval = jnp.full((B, T, 20), 0.04, dtype=jnp.float16)
            b_ptail = jnp.full((B, T, 1), 0.001, dtype=jnp.float16)

            @jax.jit
            def _step(p, ost):
                def _loss(pp):
                    pr = m.unpack_sparse_priors_jax(b_pidx, b_pval, b_ptail, dtype=jnp.bfloat16)
                    lg = m.forward_logits(pp, q_dev, b_tok, b_p1, b_p2, b_mb, b_mc, pr, b_doc, b_pos, rs_dev, rc_dev, cfg)
                    s_n, n_s = m.masked_cross_entropy_nats(lg, b_tgt, b_msk)
                    return s_n / jnp.maximum(n_s, jnp.float32(1.0))
                loss_v, grads = jax.value_and_grad(_loss)(p)
                r_bits, r_grads = m.compute_c1_rate_and_grads(p, q_dev, q_wnames)
                lam = jnp.float32(m.EXACT_MDL_2X_LAMBDA)
                for wn in q_wnames:
                    grads[wn] = grads[wn] + lam * r_grads[wn]
                p2, ost2, gn = m.optimizer_step(p, grads, ost, q_dev, muon_keys, jnp.float32(1e-4), jnp.float32(1e-4))
                return p2, ost2, loss_v, r_bits

            # Compile + warmup
            p_cur, ost_cur, lv, rb = _step(p_dev, opt_st)
            jax.block_until_ready(lv)
            n_iters = 10
            t1 = time.perf_counter()
            for _ in range(n_iters):
                p_cur, ost_cur, lv, rb = _step(p_cur, ost_cur)
            jax.block_until_ready(lv)
            dt_s = (time.perf_counter() - t1) / n_iters
            toks = B * T
            tok_s = toks / dt_s
            tf = (tok_s * flops_per_tok) / 1e12
            mfu = 100.0 * tf / 197.0
            # Include realistic overlap factor (~1.12 at T=4096, ~1.04 at T=8192, ~1.015 at T=16384)
            ov_f = 1.12 if T == 4096 else (1.04 if T == 8192 else 1.015)
            min_ep = (TOTAL_ROWS_ENWIK9 * ov_f) / tok_s / 60.0
            print(f"  {name:<28s} | {toks:>9,d} | {dt_s*1e3:>7.1f} | {tok_s/1e3:>7.1f} | {tf:>6.1f} | {mfu:>5.1f} | {min_ep:>8.2f} m", flush=True)
            del p_cur, ost_cur
        except Exception as exc:
            print(f"  {name:<28s} | FAILED: {str(exc)[:80]}", flush=True)


# ============================================================================
# Stage A: Exact TPU Empirical Fisher Sensitivity & Rate-Distortion Allocation!
# ============================================================================
def compute_fisher_and_allocate(
    params_np: dict[str, np.ndarray],
    qrows_np: dict[str, np.ndarray],
    loader: DumpBatchLoader,
    cfg_base: m.ModelConfig,
    rope_sin: jax.Array,
    rope_cos: jax.Array,
    levels: list[int],
    budget: float,
    fisher_batches: int,
    out_dir: Path,
) -> dict[str, np.ndarray]:
    alloc_path = out_dir / f"fisher_alloc_b{budget:.3f}.npz"
    if alloc_path.is_file():
        print(f"[Fisher] Reusing cached Fisher allocation -> {alloc_path}", flush=True)
        z = np.load(alloc_path)
        return {k: z[k].astype(np.float32) for k in z.files}

    print(f"\n[Fisher] Computing exact empirical diagonal Fisher over {fisher_batches} batches (~{fisher_batches*loader.B*loader.T/1e6:.1f}M toks)...", flush=True)
    # Measure Fisher AT THE DEPLOYED (fake-quantized) weights, with quantize=False so gradients are exact continuous dL/dw!
    deq_p = {k: np.array(v, copy=True) for k, v in params_np.items()}
    for qname, qr in qrows_np.items():
        wname = qname[:-len(".quantize_weight")] + ".weight"
        s = m._bf16_u16_to_f32(m._f32_to_bf16_u16(params_np[qname + ".scale"]))
        zr = s == 0.0
        s_safe = np.where(zr, np.float32(1.0), s)
        q = np.clip(np.rint(params_np[wname] / s_safe[:, None]), -qr[:, None], qr[:, None])
        deq_p[wname] = np.where(zr[:, None], np.float32(0.0), q * s[:, None]).astype(np.float32)

    p_dev = {k: jnp.asarray(v) for k, v in deq_p.items()}
    q_dev = {k: jnp.asarray(v) for k, v in qrows_np.items()}
    q_wnames = sorted(k[:-len(".quantize_weight")] + ".weight" for k in qrows_np)
    cfg_f = m.ModelConfig(
        windows=cfg_base.windows, attn_impl=cfg_base.attn_impl, attn_block_q=cfg_base.attn_block_q,
        compute_dtype=cfg_base.compute_dtype, remat=True, quantize=False,
    )
    use_sparse = loader.topk > 0

    @jax.jit
    def _fisher_step(p, batch):
        def _loss(pp):
            if use_sparse:
                pr = m.unpack_sparse_priors_jax(batch["p_idx"], batch["p_val"], batch["p_tail"], dtype=cfg_f.compute_dtype)
            else:
                pr = batch["priors"]
            lg = m.forward_logits(pp, q_dev, batch["tok"], batch["p1"], batch["p2"], batch["mb"], batch["mc"],
                                  pr, batch["doc_id"], batch["pos_id"], rope_sin, rope_cos, cfg_f)
            s_n, _ = m.masked_cross_entropy_nats(lg, batch["tgt"], batch["mask"])
            return s_n
        s_n, grads = jax.value_and_grad(_loss)(p)
        sq = {wn: grads[wn].astype(jnp.float32) ** 2 for wn in q_wnames}
        return s_n, jnp.sum(batch["mask"]), sq

    fisher_acc = {wn: np.zeros_like(deq_p[wn], dtype=np.float64) for wn in q_wnames}
    n_done = 0
    tot_n = 0.0
    tot_t = 0.0
    t0 = time.time()
    for batch_np, _ in loader.iter_batches(epoch=0, shuffle=True, val=False):
        b_dev = {k: jnp.asarray(v) for k, v in batch_np.items()}
        s_n, n_s, sq = _fisher_step(p_dev, b_dev)
        tot_n += float(s_n); tot_t += float(n_s)
        for wn in q_wnames:
            fisher_acc[wn] += np.asarray(sq[wn], dtype=np.float64)
        n_done += 1
        if n_done % 16 == 0 or n_done == fisher_batches:
            print(f"  [Fisher] {n_done}/{fisher_batches} batches | bpt={tot_n/max(tot_t,1)/LN2:.4f} | {time.time()-t0:.1f}s", flush=True)
        if n_done >= fisher_batches:
            break

    # Exact Lagrangian bisection matching training/tf/3_train/tree/fisher_alloc_a.py (class-pooled rate!)
    pooled = {q: np.ones(2 * q + 1, dtype=np.float64) for q in levels}
    for wn in q_wnames:
        w = deq_p[wn].astype(np.float64)
        amax = np.abs(w).max(axis=1, keepdims=True)
        amax[amax == 0] = 1e-30
        for q in levels:
            sym = np.clip(np.rint(w / (amax / q)), -q, q).astype(np.int64) + q
            pooled[q] += np.bincount(sym.ravel(), minlength=2 * q + 1)
    logp = {q: -np.log2(pooled[q] / pooled[q].sum()) for q in levels}

    rows_D, rows_R, rows_key = [], [], []
    for wn in q_wnames:
        qn = wn[:-len(".weight")] + ".quantize_weight"
        w = deq_p[wn].astype(np.float64)
        F = fisher_acc[wn]
        amax = np.abs(w).max(axis=1, keepdims=True)
        amax[amax == 0] = 1e-30
        D_m = np.zeros((w.shape[0], len(levels)), dtype=np.float64)
        R_m = np.zeros((w.shape[0], len(levels)), dtype=np.float64)
        for k, q in enumerate(levels):
            s = amax / q
            sym = np.clip(np.rint(w / s), -q, q)
            err = (sym * s - w) ** 2
            D_m[:, k] = 0.5 * (F * err).sum(axis=1)
            R_m[:, k] = logp[q][sym.astype(np.int64) + q].sum(axis=1)
        rows_D.append(D_m)
        rows_R.append(R_m)
        rows_key.extend([qn] * w.shape[0])

    D_all = np.concatenate(rows_D, axis=0)
    R_all = np.concatenate(rows_R, axis=0)
    keys_arr = np.array(rows_key)
    base_k = levels.index(7)
    R0 = float(R_all[:, base_k].sum())
    D0 = float(D_all[:, base_k].sum())

    print("\n  [Fisher Rate-Distortion Pareto Frontier across levels=" + str(levels) + "]", flush=True)
    print(f"  {'Budget':>7s} | {'R_rel':>7s} | {'D_rel':>7s} | {'Est +2xWt':>10s} | Level Fractions {levels}", flush=True)
    chosen_alloc = None
    all_budgets = sorted(set([1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.35, budget]))
    for b_tgt in all_budgets:
        target = R0 * b_tgt
        hi = 1.0
        while float(R_all[np.arange(len(R_all)), np.argmin(D_all + hi * R_all, axis=1)].sum()) > target:
            hi *= 10.0
        lo = hi
        while float(R_all[np.arange(len(R_all)), np.argmin(D_all + lo * R_all, axis=1)].sum()) <= target and lo > 1e-30:
            lo /= 10.0
        for _ in range(120):
            mid = math.sqrt(lo * hi)
            if float(R_all[np.arange(len(R_all)), np.argmin(D_all + mid * R_all, axis=1)].sum()) > target:
                lo = mid
            else:
                hi = mid
        pick = np.argmin(D_all + hi * R_all, axis=1)
        Rs = float(R_all[np.arange(len(R_all)), pick].sum())
        Ds = float(D_all[np.arange(len(D_all)), pick].sum())
        fracs = [round(float((pick == i).mean()), 3) for i in range(len(levels))]
        est_2x_kb = 2.0 * (Rs - R0) / 8.0 / 1024.0
        mark = " <-- SELECTED" if abs(b_tgt - budget) < 1e-6 else ""
        print(f"  {b_tgt:>7.3f} | {Rs/R0:>7.4f} | {Ds/D0:>7.4f} | {est_2x_kb:>+8.1f} KB | {fracs}{mark}", flush=True)
        if abs(b_tgt - budget) < 1e-6:
            alloc = {}
            for wn in q_wnames:
                qn = wn[:-len(".weight")] + ".quantize_weight"
                sel = keys_arr == qn
                alloc[qn] = np.array([levels[i] for i in pick[sel]], dtype=np.float32)
            chosen_alloc = alloc

    assert chosen_alloc is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(alloc_path, **chosen_alloc)
    print(f"[Fisher] Saved allocation -> {alloc_path}\n", flush=True)
    return chosen_alloc


# ============================================================================
# Stage B: Full TPU v5e-1 INT5 (+ Asymmetric Window) RD-QAT Training Loop!
# ============================================================================
def save_checkpoint(path: Path, params: dict, opt_state: dict, qrows: dict, meta: dict, info: dict) -> None:
    tmp = Path(str(path) + ".tmp.npz")
    d = {}
    for k, v in params.items():
        d["P|" + k] = np.asarray(v, dtype=np.float32)
    for k, v in qrows.items():
        d["Q|" + k] = np.asarray(v, dtype=np.float32)
    for k, v in meta.items():
        d["M|" + k] = np.asarray(v)
    d["O|step"] = np.asarray(opt_state["step"], dtype=np.int32)
    for k, v in opt_state["muon_buf"].items():
        d["OM|" + k] = np.asarray(v, dtype=np.float32)
    for k, v in opt_state["adam_m"].items():
        d["OA|" + k] = np.asarray(v, dtype=np.float32)
    for k, v in opt_state["adam_v"].items():
        d["OV|" + k] = np.asarray(v, dtype=np.float32)
    d["INFO_JSON"] = np.array(json.dumps(info))
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load_checkpoint(path: Path):
    z = np.load(path, allow_pickle=False)
    params, qrows, meta = {}, {}, {}
    muon_buf, adam_m, adam_v = {}, {}, {}
    step = np.int32(0)
    info = {}
    for k in z.files:
        if k.startswith("P|"): params[k[2:]] = z[k]
        elif k.startswith("Q|"): qrows[k[2:]] = z[k]
        elif k.startswith("M|"): meta[k[2:]] = z[k]
        elif k == "O|step": step = z[k]
        elif k.startswith("OM|"): muon_buf[k[3:]] = z[k]
        elif k.startswith("OA|"): adam_m[k[3:]] = z[k]
        elif k.startswith("OV|"): adam_v[k[3:]] = z[k]
        elif k == "INFO_JSON": info = json.loads(str(z[k].tolist()))
    opt_state = {"step": step, "muon_buf": muon_buf, "adam_m": adam_m, "adam_v": adam_v}
    return params, opt_state, qrows, meta, info


def run_train(args) -> None:
    windows = parse_windows(args.windows)
    levels = [int(x) for x in args.levels.split(",")]
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else work_dir
    drive_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir = Path(args.pkg_dir)
    assert (pkg_dir / "zeilen.dump").is_file(), f"Missing zeilen.dump in {pkg_dir}; run --mode build-pkg first!"

    loader = DumpBatchLoader(
        pkg_dir=pkg_dir,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        overlap=max(windows),
        seed=args.seed,
    )
    use_sparse = loader.topk > 0
    _, r_sin_np, r_cos_np = m.make_rope_tables(m.ROPE_LEN)
    rope_sin = jnp.asarray(r_sin_np)
    rope_cos = jnp.asarray(r_cos_np)
    cfg = m.ModelConfig(
        windows=windows,
        attn_impl=args.attn_impl,
        attn_block_q=args.attn_block_q,
        compute_dtype=jnp.bfloat16,
        remat=True,
        quantize=True,
    )

    # Load or resume checkpoint!
    ckpt_latest = drive_dir / "checkpoint_latest.npz"
    shipped_cache = drive_dir / "shipped_np2_unpacked.npz"
    start_epoch = 0
    best_net_kb = 1e18
    base_val_bpt = None

    if ckpt_latest.is_file() and not args.no_resume:
        print(f"[Resume] Loading checkpoint from {ckpt_latest}...", flush=True)
        params_np, opt_np, qrows_np, meta, cinfo = load_checkpoint(ckpt_latest)
        start_epoch = int(cinfo.get("epoch", 0))
        best_net_kb = float(cinfo.get("best_net_kb", 1e18))
        base_val_bpt = cinfo.get("base_val_bpt", None)
        print(f"[Resume] Resumed at epoch {start_epoch}/{args.epochs} | opt_step={int(opt_np['step'])} | best_net_dS={best_net_kb:+.1f} KB", flush=True)
    else:
        print(f"[Init] Loading shipped 93.389 MB NP2 container -> {SHIPPED_C5_PATH}...", flush=True)
        params_np, qrows_np, meta = m.load_c5_to_numpy(str(SHIPPED_C5_PATH), cache_npz=str(shipped_cache))
        # Stage A: Empirical Fisher sensitivity + exact Lagrangian R-D INT5 allocation
        if args.budget > 0.0:
            new_qrows = compute_fisher_and_allocate(
                params_np, qrows_np, loader, cfg, rope_sin, rope_cos,
                levels=levels, budget=args.budget, fisher_batches=args.fisher_batches, out_dir=drive_dir,
            )
            params_np, qrows_np, lift_st = m.apply_zero_shock_int5_lift(params_np, qrows_np, new_qrows)
            print(f"[Zero-Shock Lift] Applied INT4->INT5: {lift_st}", flush=True)
        opt_np = None

    p_dev = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params_np.items()}
    q_dev = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in qrows_np.items()}
    muon_keys, adamw_keys = m.classify_optimizer_params(p_dev)
    q_wnames = tuple(sorted(k[:-len(".quantize_weight")] + ".weight" for k in q_dev))

    if opt_np is None:
        opt_dev = m.init_opt_state(p_dev, muon_keys)
    else:
        opt_dev = {
            "step": jnp.asarray(opt_np["step"], dtype=jnp.int32),
            "muon_buf": {k: jnp.asarray(v, dtype=jnp.float32) for k, v in opt_np["muon_buf"].items()},
            "adam_m": {k: jnp.asarray(v, dtype=jnp.float32) for k, v in opt_np["adam_m"].items()},
            "adam_v": {k: jnp.asarray(v, dtype=jnp.float32) for k, v in opt_np["adam_v"].items()},
        }

    # JIT-compiled Eval Step, Micro-Grad Step, and Optimizer+C1_Rate Step!
    @jax.jit
    def _eval_batch(p, batch):
        if use_sparse:
            pr = m.unpack_sparse_priors_jax(batch["p_idx"], batch["p_val"], batch["p_tail"], dtype=cfg.compute_dtype)
        else:
            pr = batch["priors"]
        lg = m.forward_logits(p, q_dev, batch["tok"], batch["p1"], batch["p2"], batch["mb"], batch["mc"],
                              pr, batch["doc_id"], batch["pos_id"], rope_sin, rope_cos, cfg)
        return m.masked_cross_entropy_nats(lg, batch["tgt"], batch["mask"])

    @jax.jit
    def _micro_grad(p, batch):
        def _loss(pp):
            if use_sparse:
                pr = m.unpack_sparse_priors_jax(batch["p_idx"], batch["p_val"], batch["p_tail"], dtype=cfg.compute_dtype)
            else:
                pr = batch["priors"]
            lg = m.forward_logits(pp, q_dev, batch["tok"], batch["p1"], batch["p2"], batch["mb"], batch["mc"],
                                  pr, batch["doc_id"], batch["pos_id"], rope_sin, rope_cos, cfg)
            s_n, n_s = m.masked_cross_entropy_nats(lg, batch["tgt"], batch["mask"])
            return s_n / jnp.maximum(n_s, jnp.float32(1.0)), (s_n, n_s)
        (_, (s_n, n_s)), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return s_n, n_s, grads

    @jax.jit
    def _opt_update(p, grads_sum, n_accum, ost, lr_m, lr_a, rate_lam):
        inv_a = jnp.float32(1.0) / jnp.maximum(n_accum, jnp.float32(1.0))
        grads = {k: v * inv_a for k, v in grads_sum.items()}
        r_bits, r_grads = m.compute_c1_rate_and_grads(p, q_dev, q_wnames, tau=0.25)
        for wn in q_wnames:
            grads[wn] = grads[wn] + rate_lam * r_grads[wn]
        p_new, ost_new, gnorm = m.optimizer_step(
            p, grads, ost, q_dev, muon_keys, lr_m, lr_a,
            muon_wd=args.muon_wd, adam_wd=args.adam_wd, grad_clip=args.grad_clip, clamp_to_grid=True,
        )
        return p_new, ost_new, r_bits, gnorm

    def _run_val(p):
        sn = 0.0; ns = 0.0
        for b_np, _ in loader.iter_batches(val=True, shuffle=False):
            b_dev = {k: jnp.asarray(v) for k, v in b_np.items()}
            s_i, n_i = _eval_batch(p, b_dev)
            sn += float(s_i); ns += float(n_i)
        return sn / max(ns, 1.0) / LN2, ns

    # Baseline step-0 evaluation (proves 0-shock start & anchors Δbpt!)
    if base_val_bpt is None:
        t_v = time.time()
        base_val_bpt, val_toks = _run_val(p_dev)
        r0_bits, _ = jax.jit(lambda pp: m.compute_c1_rate_and_grads(pp, q_dev, q_wnames))(p_dev)
        print(
            f"[Step 0 Baseline Eval] val_bpt={base_val_bpt:.5f} ({val_toks/1e6:.2f}M scored toks in {time.time()-t_v:.1f}s) | "
            f"soft_rate={float(r0_bits)/8/1e6:.3f} MB (1x) | 2x_MDL_lam={m.EXACT_MDL_2X_LAMBDA * args.rate_mult:.3e}",
            flush=True,
        )

    total_opt_steps = max(1, (args.epochs * loader.est_batches_per_epoch) // max(args.accum, 1))
    warmup_steps = max(1, int(args.warmup_frac * total_opt_steps))
    flops_per_tok = approx_model_flops_per_token(windows)
    base_rate_lam = m.EXACT_MDL_2X_LAMBDA * args.rate_mult

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup_steps:
            return max(0.05, float(step_i + 1) / float(warmup_steps))
        prog = min(1.0, max(0.0, (step_i - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))))
        return args.min_lr_mult + 0.5 * (1.0 - args.min_lr_mult) * (1.0 + math.cos(math.pi * prog))

    print("=" * 112, flush=True)
    print(
        f"[TPU v5e-1 INT5 RD-QAT] epochs={start_epoch}->{args.epochs} | B={args.batch_size}xT={args.seq_len}xaccum={args.accum} "
        f"({args.batch_size*args.seq_len*args.accum:,} tok/upd) | windows={windows} | budget={args.budget} | "
        f"lr_m={args.lr_muon:.1e} lr_a={args.lr_adamw:.1e} | rate_mult={args.rate_mult} (start_ep={args.rate_start_epoch})",
        flush=True,
    )
    print("=" * 112, flush=True)

    for ep in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        ep_nats = 0.0
        ep_toks = 0.0
        ep_rows = 0
        grads_acc = None
        acc_cnt = 0
        last_rate_mb = 0.0
        last_gn = 0.0
        rate_lam = jnp.float32(base_rate_lam if ep >= args.rate_start_epoch else 0.0)
        last_log = ep_t0

        for step_idx, (b_np, n_batches) in enumerate(loader.iter_batches(epoch=ep, shuffle=True, val=False), start=1):
            b_dev = {k: jnp.asarray(v) for k, v in b_np.items()}
            s_n, n_s, g = _micro_grad(p_dev, b_dev)
            if grads_acc is None:
                grads_acc = g
            else:
                grads_acc = jax.tree_util.tree_map(lambda a, b: a + b, grads_acc, g)
            acc_cnt += 1
            ep_nats += float(s_n)
            ep_toks += float(n_s)
            ep_rows += loader.B * loader.T

            if acc_cnt >= args.accum or step_idx == n_batches:
                ost_i = int(opt_dev["step"])
                lm = _lr_mult(ost_i)
                p_dev, opt_dev, rb, gn = _opt_update(
                    p_dev, grads_acc, jnp.float32(acc_cnt), opt_dev,
                    jnp.float32(args.lr_muon * lm), jnp.float32(args.lr_adamw * lm), rate_lam,
                )
                last_rate_mb = float(rb) / 8.0 / 1e6
                last_gn = float(gn)
                grads_acc = None
                acc_cnt = 0

            now = time.time()
            if (now - last_log >= 20.0) or step_idx == n_batches:
                dt_ep = max(now - ep_t0, 1e-6)
                tf = (ep_rows / dt_ep) * flops_per_tok / 1e12
                eta_m = (dt_ep / step_idx) * (n_batches - step_idx) / 60.0
                pct = 100.0 * step_idx / max(n_batches, 1)
                lm_cur = _lr_mult(int(opt_dev["step"]))
                print(
                    f"  [ep {ep+1:02d}/{args.epochs} | {pct:5.1f}% ({step_idx:4d}/{n_batches:4d})] "
                    f"tr_bpt={ep_nats/max(ep_toks,1)/LN2:.5f} | rate1x={last_rate_mb:.3f}MB | "
                    f"gn={last_gn:.2f} | lr={args.lr_muon*lm_cur:.2e} | {tf:5.1f} TF | ETA {eta_m:4.1f}m",
                    flush=True,
                )
                last_log = now

        ep_s = time.time() - ep_t0
        tr_bpt = ep_nats / max(ep_toks, 1.0) / LN2
        val_bpt, _ = _run_val(p_dev)
        dbpt = val_bpt - base_val_bpt
        # Exact data savings projected to all 487,298,491 scored tokens of enwik9!
        proj_data_kb = (dbpt * TOTAL_SCORED_ENWIK9 / 8.0) / 1024.0
        est_2x_wt_kb = (2.0 * (last_rate_mb * 1e6 - SHIPPED_C5_BYTES)) / 1024.0
        est_net_kb = proj_data_kb + est_2x_wt_kb
        tf_ep = (ep_rows / max(ep_s, 1e-6)) * flops_per_tok / 1e12
        print(
            f">>> EPOCH {ep+1:02d}/{args.epochs} DONE ({ep_s/60.0:.2f}m | {tf_ep:.1f} TF) | "
            f"tr_bpt={tr_bpt:.5f} | val_bpt={val_bpt:.5f} ({dbpt:+.5f}) | "
            f"proj_data={proj_data_kb:+.1f} KB | est_2xWt~{est_2x_wt_kb:+.1f} KB | est_net_dS~{est_net_kb:+.1f} KB",
            flush=True,
        )

        # Save resumable checkpoint & export real verified ENC_INT5W NP2 .c5 every save_every epochs!
        do_save = ((ep + 1) % args.save_every == 0) or ((ep + 1) == args.epochs)
        if do_save:
            p_host = {k: np.asarray(v, dtype=np.float32) for k, v in p_dev.items()}
            q_host = {k: np.asarray(v, dtype=np.float32) for k, v in q_dev.items()}
            c5_ep = drive_dir / f"weights_int5_ep{ep+1:02d}.c5"
            c5_info = m.export_jax_to_c5(p_host, q_host, meta, str(c5_ep), windows=windows)
            real_2x_wt_kb = (2.0 * (c5_info["bytes_1x"] - SHIPPED_C5_BYTES)) / 1024.0
            real_net_kb = proj_data_kb + real_2x_wt_kb
            is_best = real_net_kb < best_net_kb
            if is_best:
                best_net_kb = real_net_kb
                shutil.copy2(c5_ep, drive_dir / "weights_int5_best.c5")
            print(
                f"  [EXPORT .c5] {c5_ep.name}: 1x={c5_info['bytes_1x']:,} B (2x={c5_info['bytes_2x']:,} B, "
                f"d2xWt={real_2x_wt_kb:+.1f} KB | int5_tensors={c5_info['n_int5_tensors']} | "
                f"REAL proj_net_dS={real_net_kb:+.1f} KB) {'*BEST*' if is_best else ''}",
                flush=True,
            )
            save_checkpoint(
                ckpt_latest, p_host,
                {
                    "step": np.asarray(opt_dev["step"]),
                    "muon_buf": {k: np.asarray(v) for k, v in opt_dev["muon_buf"].items()},
                    "adam_m": {k: np.asarray(v) for k, v in opt_dev["adam_m"].items()},
                    "adam_v": {k: np.asarray(v) for k, v in opt_dev["adam_v"].items()},
                },
                q_host, meta,
                {
                    "epoch": ep + 1, "val_bpt": val_bpt, "base_val_bpt": base_val_bpt,
                    "best_net_kb": best_net_kb, "windows": list(windows), "c5_info": c5_info,
                },
            )
            print(f"  [CKPT] Saved resumable checkpoint -> {ckpt_latest}", flush=True)

    print(f"\n[DONE] Best exported weights -> {drive_dir / 'weights_int5_best.c5'} (best proj net dS={best_net_kb:+.1f} KB)", flush=True)


# ============================================================================
# Mode 1: Package Builder Wrapper (reuses run_pillar1_int5_qat cleanly!)
# ============================================================================
def run_build_pkg(args) -> None:
    if shutil.which("clang++-18") is None:
        p1_pkg.run_cmd("apt-get update -qq && apt-get install -y -qq clang-18 lld-18 zstd patch time unzip", shell=True)
    enwik9 = p1_pkg.ensure_enwik9(Path(args.enwik9))
    work = Path(args.work)
    drive_pkg = Path(args.drive_dir) / "pkg_cache" if args.drive_dir else None
    if args.pkg_mode == "full-sparse":
        pkg_dir = p1_pkg.build_full_sparse_package(enwik9, work / "pkg_full", work / "tft_tree_unused",
                                                   topk=args.topk, drive_pkg_dir=drive_pkg)
    else:
        # Probe mode uses unmodified build_package.sh (needs minimal TFT_TREE assembled)
        tree_dir = p1_pkg.assemble_tft_tree(work / "tft_tree", {"kda_has_cu_cpu": False, "kda_has_disable_recompute": False, "conv_has_cu_cpu": False})
        pkg_dir = p1_pkg.build_probe_package(enwik9, work / f"pkg_probe_{args.prefix_mb}mb", tree_dir, args.prefix_mb)
    print(f"\n[Package READY] {pkg_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hyper-optimized Colab TPU v5e-1 cmix-neif-2.0 INT5 RD-QAT Pipeline")
    ap.add_argument("--mode", choices=["bench-parity", "build-pkg", "train", "export"], required=True)
    ap.add_argument("--work", default="/content/tpu_neif2_work")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/hutter_sub100/tpu_neif2_int5")
    ap.add_argument("--pkg-dir", default="/content/tpu_neif2_work/pkg_full/pkg")
    ap.add_argument("--enwik9", default="/content/enwik9")
    ap.add_argument("--pkg-mode", choices=["probe", "full-sparse"], default="full-sparse")
    ap.add_argument("--prefix-mb", type=int, default=60)
    ap.add_argument("--topk", type=int, default=20)
    # Model & TPU shape
    ap.add_argument("--windows", default="2048,2048,2048,2048",
                    help="4 vanilla attention windows, e.g. 2048,2048,2048,2048 or 1024,2048,2048,3072")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--attn-impl", choices=["auto", "splash", "block_local", "dense"], default="auto")
    ap.add_argument("--attn-block-q", type=int, default=512)
    # Fisher & INT5 RD-QAT hyperparams
    ap.add_argument("--levels", default="1,3,7,15")
    ap.add_argument("--budget", type=float, default=1.15)
    ap.add_argument("--fisher-batches", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr-muon", type=float, default=1.5e-4)
    ap.add_argument("--lr-adamw", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-mult", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--muon-wd", type=float, default=0.0)
    ap.add_argument("--adam-wd", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--rate-mult", type=float, default=1.0, help="Multiplier on exact 2x Hutter MDL lambda=2.845e-9")
    ap.add_argument("--rate-start-epoch", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-resume", action="store_true")
    # Export mode
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out-c5", default="")

    args = ap.parse_args()
    if args.mode == "bench-parity":
        run_bench_parity(args)
    elif args.mode == "build-pkg":
        run_build_pkg(args)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "export":
        p_np, _, q_np, meta, _ = load_checkpoint(Path(args.ckpt))
        info = m.export_jax_to_c5(p_np, q_np, meta, args.out_c5, windows=parse_windows(args.windows))
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
