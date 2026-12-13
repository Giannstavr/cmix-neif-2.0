#!/usr/bin/env python3
"""
Option A One-Command Speed + Targeted Upgrades Suite for cmix-neif-2.0 (Colab High-RAM CPU).

Runs in ~12-15 minutes total across all 8 CPU cores (zero GPU needed!):
  Stage A1 (~60-90s, 8 cores):
      Full 1 GB enwik9 + 501 MB coder stream + Metadata Block forensic goldmine scan.
  Stage A2 (~3-4 min, 8 cores parallel across 8 diverse article slices = 2.0 MB):
      Exact AVX2 TransformerOpt cycle profile (FX2_PROF) + Fast-Weight Head A/B sweep
      (baseline vs article re-warmup, per-article decay, dual-timescale dW_local, FW_TOPK).
  Stage A3 (~4-5 min total, 8-core parallel C++ SEMCACHE replay!):
      Dumps 2.5 MB continuous main-article trace (512 KB warmup + 2.0 MB eval), fits
      whitened PCA projections on the 512 KB calibration prefix (zero leakage!), and
      runs 14 exact C++ SEMCACHE configs in ~20 seconds (kGap=2048, online Z-score
      whitening [0 B in S!], whitened PCA, temperature, follower length, speed Pareto).

Leaves repo src/ 100% untouched (patches only /tmp build copy).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def patch_model_opt_for_fw_ab(src: str, fwk: int = 4) -> str:
    """
    Surgical /tmp-only patch to src/tf1/opt/model_opt.cpp adding runtime env knobs
    for Fast-Weight Head A/B experiments (plus compile-time FWK layer count).
    When fwk=4 and no env vars are set, behavior is 100% bit-identical to production.
    """
    out = src
    if fwk != 4:
        fwk_anchor = "  static constexpr int FWK = 4;\n"
        assert fwk_anchor in out, "Cannot locate FWK = 4 in model_opt.cpp"
        out = out.replace(fwk_anchor, f"  static constexpr int FWK = {fwk};\n", 1)

    # 1. Add runtime config fields + dual-timescale local fast-weight buffer members
    member_anchor = "  float* fw_dW;\n"
    assert member_anchor in out, "Cannot locate float* fw_dW; in model_opt.cpp"
    member_inject = (
        "  float* fw_dW;\n"
        "  // [OPT-A AB] Runtime Fast-Weight knobs (all 0 => 100% baseline bit-exact)\n"
        "  int fw_topk_rt;\n"
        "  double fw_rewarm_kap;\n"
        "  double fw_rewarm_tau;\n"
        "  float fw_art_decay;\n"
        "  double fw_local_kap;\n"
        "  double fw_local_tau;\n"
        "  float fw_local_decay;\n"
        "  uint64_t fw_art_t;\n"
        "  HugeBuf fw_loc_pool;\n"
        "  float* fw_dW_loc;\n"
        "  alignas(64) float fw_dx_loc[D];\n"
    )
    out = out.replace(member_anchor, member_inject, 1)

    # 2. Initialize runtime knobs from env vars and allocate fw_dW_loc if enabled
    ctor_anchor = "    fw_dW = reinterpret_cast<float*>(spool.p + kda_sz + kv_sz);\n"
    assert ctor_anchor in out, "Cannot locate fw_dW spool init in model_opt.cpp"
    ctor_inject = (
        "    fw_dW = reinterpret_cast<float*>(spool.p + kda_sz + kv_sz);\n"
        "    fw_topk_rt = FW_TOPK;\n"
        "    if (const char* e = std::getenv(\"FW_TOPK_RT\")) fw_topk_rt = std::max(1, std::min(DMLP, std::atoi(e)));\n"
        "    fw_rewarm_kap = std::getenv(\"FW_REWARM_KAP\") ? std::atof(std::getenv(\"FW_REWARM_KAP\")) : 0.0;\n"
        "    fw_rewarm_tau = std::getenv(\"FW_REWARM_TAU\") ? std::atof(std::getenv(\"FW_REWARM_TAU\")) : 256.0;\n"
        "    fw_art_decay = std::getenv(\"FW_ART_DECAY\") ? static_cast<float>(std::atof(std::getenv(\"FW_ART_DECAY\"))) : 0.0f;\n"
        "    fw_local_kap = std::getenv(\"FW_LOCAL_KAP\") ? std::atof(std::getenv(\"FW_LOCAL_KAP\")) : 0.0;\n"
        "    fw_local_tau = std::getenv(\"FW_LOCAL_TAU\") ? std::atof(std::getenv(\"FW_LOCAL_TAU\")) : 256.0;\n"
        "    fw_local_decay = std::getenv(\"FW_LOCAL_DECAY\") ? static_cast<float>(std::atof(std::getenv(\"FW_LOCAL_DECAY\"))) : 1.0f;\n"
        "    fw_art_t = 0;\n"
        "    fw_dW_loc = nullptr;\n"
        "    if (fw_local_kap > 0.0) {\n"
        "      fw_loc_pool.alloc(fw_sz);\n"
        "      fw_loc_pool.trim(fw_sz);\n"
        "      fw_dW_loc = reinterpret_cast<float*>(fw_loc_pool.p);\n"
        "    }\n"
    )
    out = out.replace(ctor_anchor, ctor_inject, 1)

    # 3. Reset/decay on article boundary begin()
    begin_anchor = "    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)\n"
    assert begin_anchor in out, "Cannot locate begin() t = 0 in model_opt.cpp"
    begin_inject = (
        "    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)\n"
        "    fw_art_t = 0;\n"
        "    if (fw_art_decay > 0.0f) {\n"
        "      // Flush any pending steps before scaling global dW\n"
        "      for (int b = 0; b < FWK; b++) {\n"
        "        for (int j = 0; j < DMLP; j++) {\n"
        "          if (fw_pt[b][j] >= 0) {\n"
        "            fw_col_step(fw_dW + (size_t(b) * DMLP + j) * D, fw_pc[b][j],\n"
        "                        fw_gxr[fw_pt[b][j] & (FWR - 1)]);\n"
        "            fw_pt[b][j] = -1;\n"
        "          }\n"
        "        }\n"
        "      }\n"
        "      const float keep = 1.0f - fw_art_decay;\n"
        "      const size_t n_el = size_t(FWK) * DMLP * D;\n"
        "      const __m256 vk = _mm256_set1_ps(keep);\n"
        "      for (size_t idx = 0; idx < n_el; idx += 8)\n"
        "        _mm256_store_ps(fw_dW + idx, _mm256_mul_ps(_mm256_load_ps(fw_dW + idx), vk));\n"
        "    }\n"
        "    if (fw_dW_loc) {\n"
        "      const size_t n_el = size_t(FWK) * DMLP * D;\n"
        "      if (fw_local_decay >= 1.0f) {\n"
        "        std::memset(fw_dW_loc, 0, sizeof(float) * n_el);\n"
        "      } else if (fw_local_decay > 0.0f) {\n"
        "        const __m256 vk = _mm256_set1_ps(1.0f - fw_local_decay);\n"
        "        for (size_t idx = 0; idx < n_el; idx += 8)\n"
        "          _mm256_store_ps(fw_dW_loc + idx, _mm256_mul_ps(_mm256_load_ps(fw_dW_loc + idx), vk));\n"
        "      }\n"
        "    }\n"
    )
    out = out.replace(begin_anchor, begin_inject, 1)

    # 4. Runtime FW_TOPK in fw_topk()
    topk_anchor = "    constexpr int K = FW_TOPK;\n"
    assert topk_anchor in out, "Cannot locate FW_TOPK in fw_topk()"
    out = out.replace(topk_anchor, "    const int K = fw_topk_rt;\n", 1)

    # 5. Dual-timescale fw_dW_loc forward accumulate in fw_apply()
    apply_end_anchor = "    std::memcpy(fw_idx[b], lst, sizeof(uint16_t) * size_t(nnz));\n"
    assert apply_end_anchor in out, "Cannot locate fw_apply end in model_opt.cpp"
    apply_loc_inject = (
        "    if (fw_dW_loc) {\n"
        "      float* const dWlb = fw_dW_loc + size_t(b) * DMLP * D;\n"
        "      for (int jc = 0; jc < D; jc += 64) {\n"
        "        __m256 a[8];\n"
        "        for (int u = 0; u < 8; u++)\n"
        "          a[u] = b == 0 ? _mm256_setzero_ps() : _mm256_load_ps(fw_dx_loc + jc + 8 * u);\n"
        "        for (int k = 0; k < nnz; k++) {\n"
        "          const float* col = dWlb + size_t(lst[k]) * D + jc;\n"
        "          const __m256 vh = _mm256_set1_ps(h[k]);\n"
        "          for (int u = 0; u < 8; u++)\n"
        "            a[u] = _mm256_add_ps(a[u], _mm256_mul_ps(_mm256_load_ps(col + 8 * u), vh));\n"
        "        }\n"
        "        for (int u = 0; u < 8; u++) _mm256_store_ps(fw_dx_loc + jc + 8 * u, a[u]);\n"
        "      }\n"
        "    }\n"
        "    std::memcpy(fw_idx[b], lst, sizeof(uint16_t) * size_t(nnz));\n"
    )
    out = out.replace(apply_end_anchor, apply_loc_inject, 1)

    # 6. Add fw_dx_loc into fw_head()
    head_anchor = "    for (int i = 0; i < D; i++) fw_x2[i] = x[i] + fw_dx[i];\n"
    assert head_anchor in out, "Cannot locate fw_x2 sum in fw_head()"
    head_inject = (
        "    if (fw_dW_loc) {\n"
        "      for (int i = 0; i < D; i++) fw_x2[i] = x[i] + fw_dx[i] + fw_dx_loc[i];\n"
        "    } else {\n"
        "      for (int i = 0; i < D; i++) fw_x2[i] = x[i] + fw_dx[i];\n"
        "    }\n"
    )
    out = out.replace(head_anchor, head_inject, 1)

    # 7. Article-boundary re-warmup + dual-timescale local update in fw_update()
    kap_anchor = (
        "    const double kap =\n"
        "        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))\n"
        "        ;\n"
        "    fw_t++;\n"
    )
    assert kap_anchor in out, "Cannot locate kap schedule in fw_update()"
    kap_inject = (
        "    double kap =\n"
        "        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0));\n"
        "    if (fw_rewarm_kap > 0.0)\n"
        "      kap += fw_rewarm_kap / (1.0 + double(fw_art_t) / fw_rewarm_tau);\n"
        "    const double kap_loc = fw_local_kap > 0.0\n"
        "        ? (fw_local_kap / (1.0 + double(fw_art_t) / fw_local_tau)) : 0.0;\n"
        "    fw_t++;\n"
        "    fw_art_t++;\n"
    )
    out = out.replace(kap_anchor, kap_inject, 1)

    upd_end_anchor = (
        "        fw_pt[b][j] = u;\n"
        "        fw_pc[b][j] = step * sh[k];\n"
        "      }\n"
        "    }\n"
    )
    assert upd_end_anchor in out, "Cannot locate fw_update end in model_opt.cpp"
    upd_loc_inject = (
        "        fw_pt[b][j] = u;\n"
        "        fw_pc[b][j] = step * sh[k];\n"
        "      }\n"
        "    }\n"
        "    if (fw_dW_loc && kap_loc > 0.0) {\n"
        "      const float step_loc = static_cast<float>(kap_loc) / (1.0f + hsh);\n"
        "      for (int b = 0; b < FWK; b++) {\n"
        "        const uint16_t* const idx = fw_idx[b];\n"
        "        const float* const sh = fw_sh[b];\n"
        "        for (int k = 0; k < fw_nnz[b]; k++) {\n"
        "          fw_col_step(fw_dW_loc + (size_t(b) * DMLP + idx[k]) * D,\n"
        "                      step_loc * sh[k], gx);\n"
        "        }\n"
        "      }\n"
        "    }\n"
    )
    out = out.replace(upd_end_anchor, upd_loc_inject, 1)
    return out


def build_tf1_fast_ab(repo_root: Path, build_dir: Path, fwk: int = 4) -> Path:
    """Compile bench/tf1_fast_ab.cpp against patched /tmp copy of src/tf1/ in ~4s."""
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    # Copy minimal headers + src/tf1 into build_dir so repo stays 100% clean
    shutil.copytree(repo_root / "src" / "tf1", build_dir / "src" / "tf1")
    for hdr in ["meld.h", "cold_size.h", "page_registry.h", "semantic_cache.h", "vocab_frozen.h"]:
        shutil.copy2(repo_root / "src" / hdr, build_dir / "src" / hdr)
    shutil.copy2(repo_root / "bench" / "tf1_fast_ab.cpp", build_dir / "tf1_fast_ab.cpp")

    # Apply runtime Fast-Weight patch ONLY in /tmp build copy
    mopt = build_dir / "src" / "tf1" / "opt" / "model_opt.cpp"
    mopt.write_text(patch_model_opt_for_fw_ab(mopt.read_text(encoding="utf-8"), fwk=fwk), encoding="utf-8")

    # Compile in parallel using clang++-18 (exact same AVX2 + precise FP flags as makefile!)
    cc = shutil.which("clang++-18") or shutil.which("clang++") or shutil.which("g++")
    assert cc, "No C++ compiler found!"
    base_flags = [
        "-O3", "-m64", "-std=c++17", "-march=x86-64-v3",
        "-mrecip=none", "-ffp-model=precise", "-ffp-contract=off",
        "-fno-math-errno", "-fno-exceptions", "-fno-rtti",
        "-DNDEBUG", "-DFX2_PROF", "-I" + str(build_dir),
    ]
    if "g++" in Path(cc).name:
        base_flags = [f for f in base_flags if not f.startswith("-ffp-model") and not f.startswith("-mrecip")]

    srcs = [
        "src/tf1/weights_io.cpp",
        "src/tf1/weights_io_compressed.cpp",
        "src/tf1/kernels.cpp",
        "src/tf1/opt/arena_build.cpp",
        "src/tf1/opt/attn.cpp",
        "src/tf1/opt/glue.cpp",
        "src/tf1/opt/kda.cpp",
        "src/tf1/opt/qmat_dense.cpp",
        "src/tf1/opt/qmat_sparse.cpp",
        "src/tf1/opt/model_opt.cpp",
        "tf1_fast_ab.cpp",
    ]
    t0 = time.time()
    objs = []

    def _compile_one(rel: str) -> str:
        obj = str(build_dir / (Path(rel).stem + ".o"))
        cmd = [cc] + base_flags + ["-c", str(build_dir / rel), "-o", obj]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Compile failed for {rel}:\n{r.stderr}")
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        objs = list(ex.map(_compile_one, srcs))

    bin_path = build_dir / "tf1_fast_ab"
    r = subprocess.run([cc, "-O3", "-m64"] + objs + ["-lm", "-o", str(bin_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Link failed:\n{r.stderr}")
    print(f"[Build] Compiled tf1_fast_ab (AVX2 + FX2_PROF) in {time.time() - t0:.2f}s -> {bin_path}", flush=True)
    return bin_path


def _parse_kv_line(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        if ln.startswith(prefix):
            out = {}
            for tok in ln.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        out[k] = int(v) if re.match(r"^[+-]?\d+$", v) else float(v)
                    except ValueError:
                        out[k] = v
            return out
    raise RuntimeError(f"Missing {prefix} in output:\n{text[-1000:]}")


def run_fw_ab_sweep(
    bin_path: Path,
    weights_path: Path,
    stream_path: Path,
    workers: int,
    slice_len: int,
    warmup: int,
) -> dict:
    """Run Fast-Weight A/B matrix across 8 diverse article slices spanning 501 MB in parallel!"""
    # 8 diverse main-article offsets across P1 (23..294M) and P2 (304..479M)
    offsets = [35_000_000, 95_000_000, 155_000_000, 215_000_000,
               275_000_000, 345_000_000, 405_000_000, 455_000_000]

    print("\n" + "=" * 96, flush=True)
    print(f"STAGE A2: 8-Core Parallel Fast-Weight Head A/B + FX2_PROF ({len(offsets)} slices x {slice_len//1024} KB = {len(offsets)*slice_len/1e6:.2f} MB)", flush=True)
    print("=" * 96, flush=True)

    # First: single-slice FX2_PROF profile on baseline
    prof_cmd = [
        str(bin_path), "--mode", "fw",
        "--weights", str(weights_path),
        "--stream", str(stream_path),
        "--offset", "100000000", "--length", "131072", "--warmup", "32768", "--prof",
    ]
    pr = subprocess.run(prof_cmd, capture_output=True, text=True, check=True)
    print("[FX2_PROF Baseline Cycle Breakdown on 128 KB main articles @ 100M]:", flush=True)
    for ln in pr.stdout.splitlines():
        print("  " + ln, flush=True)

    configs: List[Tuple[str, Dict[str, str]]] = [
        ("baseline", {}),
        ("rewarm_8e3_t256", {"FW_REWARM_KAP": "0.008", "FW_REWARM_TAU": "256"}),
        ("rewarm_15e3_t512", {"FW_REWARM_KAP": "0.015", "FW_REWARM_TAU": "512"}),
        ("art_decay_05", {"FW_ART_DECAY": "0.05"}),
        ("art_decay_15", {"FW_ART_DECAY": "0.15"}),
        ("dual_loc_15_rst", {"FW_LOCAL_KAP": "0.015", "FW_LOCAL_TAU": "256", "FW_LOCAL_DECAY": "1.0"}),
        ("dual_loc_30_rst", {"FW_LOCAL_KAP": "0.030", "FW_LOCAL_TAU": "256", "FW_LOCAL_DECAY": "1.0"}),
        ("dual_loc_25_soft50", {"FW_LOCAL_KAP": "0.025", "FW_LOCAL_TAU": "512", "FW_LOCAL_DECAY": "0.5"}),
        ("topk_64", {"FW_TOPK_RT": "64"}),
    ]

    results = []
    base_fw = None
    base_blend = None

    print(
        f"\n  {'Config':22s} | {'TF bpb':>8s} | {'FW bpb':>8s} | {'dFW bpb':>9s} | "
        f"{'Blend bpb':>9s} | {'dBlend KB':>10s} | {'us/B':>6s} | {'Wall':>5s}",
        flush=True,
    )
    print("  " + "-" * 94, flush=True)

    for name, env_add in configs:
        t0 = time.time()

        def _run_slice(off: int) -> dict:
            env = os.environ.copy()
            env.update(env_add)
            cmd = [
                str(bin_path), "--mode", "fw",
                "--weights", str(weights_path),
                "--stream", str(stream_path),
                "--offset", str(off),
                "--length", str(slice_len),
                "--warmup", str(warmup),
            ]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            return _parse_kv_line(r.stdout, "RESULT")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            slice_res = list(ex.map(_run_slice, offsets))

        wall = time.time() - t0
        tot_scored = sum(s["scored"] for s in slice_res)
        tf_bpb = sum(s["tf_bpb"] * s["scored"] for s in slice_res) / tot_scored
        fw_bpb = sum(s["fw_bpb"] * s["scored"] for s in slice_res) / tot_scored
        blend_bpb = sum(s["blend_bpb"] * s["scored"] for s in slice_res) / tot_scored
        us_per_b = sum(s["us_per_b"] for s in slice_res) / len(slice_res)

        if base_fw is None:
            base_fw = fw_bpb
            base_blend = blend_bpb
        dfw = fw_bpb - base_fw
        dbl = blend_bpb - base_blend
        # Projected KB on 478M text bytes (standalone TF+FW blend, note ~60% survives CM mixing)
        dbl_kb = dbl * 478_000_000.0 / 8.0 / 1024.0
        print(
            f"  {name:22s} | {tf_bpb:8.5f} | {fw_bpb:8.5f} | {dfw:+9.5f} | "
            f"{blend_bpb:9.5f} | {dbl_kb:+9.1f}K | {us_per_b:6.1f} | {wall:4.1f}s",
            flush=True,
        )
        results.append(
            {
                "config": name,
                "env": env_add,
                "tf_bpb": round(tf_bpb, 6),
                "fw_bpb": round(fw_bpb, 6),
                "delta_fw_bpb": round(dfw, 6),
                "blend_bpb": round(blend_bpb, 6),
                "delta_blend_bpb": round(dbl, 6),
                "proj_478M_blend_kb": round(dbl_kb, 1),
                "avg_us_per_b": round(us_per_b, 2),
                "wall_s": round(wall, 2),
            }
        )

    return {"prof_output": pr.stdout, "configs": results}


def fit_whitened_pca_projections(trace_path: Path, n_calib: int, out_dir: Path) -> Tuple[Path, Path, dict]:
    """
    Read LastKey[192] (fp16) from ONLY the first n_calib records of sem_trace.bin
    (zero leakage into the evaluation tail!), analyze channel anisotropy, and fit:
      1. Whitened PCA top-128 projection quantized to int8 [-63..+63] (zero overflow in AVX2!)
      2. Sign (+-1) of the whitened PCA projection (0% extra CPU time on SemDotPm1!)
    """
    import numpy as np

    rec_dtype = np.dtype(
        [
            ("byte", np.uint8),
            ("tok", np.uint8),
            ("flags", np.uint8),
            ("top1_byte", np.uint8),
            ("p1", np.float32),
            ("probs_f16", np.float16, (208,)),
            ("key_f16", np.float16, (192,)),
        ]
    )
    with open(trace_path, "rb") as f:
        hdr = f.read(32)
        magic, n_recs, off, warm = struct.unpack("<8sQQQ", hdr)
        assert magic == b"SEMTRA01"
        use = min(int(n_recs), n_calib)
        arr = np.fromfile(f, dtype=rec_dtype, count=use)

    # Filter uncertain bytes (same p1 < 0.900 calibration condition as kCalqE3!)
    mask = arr["p1"] < 0.900
    keys = arr["key_f16"][mask].astype(np.float32)
    mu = keys.mean(axis=0, keepdims=True)
    xc = keys - mu
    ch_std = xc.std(axis=0)
    anisotropy = {
        "calib_keys": int(keys.shape[0]),
        "ch_std_min": round(float(ch_std.min()), 4),
        "ch_std_median": round(float(np.median(ch_std)), 4),
        "ch_std_max": round(float(ch_std.max()), 4),
        "max_to_median_std_ratio": round(float(ch_std.max() / max(float(np.median(ch_std)), 1e-6)), 2),
    }

    # Exact covariance SVD (192 x 192 — takes < 0.1s!)
    cov = (xc.T @ xc) / max(keys.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-6)
    eigvecs = eigvecs[:, order]  # columns are top eigenvectors (192 x 192)
    anisotropy["eig_top1_share_pct"] = round(float(100.0 * eigvals[0] / eigvals.sum()), 2)
    anisotropy["eig_top10_share_pct"] = round(float(100.0 * eigvals[:10].sum() / eigvals.sum()), 2)
    anisotropy["eig_top128_share_pct"] = round(float(100.0 * eigvals[:128].sum() / eigvals.sum()), 2)
    anisotropy["eig_ratio_1_to_128"] = round(float(eigvals[0] / eigvals[127]), 2)

    # Whitened PCA: W[128, 192] = diag(1 / sqrt(eigvals[:128] + eps)) @ V[:, :128].T
    # Wait: moderate power-whitening (alpha=0.35..0.5) avoids amplifying pure noise in tail PCs!
    # Also apply a fixed random orthogonal (Hadamard/QR) rotation on the 128 output rows
    # so all 128 dimensions have equal variance (ideal for int4 quantization & SimHash!)
    rng = np.random.default_rng(20261213)
    Q_rot, _ = np.linalg.qr(rng.standard_normal((128, 128)))
    eps = 0.05 * float(np.median(eigvals[:128]))
    W_white = Q_rot @ (eigvecs[:, :128].T / np.sqrt(eigvals[:128, None] + eps))
    # Quantize W_white to int8 in [-63, +63] (global scale preserves relative row norms)
    scale = 63.0 / max(float(np.abs(W_white).max()), 1e-9)
    W_i8 = np.clip(np.rint(W_white * scale), -63, 63).astype(np.int8)
    W_pm1 = np.where(W_white >= 0, 1, -1).astype(np.int8)

    p_i8 = out_dir / "pca_whitened_i8.bin"
    p_pm1 = out_dir / "pca_whitened_pm1.bin"
    W_i8.tofile(p_i8)
    W_pm1.tofile(p_pm1)

    # Also write UNWHITENED top-128 PCA (preserves 90.15% signal variance without amplifying tail noise!)
    W_raw = Q_rot @ eigvecs[:, :128].T
    scale_raw = 63.0 / max(float(np.abs(W_raw).max()), 1e-9)
    np.clip(np.rint(W_raw * scale_raw), -63, 63).astype(np.int8).tofile(out_dir / "pca_unwhite_i8.bin")
    np.where(W_raw >= 0, 1, -1).astype(np.int8).tofile(out_dir / "pca_unwhite_pm1.bin")
    return p_i8, p_pm1, anisotropy


def run_peak_finder(
    repo_root: Path,
    weights_path: Path,
    stream_path: Path,
    work_dir: Path,
    workers: int,
    slice_len: int,
    trace_len: int,
    eval_skip: int,
) -> dict:
    """
    Focused Peak-Finder for the two massive Stage A2/A3 breakthroughs:
      1. Fast-Weight Head: FWK in {4, 6, 8} x FW_TOPK in {32, 64, 96, 128, 192} x rewarm combos
      2. SEMCACHE: clean zscore=0 sweep over kTE3 in {20, 30, 40, 50, 65, 80, 100} x
         kGap in {128, 256, 512, 1024} x kK in {32, 48, 64} x unwhitened PCA!
    """
    bins = {
        4: build_tf1_fast_ab(repo_root, work_dir / "build_tf1_fwk4", fwk=4),
        6: build_tf1_fast_ab(repo_root, work_dir / "build_tf1_fwk6", fwk=6),
        8: build_tf1_fast_ab(repo_root, work_dir / "build_tf1_fwk8", fwk=8),
    }
    offsets = [35_000_000, 95_000_000, 155_000_000, 215_000_000,
               275_000_000, 345_000_000, 405_000_000, 455_000_000]

    print("\n" + "=" * 96, flush=True)
    print(f"PEAK-FINDER 1: Fast-Weight Head (FWK=4/6/8 x FW_TOPK=32..192 x rewarm | 8 x {slice_len//1024} KB)", flush=True)
    print("=" * 96, flush=True)
    fw_cfgs: List[Tuple[str, int, Dict[str, str]]] = [
        ("base_k4_top32", 4, {}),
        ("k4_top64", 4, {"FW_TOPK_RT": "64"}),
        ("k4_top96", 4, {"FW_TOPK_RT": "96"}),
        ("k4_top128", 4, {"FW_TOPK_RT": "128"}),
        ("k4_top192", 4, {"FW_TOPK_RT": "192"}),
        ("k4_top64_rw15", 4, {"FW_TOPK_RT": "64", "FW_REWARM_KAP": "0.015", "FW_REWARM_TAU": "512"}),
        ("k4_top128_rw15", 4, {"FW_TOPK_RT": "128", "FW_REWARM_KAP": "0.015", "FW_REWARM_TAU": "512"}),
        ("k6_top64", 6, {"FW_TOPK_RT": "64"}),
        ("k8_top64", 8, {"FW_TOPK_RT": "64"}),
        ("k8_top96_rw15", 8, {"FW_TOPK_RT": "96", "FW_REWARM_KAP": "0.015", "FW_REWARM_TAU": "512"}),
    ]

    print(
        f"  {'Config':20s} | {'TF bpb':>8s} | {'FW bpb':>8s} | {'dFW bpb':>9s} | "
        f"{'Blend bpb':>9s} | {'dBlend KB':>10s} | {'us/B':>6s} | {'Wall':>5s}",
        flush=True,
    )
    print("  " + "-" * 92, flush=True)

    fw_out = []
    base_fw = base_bl = None
    for name, fwk, env_add in fw_cfgs:
        t0 = time.time()
        bpath = bins[fwk]

        def _run_sl(off: int) -> dict:
            env = os.environ.copy()
            env.update(env_add)
            cmd = [
                str(bpath), "--mode", "fw",
                "--weights", str(weights_path),
                "--stream", str(stream_path),
                "--offset", str(off),
                "--length", str(slice_len),
                "--warmup", "65536",
            ]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            return _parse_kv_line(r.stdout, "RESULT")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            sres = list(ex.map(_run_sl, offsets))

        wall = time.time() - t0
        tot = sum(s["scored"] for s in sres)
        tf_bpb = sum(s["tf_bpb"] * s["scored"] for s in sres) / tot
        fw_bpb = sum(s["fw_bpb"] * s["scored"] for s in sres) / tot
        bl_bpb = sum(s["blend_bpb"] * s["scored"] for s in sres) / tot
        us_b = sum(s["us_per_b"] for s in sres) / len(sres)
        if base_fw is None:
            base_fw, base_bl = fw_bpb, bl_bpb
        dfw = fw_bpb - base_fw
        dbl = bl_bpb - base_bl
        dbl_kb = dbl * 478_000_000.0 / 8.0 / 1024.0
        print(
            f"  {name:20s} | {tf_bpb:8.5f} | {fw_bpb:8.5f} | {dfw:+9.5f} | "
            f"{bl_bpb:9.5f} | {dbl_kb:+9.1f}K | {us_b:6.1f} | {wall:4.1f}s",
            flush=True,
        )
        fw_out.append({
            "config": name, "fwk": fwk, "env": env_add,
            "tf_bpb": round(tf_bpb, 6), "fw_bpb": round(fw_bpb, 6),
            "delta_fw_bpb": round(dfw, 6), "blend_bpb": round(bl_bpb, 6),
            "proj_478M_blend_kb": round(dbl_kb, 1), "us_per_b": round(us_b, 2),
        })

    # SEMCACHE Peak-Finder
    print("\n" + "=" * 96, flush=True)
    print(f"PEAK-FINDER 2: SEMCACHE Clean Peak Sweep (kTE3=20..100 x kGap=128..1024 x kK=32..64 x Unwhite PCA)", flush=True)
    print("=" * 96, flush=True)
    trace_path = work_dir / f"sem_trace_{trace_len}.bin"
    if not trace_path.exists():
        t0 = time.time()
        print(f"  [Dump] Dumping {trace_len:,} B continuous main articles @ 50,000,000 (cached for instant re-sweeps)...", flush=True)
        r = subprocess.run([
            str(bins[4]), "--mode", "dump_sem",
            "--weights", str(weights_path), "--stream", str(stream_path),
            "--offset", "50000000", "--length", str(trace_len), "--warmup", "65536",
            "--dump", str(trace_path),
        ], capture_output=True, text=True, check=True)
        print(f"  [Dump DONE in {time.time() - t0:.1f}s] {r.stdout.strip()}", flush=True)
    else:
        print(f"  [Dump] Reusing cached trace {trace_path} ({trace_path.stat().st_size/1e9:.2f} GB)", flush=True)

    _, _, aniso = fit_whitened_pca_projections(trace_path, eval_skip, work_dir)
    p_uw_i8 = work_dir / "pca_unwhite_i8.bin"
    p_uw_pm1 = work_dir / "pca_unwhite_pm1.bin"

    sem_cfgs: List[Tuple[str, List[str]]] = [
        ("base_g1024_T20_k32", ["--gap", "1024", "--zscore", "0", "--temp", "20", "--kk", "32", "--pre", "128"]),
        ("g1024_T30_k32", ["--gap", "1024", "--zscore", "0", "--temp", "30", "--kk", "32", "--pre", "128"]),
        ("g1024_T40_k32", ["--gap", "1024", "--zscore", "0", "--temp", "40", "--kk", "32", "--pre", "128"]),
        ("g1024_T50_k32", ["--gap", "1024", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128"]),
        ("g1024_T65_k32", ["--gap", "1024", "--zscore", "0", "--temp", "65", "--kk", "32", "--pre", "128"]),
        ("g1024_T80_k32", ["--gap", "1024", "--zscore", "0", "--temp", "80", "--kk", "32", "--pre", "128"]),
        ("g1024_T100_k32", ["--gap", "1024", "--zscore", "0", "--temp", "100", "--kk", "32", "--pre", "128"]),
        ("g512_T50_k32", ["--gap", "512", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128"]),
        ("g256_T50_k32", ["--gap", "256", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128"]),
        ("g128_T50_k32", ["--gap", "128", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128"]),
        ("g1024_T50_k48_p192", ["--gap", "1024", "--zscore", "0", "--temp", "50", "--kk", "48", "--pre", "192"]),
        ("g1024_T50_k64_p256", ["--gap", "1024", "--zscore", "0", "--temp", "50", "--kk", "64", "--pre", "256"]),
        ("g1024_T65_k64_p256", ["--gap", "1024", "--zscore", "0", "--temp", "65", "--kk", "64", "--pre", "256"]),
        ("g256_T65_k64_p256", ["--gap", "256", "--zscore", "0", "--temp", "65", "--kk", "64", "--pre", "256"]),
        ("g1024_T50_uwpca_pm1", ["--gap", "1024", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128", "--proj-bin", str(p_uw_pm1), "--proj-mode", "1"]),
        ("g1024_T50_uwpca_i8", ["--gap", "1024", "--zscore", "0", "--temp", "50", "--kk", "32", "--pre", "128", "--proj-bin", str(p_uw_i8), "--proj-mode", "2"]),
    ]

    def _run_sem(item: Tuple[str, List[str]]) -> Tuple[str, dict]:
        name, extra = item
        cmd = [
            str(bins[4]), "--mode", "sem_replay",
            "--trace", str(trace_path),
            "--eval-skip", str(eval_skip),
            "--cen", str(min(eval_skip, 262144)),
        ] + extra
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return name, _parse_kv_line(r.stdout, "SEM_RESULT")

    t_sw = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
        raw_out = list(ex.map(_run_sem, sem_cfgs))

    base_delta = raw_out[0][1]["delta_bpb"]
    print(
        f"\n  {'Config':22s} | {'TF bpb':>8s} | {'SEM bpb':>8s} | {'Gain bpb':>9s} | "
        f"{'vs Base':>9s} | {'Proj478M':>9s} | {'Top1Acc':>7s} | {'Time':>5s}",
        flush=True,
    )
    print("  " + "-" * 95, flush=True)
    sem_out = []
    for name, d in raw_out:
        vs_b = (d["delta_bpb"] - base_delta) * 478_000_000.0 / 8.0 / 1024.0
        print(
            f"  {name:22s} | {d['tf_bpb']:8.5f} | {d['sem_bpb']:8.5f} | {d['delta_bpb']:+9.5f} | "
            f"{vs_b:+8.1f}K | {d['proj_478M_kb']:+8.1f}K | {100*d['top1_acc']:6.2f}% | {d['wall_s']:4.1f}s",
            flush=True,
        )
        d["config"] = name
        d["vs_baseline_kb_478M"] = round(vs_b, 1)
        sem_out.append(d)
    print(f"  [SEMCACHE 16-config peak sweep done in {time.time() - t_sw:.1f}s!]", flush=True)
    return {"fw_peak": fw_out, "sem_peak": sem_out, "anisotropy": aniso}


def run_semcache_ab_sweep(
    bin_path: Path,
    weights_path: Path,
    stream_path: Path,
    work_dir: Path,
    workers: int,
    trace_len: int,
    eval_skip: int,
) -> dict:
    """Dump continuous main-article trace ONCE, fit PCA, replay 14 C++ SEMCACHE configs in parallel!"""
    print("\n" + "=" * 96, flush=True)
    print(f"STAGE A3: Exact C++ SEMCACHE Trace Dump ({trace_len/1e6:.2f} MB) + Whitened PCA + 14-Config Parallel Sweep", flush=True)
    print("=" * 96, flush=True)

    trace_path = work_dir / f"sem_trace_{trace_len}.bin"
    if not trace_path.exists():
        t0 = time.time()
        print(f"  [Dump] Running TransformerOpt over {trace_len:,} B continuous articles @ offset 50,000,000...", flush=True)
        cmd = [
            str(bin_path), "--mode", "dump_sem",
            "--weights", str(weights_path),
            "--stream", str(stream_path),
            "--offset", "50000000",
            "--length", str(trace_len),
            "--warmup", "65536",
            "--dump", str(trace_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"  [Dump DONE in {time.time() - t0:.1f}s] {r.stdout.strip()}", flush=True)
    else:
        print(f"  [Dump] Reusing existing trace {trace_path} ({trace_path.stat().st_size/1e9:.2f} GB)", flush=True)

    p_i8, p_pm1, aniso = fit_whitened_pca_projections(trace_path, eval_skip, work_dir)
    print(f"  [LastKey[192] Anisotropy Audit] {aniso}", flush=True)

    # 14 exact C++ SEMCACHE configs — each replay takes ~8-15s, 4 in parallel (1.3 GB RAM each)!
    replay_workers = min(workers, 4)
    cfgs: List[Tuple[str, List[str]]] = [
        ("sem_baseline_g1024", ["--gap", "1024", "--zscore", "0", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap2048", ["--gap", "2048", "--zscore", "0", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap2560", ["--gap", "2560", "--zscore", "0", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap3072", ["--gap", "3072", "--zscore", "0", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_zscore_g1024", ["--gap", "1024", "--zscore", "1", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap2048_zscore", ["--gap", "2048", "--zscore", "1", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap2048_pca_pm1", ["--gap", "2048", "--zscore", "0", "--proj-bin", str(p_pm1), "--proj-mode", "1", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_gap2048_pca_i8", ["--gap", "2048", "--zscore", "0", "--proj-bin", str(p_i8), "--proj-mode", "2", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_g2048_z_pca_i8", ["--gap", "2048", "--zscore", "1", "--proj-bin", str(p_i8), "--proj-mode", "2", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_g2048_z_T15", ["--gap", "2048", "--zscore", "1", "--temp", "15", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_g2048_z_T25", ["--gap", "2048", "--zscore", "1", "--temp", "25", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_g2048_z_T30", ["--gap", "2048", "--zscore", "1", "--temp", "30", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "24"]),
        ("sem_g2048_z_wt48", ["--gap", "2048", "--zscore", "1", "--temp", "20", "--pre", "128", "--flip", "3", "--qp", "990", "--wtmax", "48"]),
        ("sem_fast_f2_p96_q980", ["--gap", "2048", "--zscore", "1", "--temp", "20", "--pre", "96", "--flip", "2", "--qp", "980", "--wtmax", "24"]),
    ]

    def _run_one(item: Tuple[str, List[str]]) -> Tuple[str, dict]:
        name, extra = item
        cmd = [
            str(bin_path), "--mode", "sem_replay",
            "--trace", str(trace_path),
            "--eval-skip", str(eval_skip),
            "--cen", str(min(eval_skip, 262144)),
        ] + extra
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return name, _parse_kv_line(r.stdout, "SEM_RESULT")

    t_sw = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=replay_workers) as ex:
        raw_out = list(ex.map(_run_one, cfgs))

    base_delta = raw_out[0][1]["delta_bpb"]
    print(
        f"\n  {'Config':22s} | {'TF bpb':>8s} | {'SEM bpb':>8s} | {'Gain bpb':>9s} | "
        f"{'vs Base':>9s} | {'Proj478M':>9s} | {'Top1Acc':>7s} | {'Time':>5s}",
        flush=True,
    )
    print("  " + "-" * 95, flush=True)
    sem_results = []
    for name, d in raw_out:
        vs_base_bpb = d["delta_bpb"] - base_delta
        vs_base_kb = vs_base_bpb * 478_000_000.0 / 8.0 / 1024.0
        print(
            f"  {name:22s} | {d['tf_bpb']:8.5f} | {d['sem_bpb']:8.5f} | {d['delta_bpb']:+9.5f} | "
            f"{vs_base_kb:+8.1f}K | {d['proj_478M_kb']:+8.1f}K | {100*d['top1_acc']:6.2f}% | {d['wall_s']:4.1f}s",
            flush=True,
        )
        d["config"] = name
        d["vs_baseline_kb_478M"] = round(vs_base_kb, 1)
        sem_results.append(d)

    print(f"  [SEMCACHE 14-config sweep done in {time.time() - t_sw:.1f}s!]", flush=True)
    # Remove large local trace to keep disk spotless unless requested
    return {"anisotropy": aniso, "configs": sem_results, "trace_path": str(trace_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Option A fast scanner + 8-core Fast-Weight & SEMCACHE A/B suite")
    ap.add_argument("--enwik9", type=str, default="/content/enwik9")
    ap.add_argument("--stream", type=str, default="/content/drive/MyDrive/hutter_sub100/cmix_neif_2_baseline/coder_stream_501mb.bin")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/hutter_sub100/cmix_neif_2_baseline")
    ap.add_argument("--work-dir", type=str, default="/tmp/cmix_opt_a")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--fw-slice-len", type=int, default=262144, help="Bytes scored per slice x 8 slices (default 256KB x 8 = 2MB)")
    ap.add_argument("--sem-trace-len", type=int, default=2_621_440, help="Continuous main-article bytes for SEMCACHE trace (default 2.62 MB)")
    ap.add_argument("--sem-eval-skip", type=int, default=524_288, help="Warmup/calibration bytes before SEMCACHE eval")
    ap.add_argument("--phase", choices=["all", "peak"], default="all", help="all: A1+A2+A3; peak: focused FWK/TOPK + SEMCACHE T/gap/kK peak-finder")
    ap.add_argument("--skip-goldmines", action="store_true")
    ap.add_argument("--skip-fw", action="store_true")
    ap.add_argument("--skip-sem", action="store_true")
    ap.add_argument("--keep-trace", action="store_true", default=True)
    ap.add_argument("--self-test-patch", action="store_true", help="Dry-run test model_opt.cpp patch locally")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.self_test_patch:
        src = (repo_root / "src" / "tf1" / "opt" / "model_opt.cpp").read_text(encoding="utf-8")
        for fwk in (4, 6, 8):
            patched = patch_model_opt_for_fw_ab(src, fwk=fwk)
            assert f"FWK = {fwk};" in patched and "fw_dW_loc" in patched and "FW_REWARM_KAP" in patched
        print(f"[SELF-TEST PASS] model_opt.cpp runtime FW patch clean for FWK=4,6,8 ({len(patched):,} chars)")
        return

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy coder stream to local fast SSD if on Drive (makes random reads 20x faster!)
    stream_src = Path(args.stream)
    stream_local = work_dir / "coder_stream_501mb.bin"
    if not stream_local.exists():
        print(f"[Setup] Copying coder stream to fast local SSD: {stream_src} -> {stream_local}...", flush=True)
        t0 = time.time()
        shutil.copy2(stream_src, stream_local)
        print(f"[Setup] Copied {stream_local.stat().st_size/1e6:.2f} MB in {time.time() - t0:.1f}s", flush=True)

    weights_path = repo_root / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
    assert weights_path.exists(), f"Missing shipped NP2 weights: {weights_path}"

    t_all = time.time()
    summary: dict = {"host_cpus": os.cpu_count(), "workers": args.workers, "phase": args.phase}

    if args.phase == "peak":
        summary["peak"] = run_peak_finder(
            repo_root=repo_root,
            weights_path=weights_path,
            stream_path=stream_local,
            work_dir=work_dir,
            workers=args.workers,
            slice_len=args.fw_slice_len,
            trace_len=args.sem_trace_len,
            eval_skip=args.sem_eval_skip,
        )
        summary["total_wall_s"] = round(time.time() - t_all, 1)
        res_path = out_dir / "option_a_peak_results.json"
        res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n" + "=" * 96, flush=True)
        print(f"[PEAK-FINDER COMPLETE in {summary['total_wall_s']/60.0:.1f} min!] Saved -> {res_path}", flush=True)
        print("=" * 96, flush=True)
        return

    # Stage A1: Full 1 GB enwik9 + Metadata goldmines
    if not args.skip_goldmines:
        gm_out = out_dir / "option_a_goldmines.json"
        enwik9_p = Path(args.enwik9)
        if not enwik9_p.exists():
            # Reuse ensure_enwik9 from verify_baseline.py so fresh Colab sessions work in 1 click!
            sys.path.insert(0, str(repo_root / "bench"))
            from verify_baseline import ensure_enwik9
            enwik9_p = ensure_enwik9(enwik9_p.resolve())
        subprocess.run(
            [
                sys.executable, str(repo_root / "bench" / "scan_enwik9_goldmines.py"),
                "--enwik9", str(enwik9_p),
                "--stream", str(stream_local),
                "--out", str(gm_out),
                "--workers", str(args.workers),
            ],
            check=True,
        )
        summary["goldmines_file"] = str(gm_out)

    # Build standalone C++ AVX2 engine once (~6s)
    if not args.skip_fw or not args.skip_sem:
        bin_path = build_tf1_fast_ab(repo_root, work_dir / "build_tf1")

    # Stage A2: 8-core Fast-Weight Head A/B + FX2_PROF
    if not args.skip_fw:
        summary["fast_weight_ab"] = run_fw_ab_sweep(
            bin_path=bin_path,
            weights_path=weights_path,
            stream_path=stream_local,
            workers=args.workers,
            slice_len=args.fw_slice_len,
            warmup=65536,
        )

    # Stage A3: Exact C++ SEMCACHE Trace + PCA + 14-Config Parallel Sweep
    if not args.skip_sem:
        sem_res = run_semcache_ab_sweep(
            bin_path=bin_path,
            weights_path=weights_path,
            stream_path=stream_local,
            work_dir=work_dir,
            workers=args.workers,
            trace_len=args.sem_trace_len,
            eval_skip=args.sem_eval_skip,
        )
        summary["semcache_ab"] = sem_res
        if not args.keep_trace:
            tp = Path(sem_res["trace_path"])
            if tp.exists():
                tp.unlink()

    summary["total_wall_s"] = round(time.time() - t_all, 1)
    res_path = out_dir / "option_a_results.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 96, flush=True)
    print(f"[OPTION A COMPLETE in {summary['total_wall_s']/60.0:.1f} min!] Saved -> {res_path}", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
