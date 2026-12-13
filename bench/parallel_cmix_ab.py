#!/usr/bin/env python3
"""
4x Parallel Full-Stack cmix_bench A/B Verifier (Colab High-RAM CPU: 8 vCPUs, 51 GiB RAM).

Tests multiple C++ variants (unified diffs or built-in named upgrades like sem_gap2048,
sem_zscore, fw_dual_loc) simultaneously in parallel on the 100%-REAL full cmix-neif-2.0
stack (14 GiB self-paged PPMd + 16-layer Transformer + Fast-Weight + SEMCACHE + BITLSTM
+ CM mixer), comparing window-by-window against doc/stream_rate.tsv and running full
Stage-4 SHA-256 bit-exact decompression verification on every variant!

Zones:
  --zone meta    Windows 1..8  (0..4.01 MB,  1,151 KB coded) -> ~11 min for 4 parallel variants (2.7 min/var!)
  --zone census  Windows 1..27 (0..13.53 MB, 2,639 KB coded) -> ~46 min for 4 parallel variants
  --zone full48  Windows 1..48 (0..24.05 MB, 3,930 KB coded) -> 4x wall-clock speedup on all 4 zones!
  --zone custom  Use --stop-pct <float>

Leaves repo src/ 100% untouched (builds each variant in its own isolated /tmp dir).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int5_cpp_patch  # noqa: E402
import verify_baseline as vb  # noqa: E402


# Built-in clean, surgical C++ variant patchers (applied only in /tmp build dirs!)
def patch_none(build_dir: Path) -> None:
    pass


def patch_sem_gap2048(build_dir: Path) -> None:
    p = build_dir / "src" / "semantic_cache.h"
    txt = p.read_text(encoding="utf-8")
    old = "constexpr int kGap = 1024;"
    assert old in txt, "Cannot locate kGap = 1024"
    p.write_text(txt.replace(old, "constexpr int kGap = 2048;", 1), encoding="utf-8")


def patch_sem_zscore(build_dir: Path) -> None:
    """0-byte online causal per-channel variance whitening (Z-score) for SEMCACHE keys."""
    sh = build_dir / "src" / "semantic_cache.h"
    st = sh.read_text(encoding="utf-8")
    old_h = "  double kmu[192];\n  uint32_t kcnt;\n  float kmuf[192];"
    new_h = "  double kmu[192];\n  double ksq[192];\n  uint32_t kcnt;\n  float kmuf[192];\n  float kinvf[192];"
    assert old_h in st, "Cannot locate kmu in semantic_cache.h"
    sh.write_text(st.replace(old_h, new_h, 1), encoding="utf-8")

    pr = build_dir / "src" / "predictor.cpp"
    pt = pr.read_text(encoding="utf-8")
    old_p = (
        "    if (kc_ok && s.kcnt < kCen) {\n"
        "      for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];\n"
        "      ++s.kcnt;\n"
        "    }\n"
        "    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;\n"
        "    if (s.kcnt < kCen) {\n"
        "      for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);\n"
        "    } else {   // frozen: the float mean once\n"
        "      if (!s.kmf) {\n"
        "        for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);\n"
        "        s.kmf = 1;\n"
        "      }\n"
        "      for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];\n"
        "    }"
    )
    new_p = (
        "    if (kc_ok && s.kcnt < kCen) {\n"
        "      for (int c = 0; c < 192; ++c) { const double xv = (double)x[c]; s.kmu[c] += xv; s.ksq[c] += xv * xv; }\n"
        "      ++s.kcnt;\n"
        "    }\n"
        "    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;\n"
        "    if (s.kcnt < kCen) {\n"
        "      if (s.kcnt >= 64) {\n"
        "        for (int c = 0; c < 192; ++c) {\n"
        "          const double mu = s.kmu[c] * inv;\n"
        "          double vr = s.ksq[c] * inv - mu * mu;\n"
        "          if (vr < 1e-6) vr = 1e-6;\n"
        "          xc[c] = (float)(((double)x[c] - mu) / sqrt(vr));\n"
        "        }\n"
        "      } else {\n"
        "        for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);\n"
        "      }\n"
        "    } else {   // frozen: the float mean and inv_std once\n"
        "      if (!s.kmf) {\n"
        "        for (int c = 0; c < 192; ++c) {\n"
        "          const double mu = s.kmu[c] * inv;\n"
        "          double vr = s.ksq[c] * inv - mu * mu;\n"
        "          if (vr < 1e-6) vr = 1e-6;\n"
        "          s.kmuf[c] = (float)mu;\n"
        "          s.kinvf[c] = (float)(1.0 / sqrt(vr));\n"
        "        }\n"
        "        s.kmf = 1;\n"
        "      }\n"
        "      for (int c = 0; c < 192; ++c) xc[c] = (x[c] - s.kmuf[c]) * s.kinvf[c];\n"
        "    }"
    )
    assert old_p in pt, "Cannot locate kmu loop in predictor.cpp"
    pr.write_text(pt.replace(old_p, new_p, 1), encoding="utf-8")


def patch_sem_gap2048_zscore(build_dir: Path) -> None:
    patch_sem_gap2048(build_dir)
    patch_sem_zscore(build_dir)


def _set_sem_const(build_dir: Path, name: str, old_val: str, new_val: str) -> None:
    p = build_dir / "src" / "semantic_cache.h"
    txt = p.read_text(encoding="utf-8")
    old = f"constexpr int {name} = {old_val};"
    assert old in txt, f"Cannot locate {old} in semantic_cache.h"
    p.write_text(txt.replace(old, f"constexpr int {name} = {new_val};", 1), encoding="utf-8")


def _set_fw_const(build_dir: Path, name: str, old_val: str, new_val: str) -> None:
    p = build_dir / "src" / "tf1" / "opt" / "model_opt.cpp"
    txt = p.read_text(encoding="utf-8")
    old = f"static constexpr int {name} = {old_val};"
    assert old in txt, f"Cannot locate {old} in model_opt.cpp"
    p.write_text(txt.replace(old, f"static constexpr int {name} = {new_val};", 1), encoding="utf-8")


def _patch_fw_rewarm(build_dir: Path, kap_add: float = 0.015, tau: float = 512.0) -> None:
    p = build_dir / "src" / "tf1" / "opt" / "model_opt.cpp"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace("  uint64_t fw_t;", "  uint64_t fw_t;\n  uint64_t fw_art_t;", 1)
    txt = txt.replace(
        "    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)\n",
        "    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)\n    fw_art_t = 0;\n",
        1,
    )
    old_k = (
        "    const double kap =\n"
        "        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))\n"
        "        ;\n"
        "    fw_t++;"
    )
    new_k = (
        "    const double kap =\n"
        "        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))\n"
        f"        + ({kap_add:.6e} / (1.0 + double(fw_art_t) / {tau:.1f}));\n"
        "    fw_t++;\n    fw_art_t++;"
    )
    assert old_k in txt, "Cannot locate kap schedule in model_opt.cpp"
    p.write_text(txt.replace(old_k, new_k, 1), encoding="utf-8")


def patch_sem_t40(build_dir: Path) -> None:
    _set_sem_const(build_dir, "kTE3", "20", "40")


def patch_sem_t50(build_dir: Path) -> None:
    _set_sem_const(build_dir, "kTE3", "20", "50")


def patch_sem_t65(build_dir: Path) -> None:
    _set_sem_const(build_dir, "kTE3", "20", "65")


def patch_sem_t80(build_dir: Path) -> None:
    _set_sem_const(build_dir, "kTE3", "20", "80")


def patch_sem_g256(build_dir: Path) -> None:
    _set_sem_const(build_dir, "kGap", "1024", "256")


def patch_fw_topk64(build_dir: Path) -> None:
    _set_fw_const(build_dir, "FW_TOPK", "32", "64")


def patch_fw_topk128(build_dir: Path) -> None:
    _set_fw_const(build_dir, "FW_TOPK", "32", "128")


def patch_fw_k4_top128_rw15(build_dir: Path) -> None:
    _set_fw_const(build_dir, "FW_TOPK", "32", "128")
    _patch_fw_rewarm(build_dir, 0.015, 512.0)


def patch_fw_k6_topk64(build_dir: Path) -> None:
    _set_fw_const(build_dir, "FWK", "4", "6")
    _set_fw_const(build_dir, "FW_TOPK", "32", "64")


def patch_fw_k8_topk96_rw(build_dir: Path) -> None:
    _set_fw_const(build_dir, "FWK", "4", "8")
    _set_fw_const(build_dir, "FW_TOPK", "32", "96")
    _patch_fw_rewarm(build_dir, 0.015, 512.0)


def patch_combo_t50_k8_top96_rw(build_dir: Path) -> None:
    patch_sem_t50(build_dir)
    patch_fw_k8_topk96_rw(build_dir)


def patch_combo_t80_top128_rw15(build_dir: Path) -> None:
    patch_sem_t80(build_dir)
    patch_fw_k4_top128_rw15(build_dir)


def patch_combo_t80_g256_top128_rw15(build_dir: Path) -> None:
    patch_sem_t80(build_dir)
    patch_sem_g256(build_dir)
    patch_fw_k4_top128_rw15(build_dir)


BUILTIN_VARIANTS: Dict[str, Callable[[Path], None]] = {
    "baseline": patch_none,
    "sem_gap2048": patch_sem_gap2048,
    "sem_zscore": patch_sem_zscore,
    "sem_gap2048_zscore": patch_sem_gap2048_zscore,
    "sem_t40": patch_sem_t40,
    "sem_t50": patch_sem_t50,
    "sem_t65": patch_sem_t65,
    "sem_t80": patch_sem_t80,
    "fw_topk64": patch_fw_topk64,
    "fw_topk128": patch_fw_topk128,
    "fw_k4_top128_rw15": patch_fw_k4_top128_rw15,
    "fw_k6_topk64": patch_fw_k6_topk64,
    "fw_k8_topk96_rw": patch_fw_k8_topk96_rw,
    "combo_t50_k8_top96_rw": patch_combo_t50_k8_top96_rw,
    "combo_t80_top128_rw15": patch_combo_t80_top128_rw15,
    "combo_t80_g256_top128_rw15": patch_combo_t80_g256_top128_rw15,
}


def build_variant_cmix_bench(
    repo_root: Path,
    work_dir: Path,
    variant_name: str,
    patch_fn: Callable[[Path], None],
    use_pgo: bool,
    enable_int5: bool = False,
    windows: tuple[int, int, int, int] = (2048, 2048, 2048, 2048),
) -> Path:
    bdir = work_dir / f"build_{variant_name}"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)

    for item in ["src", "makefile", "encoder_split.lds", "runtime_exports.map", "pgo_data"]:
        src_p = repo_root / item
        dst_p = bdir / item
        if src_p.is_dir():
            shutil.copytree(src_p, dst_p)
        else:
            shutil.copy2(src_p, dst_p)

    # Apply bench stop/window hooks (exact match with verify_baseline.py)
    runner_p = bdir / "src" / "runner.cpp"
    runner_p.write_text(vb.patch_runner_for_bench(runner_p.read_text(encoding="utf-8")), encoding="utf-8")

    # Apply optional Pillar 1 INT5 AVX2 + ENC_INT5W + Asymmetric Window patches
    cc_flags = "clang++-18 -DBENCH_PROBE=1"
    if enable_int5:
        int5_cpp_patch.apply_all(str(bdir), sparse_priors=False, windows=windows)
        cc_flags += " -DNEIF_ALLOW_CUSTOM_WEIGHTS=1"
    elif windows != (2048, 2048, 2048, 2048):
        int5_cpp_patch.patch_asymmetric_windows(str(bdir), windows)

    # Apply the variant's own C++ patch
    patch_fn(bdir)

    if use_pgo:
        mk_p = bdir / "makefile"
        mk_p.write_text(mk_p.read_text(encoding="utf-8").replace("prof_use: clean cmix", "prof_use: cmix"), encoding="utf-8")

    jobs = str(max(1, (os.cpu_count() or 4) // 2))
    subprocess.run(["make", "clean"], cwd=bdir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    target = "prof_use" if use_pgo else "cmix"
    r = subprocess.run(["make", f"-j{jobs}", target, f"CC={cc_flags}"], cwd=bdir, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Build failed for variant {variant_name}:\n{r.stderr[-2000:]}")
    out_bin = bdir / "cmix"
    assert out_bin.exists()
    return out_bin


def run_one_variant(
    variant_name: str,
    bench_bin: Path,
    repo_root: Path,
    work_dir: Path,
    stream_path: Path,
    ref_rows: List[dict],
    stop_bytes: int,
    n_wins: int,
    decode_check: bool,
    weights_path: Path | None = None,
) -> dict:
    run_dir = work_dir / f"run_{variant_name}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    # Symlink dictionary and NP2 weights
    dict_dst = run_dir / ".dict"
    dict_bytes = (repo_root / "dictionary" / "english.dic").read_bytes().replace(b"\r\n", b"\n")
    dict_dst.write_bytes(dict_bytes)
    w_name = "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
    w_src = weights_path.resolve() if weights_path is not None else (repo_root / w_name)
    os.symlink(w_src, run_dir / w_name)

    payload_path = run_dir / "payload.bin"
    env = os.environ.copy()
    env.update(
        {
            "BENCH_MODE": "encode",
            "BENCH_STREAM_IN": str(stream_path),
            "BENCH_PAYLOAD_OUT": str(payload_path),
            "BENCH_STOP_BYTES": str(stop_bytes),
            "BENCH_WIN_STEP": str(vb.WIN_STEP),
            "OMP_NUM_THREADS": "1",
        }
    )

    win_re = re.compile(
        r"\[BENCH_WIN\] from=(\d+) to=(\d+) out=(\d+) cum_out=(\d+) bpb=([0-9.]+) rss_mb=([0-9.]+) wall_s=([0-9.]+)"
    )

    t0 = time.time()
    proc = subprocess.Popen(
        [str(bench_bin)],
        cwd=run_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    obs = []
    max_rss = 0.0
    ref_cum = 0
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            m = win_re.search(line)
            if m:
                frm, to = int(m.group(1)), int(m.group(2))
                win_b, cum_b = int(m.group(3)), int(m.group(4))
                rss = float(m.group(6))
                max_rss = max(max_rss, rss)
                idx0 = len(obs)
                r_frm, r_to, ref_b, _ = ref_rows[idx0]
                assert frm == r_frm and to == r_to, f"{variant_name}: win mismatch [{frm},{to}] vs [{r_frm},{r_to}]"
                ref_cum += ref_b
                idx = idx0 + 1
                obs.append(
                    {
                        "idx": idx,
                        "ours_b": win_b,
                        "ref_b": ref_b,
                        "diff_b": win_b - ref_b,
                        "cum_ours_b": cum_b,
                        "cum_ref_b": ref_cum,
                        "cum_diff_b": cum_b - ref_cum,
                    }
                )
                if idx % 4 == 0 or idx == n_wins:
                    print(
                        f"  [{variant_name:24s}] win {idx:2d}/{n_wins} | "
                        f"cum={cum_b:,} B (ref {ref_cum:,} B | diff={cum_b - ref_cum:+,d} B) | "
                        f"RSS={rss/1024:.2f} GiB | {time.time() - t0:.0f}s",
                        flush=True,
                    )
        proc.wait()
    finally:
        ppm_p = run_dir / "ppm.page"
        if ppm_p.exists():
            ppm_p.unlink()

    if proc.returncode != 0:
        raise RuntimeError(f"Variant {variant_name} failed rc={proc.returncode}")
    assert len(obs) == n_wins, f"Variant {variant_name}: expected {n_wins} windows, got {len(obs)}"

    enc_s = time.time() - t0
    decode_ok = None
    if decode_check:
        dec_path = run_dir / "decoded.bin"
        denv = os.environ.copy()
        denv.update(
            {
                "BENCH_MODE": "decode",
                "BENCH_PAYLOAD_IN": str(payload_path),
                "BENCH_STREAM_OUT": str(dec_path),
                "BENCH_FULL_STREAM_BYTES": str(vb.REF_STREAM_SIZE),
                "OMP_NUM_THREADS": "1",
            }
        )
        try:
            subprocess.run([str(bench_bin)], cwd=run_dir, env=denv, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finally:
            ppm_p = run_dir / "ppm.page"
            if ppm_p.exists():
                ppm_p.unlink()
        sha_o = vb.sha256_file(stream_path, max_bytes=stop_bytes)
        sha_d = vb.sha256_file(dec_path)
        decode_ok = (dec_path.stat().st_size == stop_bytes) and (sha_o == sha_d)
        assert decode_ok, f"SHA-256 decode mismatch on {variant_name}!"

    shutil.rmtree(run_dir, ignore_errors=True)
    cum_ours = obs[-1]["cum_ours_b"]
    cum_ref = obs[-1]["cum_ref_b"]
    # Zone subtotals: text-start+redirs (wins 28..45) and pure main articles (wins 46..n_wins)
    art_ours = sum(w["ours_b"] for w in obs if w["idx"] >= 46)
    art_ref = sum(w["ref_b"] for w in obs if w["idx"] >= 46)
    art_diff = art_ours - art_ref
    txt_ours = sum(w["ours_b"] for w in obs if w["idx"] >= 28)
    txt_ref = sum(w["ref_b"] for w in obs if w["idx"] >= 28)
    txt_diff = txt_ours - txt_ref
    # Project exact main-article delta onto 446 MB main articles (78.0 MB coded in official S!)
    art_wins = sum(1 for w in obs if w["idx"] >= 46)
    proj_main_kb = (art_diff / max(art_ref, 1)) * 77_977_000.0 / 1024.0 if art_wins > 0 else 0.0
    return {
        "variant": variant_name,
        "n_windows": n_wins,
        "stop_bytes": stop_bytes,
        "cum_ours_b": cum_ours,
        "cum_ref_b": cum_ref,
        "cum_diff_b": cum_ours - cum_ref,
        "text_diff_b": txt_diff,
        "main_art_wins": art_wins,
        "main_art_ours_b": art_ours,
        "main_art_ref_b": art_ref,
        "main_art_diff_b": art_diff,
        "proj_full_main_kb": round(proj_main_kb, 1),
        "peak_rss_gib": round(max_rss / 1024.0, 3),
        "encode_wall_s": round(enc_s, 1),
        "decode_bit_exact": decode_ok,
        "windows": obs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="4x Parallel Full-Stack cmix_bench A/B Verifier")
    ap.add_argument("--variants", type=str, default="baseline,sem_gap2048,sem_zscore,sem_gap2048_zscore",
                    help="Comma-separated built-in variant names")
    ap.add_argument("--zone", choices=["meta", "census", "full48", "full55", "custom"], default="full55")
    ap.add_argument("--stop-pct", type=float, default=4.8)
    ap.add_argument("--stream", type=str, default="/content/drive/MyDrive/hutter_sub100/cmix_neif_2_baseline/coder_stream_501mb.bin")
    ap.add_argument("--work-dir", type=str, default="/tmp/cmix_par_ab")
    ap.add_argument("--out", type=str, default="/content/drive/MyDrive/hutter_sub100/cmix_neif_2_baseline/parallel_cmix_ab.json")
    ap.add_argument("--max-parallel", type=int, default=4, help="Max concurrent cmix processes (each ~9.8 GiB RSS; 4 fits 51 GiB RAM!)")
    ap.add_argument("--no-pgo", action="store_true", help="Skip PGO/LTO for faster ~20s compile")
    ap.add_argument("--no-decode-check", action="store_true")
    ap.add_argument("--int5", action="store_true", help="Enable Pillar 1 INT5 AVX2 kernels + ENC_INT5W NP2 decoder")
    ap.add_argument("--weights", type=str, default="", help="Optional custom .c5 weights path (implies --int5)")
    ap.add_argument("--windows", type=str, default="2048,2048,2048,2048", help="4 vanilla attention windows, e.g. 1024,2048,2048,3072")
    ap.add_argument("--self-test", action="store_true", help="Dry-run test all built-in variant patches locally")
    args = ap.parse_args()
    enable_int5 = args.int5 or bool(args.weights)
    weights_p = Path(args.weights).resolve() if args.weights else None
    win_tuple = tuple(int(x) for x in args.windows.split(","))
    assert len(win_tuple) == 4

    repo_root = Path(__file__).resolve().parent.parent
    if args.self_test:
        tmp = Path(args.work_dir) / "selftest_patches"
        for vname, fn in BUILTIN_VARIANTS.items():
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(repo_root / "src", tmp / "src")
            fn(tmp)
            print(f"[SELF-TEST PASS] Built-in variant '{vname}' patched cleanly!")
        shutil.rmtree(tmp, ignore_errors=True)
        return

    zone_wins = {"meta": 8, "census": 27, "full48": 48, "full55": 55}
    ref_rows = vb.load_ref_stream_rate(repo_root)
    n_wins = min(len(ref_rows), zone_wins[args.zone] if args.zone != "custom" else max(1, int(round(args.stop_pct * 10))))
    stop_bytes = ref_rows[n_wins - 1][1]

    if not shutil.which("clang++-18") or not shutil.which("lld-18"):
        print("[Toolchain] Installing clang-18 + lld-18 via install.sh...", flush=True)
        vb.stage_install(repo_root)

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    stream_local = work_dir / "coder_stream_501mb.bin"
    if not stream_local.exists():
        shutil.copy2(args.stream, stream_local)

    vlist = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in vlist:
        assert v in BUILTIN_VARIANTS, f"Unknown variant {v}; valid={list(BUILTIN_VARIANTS)}"

    print("=" * 96, flush=True)
    print(f"PARALLEL FULL-STACK CMIX A/B: variants={vlist} | zone={args.zone} ({n_wins} wins = {stop_bytes/1e6:.2f} MB) | par={args.max_parallel}", flush=True)
    print("=" * 96, flush=True)

    # Compile all variants
    bins: Dict[str, Path] = {}
    for v in vlist:
        t0 = time.time()
        bins[v] = build_variant_cmix_bench(
            repo_root, work_dir, v, BUILTIN_VARIANTS[v], use_pgo=not args.no_pgo,
            enable_int5=enable_int5, windows=win_tuple,
        )
        print(f"  [Built] {v:20s} in {time.time() - t0:.1f}s (int5={enable_int5}, win={win_tuple})", flush=True)

    # Run up to max_parallel variants concurrently (each uses 1 core + ~9.8 GiB RAM)
    t_run = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = {
            ex.submit(
                run_one_variant,
                v, bins[v], repo_root, work_dir, stream_local, ref_rows, stop_bytes, n_wins,
                not args.no_decode_check, weights_p
            ): v
            for v in vlist
        }
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["cum_ours_b"])
    print("\n" + "=" * 110, flush=True)
    print(f"FULL-STACK RESULTS ({n_wins} windows = {stop_bytes/1e6:.2f} MB, wall={(time.time()-t_run)/60:.1f} min):", flush=True)
    print(f"  {'Variant':28s} | {'Coded B':>10s} | {'All Diff':>9s} | {'Art Diff':>9s} | {'ProjMain':>9s} | {'RSS':>5s} | {'Wall':>6s} | {'SHA256':>6s}")
    for r in results:
        print(
            f"  {r['variant']:28s} | {r['cum_ours_b']:10,d} | {r['cum_diff_b']:+9,d} | "
            f"{r['main_art_diff_b']:+9,d} | {r['proj_full_main_kb']:+8.1f}K | {r['peak_rss_gib']:5.2f} | "
            f"{r['encode_wall_s']:6.0f} | {str(r['decode_bit_exact']):>6s}"
        )
    print("=" * 110, flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"zone": args.zone, "n_windows": n_wins, "results": results}, indent=2), encoding="utf-8")
    print(f"[SAVED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
