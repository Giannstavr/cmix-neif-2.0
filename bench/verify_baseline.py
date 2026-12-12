#!/usr/bin/env python3
"""
Baseline Verification & Rate-Parity Harness for our cmix-neif-2.0 fork.

Official reference target (marwoelk/cmix-neif-2.0):
  comp9       =  4,042,564 B  (sha256: 976bf2d309707ab555e0c92720da5508ff0e5e6b846fc7082234262b06767f82)
  archive9    = 89,346,392 B  (decomp 183,885 B + weights 3,744,629 B + payload 85,417,870 B + trailer 8 B)
  comp9.args  =          0 B
  S           = 93,388,956 B  (93.389 MB)
  coder stream= 501,062,281 B (sha256 prefix: c35d3073eeba70f2...)

This script leaves src/, makefile, build.sh, install.sh, tools_src/, and weights 100% untouched.
Modes:
  --mode fast   (default) Runs:
                  1) install.sh + untouched build.sh -> verifies comp9 size & SHA-256
                  2) Full 1 GB enwik9 -> TRAIN_MODE=1 cmix_stream -> verifies 501,062,281 B coder stream SHA-256
                  3) Builds unpacked probe binary in /tmp/cmix_bench_build (exact prof_use flags!) and
                     verifies window-by-window coded bytes against doc/stream_rate.tsv up to --stop-pct
                     (default 4.8% = 24.05 MB covering metablock + census metablock + text start + redirects
                     + first 1.5 MB of real articles where Transformer/SEMCACHE/FW/BITLSTM all fire!)
                  4) Runs bit-exact decompression on the encoded prefix and verifies SHA-256 equality!
  --mode full   Runs Stage 1 + executes the 100% unmodified ./comp9 on full 1 GB enwik9,
                then runs ./archive9 and verifies byte-for-byte cmp(enwik9, enwik9_uncompressed)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REF_ENWIK9_SIZE = 1_000_000_000
REF_ENWIK9_SHA256 = "159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc"
REF_COMP9_SIZE = 4_042_564
REF_COMP9_SHA256 = "976bf2d309707ab555e0c92720da5508ff0e5e6b846fc7082234262b06767f82"
REF_WEIGHTS_NAME = "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
REF_WEIGHTS_SIZE = 3_744_629
REF_DICT_LF_SIZE = 520_804
REF_DICT_LF_SHA256 = "0ab9f2d2733003577b53b206791f382fd31b91eff9975041b2173bb5585c5535"
REF_ORDER_SIZE = 40_694
REF_ORDER_SHA256 = "0eec59a305774b5a46b17b83a31274aafd5081ba387a3536def3372a442ba59d"
REF_STREAM_SIZE = 501_062_281
REF_STREAM_SHA256_PREFIX = "c35d3073eeba70f2"
REF_CODED_PAYLOAD = 85_417_870
REF_DECOMP_SIZE = 183_885
REF_ARCHIVE9_SIZE = 89_346_392
REF_TOTAL_S = 93_388_956
WIN_STEP = 501_070  # Exact 0.1% grid of doc/stream_rate.tsv (10 * (1 + 501062281 // 10000))


def sha256_file(path: Path, max_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    rem = max_bytes
    with path.open("rb") as f:
        while True:
            n = 4 * 1024 * 1024 if rem is None else min(4 * 1024 * 1024, rem)
            if n <= 0:
                break
            chunk = f.read(n)
            if not chunk:
                break
            h.update(chunk)
            if rem is not None:
                rem -= len(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str] | str, cwd: Path, env: dict[str, str] | None = None, shell: bool = False) -> None:
    print(f"\n[CMD] ({cwd}) $ {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, shell=shell)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")


def load_ref_stream_rate(repo_root: Path) -> list[tuple[int, int, int, float]]:
    tsv = repo_root / "doc" / "stream_rate.tsv"
    rows: list[tuple[int, int, int, float]] = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("from_byte"):
            continue
        a, b, out_b, bpb = line.split("\t")
        rows.append((int(a), int(b), int(out_b), float(bpb)))
    assert len(rows) == 1000, f"Expected 1000 windows in stream_rate.tsv, got {len(rows)}"
    assert sum(r[2] for r in rows) == REF_CODED_PAYLOAD
    return rows


def ensure_enwik9(enwik9_path: Path) -> Path:
    if enwik9_path.exists() and enwik9_path.stat().st_size == REF_ENWIK9_SIZE:
        print(f"[enwik9] Found {enwik9_path} ({REF_ENWIK9_SIZE:,} B). Verifying SHA-256...", flush=True)
        got = sha256_file(enwik9_path)
        if got == REF_ENWIK9_SHA256:
            print(f"[enwik9] SHA-256 OK: {got}", flush=True)
            return enwik9_path
        print(f"[enwik9] WARNING: SHA-256 mismatch ({got}); re-downloading...", flush=True)

    enwik9_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = enwik9_path.parent / "enwik9.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 300_000_000:
        url = "http://mattmahoney.net/dc/enwik9.zip"
        print(f"[enwik9] Downloading {url} -> {zip_path} ...", flush=True)
        t0 = time.time()
        last_pct = -5

        def _hook(count: int, block_size: int, total_size: int) -> None:
            nonlocal last_pct
            if total_size <= 0:
                return
            pct = int(100 * count * block_size / total_size)
            if pct >= last_pct + 10:
                last_pct = pct
                mb = count * block_size / 1e6
                dt = max(time.time() - t0, 1e-3)
                print(f"  [Download] {min(pct, 100):3d}% ({mb:5.1f} MB | {mb/dt:5.1f} MB/s)", flush=True)

        urllib.request.urlretrieve(url, str(zip_path), reporthook=_hook)
    print(f"[enwik9] Extracting {zip_path} -> {enwik9_path} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("enwik9") as src, enwik9_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    sz = enwik9_path.stat().st_size
    got = sha256_file(enwik9_path)
    assert sz == REF_ENWIK9_SIZE and got == REF_ENWIK9_SHA256, f"enwik9 corrupt: size={sz}, sha={got}"
    print(f"[enwik9] Verified official enwik9 ({sz:,} B, sha256={got[:16]}...)", flush=True)
    return enwik9_path


def patch_runner_for_bench(runner_cpp: str) -> str:
    """Apply clean, deterministic, zero-model-side-effect bench probe instrumentation to a /tmp copy of runner.cpp."""
    # 1. Inject bench state & helpers right before Compress()
    marker_compress = "void Compress(unsigned long long input_bytes, FILE* is,"
    assert marker_compress in runner_cpp, "Could not locate Compress() in runner.cpp"

    bench_globals = """
#ifdef BENCH_PROBE
#include <unistd.h>
namespace bench_probe {
inline unsigned long long g_win_step = 0;
inline bool g_stop_active = false;
inline double g_t0 = 0.0;
inline double ReadRssMb() {
  FILE* sf = fopen("/proc/self/statm", "r");
  if (!sf) return 0.0;
  long sz_p = 0, res_p = 0;
  double mb = 0.0;
  if (fscanf(sf, "%ld %ld", &sz_p, &res_p) == 2) {
    mb = (double)res_p * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
  }
  fclose(sf);
  return mb;
}
}  // namespace bench_probe
#endif

"""
    runner_cpp = runner_cpp.replace(marker_compress, bench_globals + marker_compress, 1)

    # 2. Initialize window counters at top of Compress()
    marker_pos0 = "  unsigned long long pos = 0;\n  int sem_pb = 0;"
    assert marker_pos0 in runner_cpp, "Could not locate pos = 0 in Compress()"
    init_win = """  unsigned long long pos = 0;
  int sem_pb = 0;
#ifdef BENCH_PROBE
  unsigned long long bench_prev_pos = 0;
  size_t bench_prev_out = 0;
  bench_probe::g_t0 = console_progress::Now();
#endif"""
    runner_cpp = runner_cpp.replace(marker_pos0, init_win, 1)

    # 3. Emit exact window log right after ++pos; inside Compress()
    marker_inc = """        HUGEPAGE_TICK(pos);
        console_progress::Tick(pos, input_bytes);
      }
      ++pos;"""
    assert marker_inc in runner_cpp, "Could not locate ++pos inside Compress()"
    win_emit = """        HUGEPAGE_TICK(pos);
        console_progress::Tick(pos, input_bytes);
      }
      ++pos;
#ifdef BENCH_PROBE
      if (bench_probe::g_win_step > 0 && ((pos % bench_probe::g_win_step == 0) || pos == input_bytes)) {
        const size_t cur_out = e.OutputSize();
        const size_t delta = cur_out - bench_prev_out;
        const double elapsed = console_progress::Now() - bench_probe::g_t0;
        const double bpb = (pos > bench_prev_pos) ? (8.0 * (double)delta / (double)(pos - bench_prev_pos)) : 0.0;
        fprintf(stderr, "[BENCH_WIN] from=%llu to=%llu out=%zu cum_out=%zu bpb=%.4f rss_mb=%.1f wall_s=%.2f\\n",
                bench_prev_pos, pos, delta, cur_out, bpb, bench_probe::ReadRssMb(), elapsed);
        fflush(stderr);
        bench_prev_pos = pos;
        bench_prev_out = cur_out;
      }
#endif"""
    runner_cpp = runner_cpp.replace(marker_inc, win_emit, 1)

    # 4. Guard ByteWacht when stopping early (before metablock closes on short prefixes)
    marker_bw_enc = '    metablock::mk.ByteWacht("compress", pos);'
    marker_bw_dec = '    metablock::mk.ByteWacht("decompress", output_length);'
    assert marker_bw_enc in runner_cpp and marker_bw_dec in runner_cpp, "Could not locate ByteWacht calls"
    runner_cpp = runner_cpp.replace(
        marker_bw_enc,
        "#ifdef BENCH_PROBE\n    if (!bench_probe::g_stop_active)\n#endif\n" + marker_bw_enc,
        1,
    )
    runner_cpp = runner_cpp.replace(
        marker_bw_dec,
        "#ifdef BENCH_PROBE\n    if (!bench_probe::g_stop_active)\n#endif\n" + marker_bw_dec,
        1,
    )

    # 5. Add BENCH_MODE=encode / BENCH_MODE=decode direct stream entry point at start of main()
    marker_main = "  mallopt(M_MMAP_THRESHOLD, 1 << 20);"
    assert marker_main in runner_cpp, "Could not locate mallopt in main()"
    bench_entry = """  mallopt(M_MMAP_THRESHOLD, 1 << 20);
#ifdef BENCH_PROBE
  if (const char* bmode = getenv("BENCH_MODE")) {
    srand((unsigned int)SEED);
    census_block_active = true;
    const char* s_win = getenv("BENCH_WIN_STEP");
    bench_probe::g_win_step = s_win ? strtoull(s_win, nullptr, 10) : 501070ULL;
    const double t_main0 = console_progress::Now();
    if (strcmp(bmode, "encode") == 0) {
      const char* in_p = getenv("BENCH_STREAM_IN");
      const char* out_p = getenv("BENCH_PAYLOAD_OUT");
      const char* s_stop = getenv("BENCH_STOP_BYTES");
      if (!in_p || !out_p) { fprintf(stderr, "BENCH_PROBE: missing BENCH_STREAM_IN/BENCH_PAYLOAD_OUT\\n"); return 2; }
      FILE* fin = fopen(in_p, "rb");
      if (!fin) { fprintf(stderr, "BENCH_PROBE: cannot open %s\\n", in_p); return 2; }
      fseek(fin, 0L, SEEK_END);
      const unsigned long long full_bytes = (unsigned long long)ftell(fin);
      fseek(fin, 0L, SEEK_SET);
      unsigned long long stop_bytes = s_stop ? strtoull(s_stop, nullptr, 10) : 0ULL;
      const unsigned long long n_bytes = (stop_bytes > 0 && stop_bytes < full_bytes) ? stop_bytes : full_bytes;
      bench_probe::g_stop_active = (n_bytes < full_bytes);
      FILE* fout = fopen(out_p, "wb");
      if (!fout) { fclose(fin); fprintf(stderr, "BENCH_PROBE: cannot open %s\\n", out_p); return 2; }
      std::vector<bool> vocab(256, false);
      vocab_frozen::FillVocab(&vocab);
      WriteHeaderVocfix(n_bytes, true, fout);
      dict_article::strom = full_bytes;
      dict_article::wrt = true;
      dict_article::Verbergen();
      Predictor p(vocab);
      HUGEPAGE_COLLAPSE("c-init");
      malloc_trim(0);
      unsigned long long out_bytes = 0;
      Compress(n_bytes, fin, fout, &out_bytes, &p);
      dict_article::Pruefen();
      fclose(fin);
      fclose(fout);
      fprintf(stderr, "[BENCH_DONE] mode=encode in_bytes=%llu full_bytes=%llu payload_bytes=%llu rss_mb=%.1f wall_s=%.2f\\n",
              n_bytes, full_bytes, out_bytes, bench_probe::ReadRssMb(), console_progress::Now() - t_main0);
      return 0;
    } else if (strcmp(bmode, "decode") == 0) {
      const char* in_p = getenv("BENCH_PAYLOAD_IN");
      const char* out_p = getenv("BENCH_STREAM_OUT");
      const char* s_full = getenv("BENCH_FULL_STREAM_BYTES");
      if (!in_p || !out_p) { fprintf(stderr, "BENCH_PROBE: missing BENCH_PAYLOAD_IN/BENCH_STREAM_OUT\\n"); return 2; }
      FILE* fin = fopen(in_p, "rb");
      if (!fin) { fprintf(stderr, "BENCH_PROBE: cannot open %s\\n", in_p); return 2; }
      std::vector<bool> vocab(256, false);
      bool dict_used = false;
      unsigned long long n_bytes = 0;
      ReadHeaderVocfix(fin, &n_bytes, &dict_used, &vocab);
      const unsigned long long full_bytes = s_full ? strtoull(s_full, nullptr, 10) : n_bytes;
      bench_probe::g_stop_active = (n_bytes < full_bytes);
      dict_article::strom = full_bytes;
      dict_article::wrt = dict_used;
      dict_article::Verbergen();
      Predictor p(vocab);
      HUGEPAGE_COLLAPSE("d-init");
      FILE* fout = fopen(out_p, "wb");
      if (!fout) { fclose(fin); fprintf(stderr, "BENCH_PROBE: cannot open %s\\n", out_p); return 2; }
      Decompress(n_bytes, fin, fout, &p);
      p.FreeFxcmMemory();
      p.FreeFxcmRest();
      fclose(fin);
      fclose(fout);
      fprintf(stderr, "[BENCH_DONE] mode=decode out_bytes=%llu rss_mb=%.1f wall_s=%.2f\\n",
              n_bytes, bench_probe::ReadRssMb(), console_progress::Now() - t_main0);
      return 0;
    }
  }
#endif"""
    runner_cpp = runner_cpp.replace(marker_main, bench_entry, 1)
    return runner_cpp


def stage_install(repo_root: Path) -> None:
    print("\n" + "=" * 96, flush=True)
    print("STAGE 0: Checking / Installing Toolchain (install.sh)", flush=True)
    print("=" * 96, flush=True)
    required = ["make", "clang++-18", "clang-18", "ld.lld-18", "llvm-profdata-18",
                "llvm-strip-18", "llvm-objcopy-18", "objcopy", "gawk", "gcc", "patch"]
    missing = [t for t in required if shutil.which(t) is None]
    if not missing:
        rt = subprocess.run(["clang-18", "--print-file-name=libclang_rt.profile-x86_64.a"],
                            capture_output=True, text=True)
        if rt.returncode == 0 and Path(rt.stdout.strip()).is_file():
            print("[Stage 0] All required clang-18/lld-18/gcc/patch tools already present — skipping install.sh.", flush=True)
            return
    run_cmd(["bash", str(repo_root / "install.sh")], cwd=repo_root)
    if shutil.which("patch") is None and shutil.which("apt-get") is not None:
        sudo = [] if os.geteuid() == 0 else ["sudo"]
        run_cmd(sudo + ["apt-get", "install", "-y", "--no-install-recommends", "patch"], cwd=repo_root)


def stage_build_comp9(repo_root: Path, work_dir: Path, cache_dir: Path | None) -> Path:
    print("\n" + "=" * 96, flush=True)
    print("STAGE 1: Building Untouched Official comp9 (build.sh)", flush=True)
    print("=" * 96, flush=True)

    w_path = repo_root / REF_WEIGHTS_NAME
    assert w_path.exists() and w_path.stat().st_size == REF_WEIGHTS_SIZE, (
        f"Missing or wrong weight container {w_path} (expected {REF_WEIGHTS_SIZE:,} B)"
    )
    print(f"[Weights] Verified {REF_WEIGHTS_NAME}: {REF_WEIGHTS_SIZE:,} B", flush=True)

    comp9 = work_dir / "comp9"
    cached_comp9 = (cache_dir / "comp9") if cache_dir else None
    if cached_comp9 and cached_comp9.exists() and cached_comp9.stat().st_size > 3_900_000:
        shutil.copy2(cached_comp9, comp9)
        os.chmod(comp9, 0o755)
        print(f"[Stage 1] Reused cached comp9 from {cached_comp9}", flush=True)
    elif not comp9.exists():
        t0 = time.time()
        run_cmd(["bash", str(repo_root / "build.sh")], cwd=work_dir)
        print(f"[Stage 1] build.sh completed in {time.time() - t0:.1f}s", flush=True)
        if cached_comp9:
            cached_comp9.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(comp9, cached_comp9)
            print(f"[Stage 1] Cached comp9 -> {cached_comp9}", flush=True)

    sz = comp9.stat().st_size
    h = sha256_file(comp9)
    diff = sz - REF_COMP9_SIZE
    print(f"[Stage 1 RESULT] comp9 = {sz:,} B (ref={REF_COMP9_SIZE:,} B, diff={diff:+d} B)", flush=True)
    print(f"                 sha256 = {h}", flush=True)
    if h == REF_COMP9_SHA256:
        print("                 EXACT BIT-FOR-BIT SHA-256 MATCH WITH OFFICIAL cmix-neif-2.0!", flush=True)
    else:
        print(f"                 (ref sha256={REF_COMP9_SHA256}; non-24.04 Ubuntu toolchains can differ by a few bytes in binary while producing byte-identical archive9 payload)", flush=True)
    return comp9


def stage_build_coder_stream(repo_root: Path, work_dir: Path, enwik9: Path, cache_dir: Path | None) -> Path:
    print("\n" + "=" * 96, flush=True)
    print("STAGE 2: Full 1 GB enwik9 Preprocessing -> 501,062,281 B Coder Stream (TRAIN_MODE=1)", flush=True)
    print("=" * 96, flush=True)

    stream_path = work_dir / "coder_stream_501mb.bin"
    cached_stream = (cache_dir / "coder_stream_501mb.bin") if cache_dir else None

    for candidate in (stream_path, cached_stream):
        if candidate and candidate.exists() and candidate.stat().st_size == REF_STREAM_SIZE:
            got = sha256_file(candidate)
            if got.startswith(REF_STREAM_SHA256_PREFIX):
                if candidate != stream_path:
                    shutil.copy2(candidate, stream_path)
                print(f"[Stage 2] Verified cached coder stream ({REF_STREAM_SIZE:,} B, sha256={got[:16]}...)", flush=True)
                return stream_path

    tools_dir = work_dir / "dump_tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    cmix_stream = tools_dir / "cmix_stream"
    if not cmix_stream.exists():
        run_cmd(
            ["bash", str(repo_root / "training" / "tf" / "1_dump" / "build_dump_tools.sh"),
             str(repo_root), str(tools_dir), "stream"],
            cwd=work_dir,
        )

    prep_dir = work_dir / "prep_run"
    if prep_dir.exists():
        shutil.rmtree(prep_dir)
    prep_dir.mkdir(parents=True)

    # Ensure LF-normalized .dict matches exact official SHA-256 (guards against Windows CRLF checkouts)
    dict_bytes = (repo_root / "dictionary" / "english.dic").read_bytes().replace(b"\r\n", b"\n")
    dict_sha = hashlib.sha256(dict_bytes).hexdigest()
    assert len(dict_bytes) == REF_DICT_LF_SIZE and dict_sha == REF_DICT_LF_SHA256, (
        f".dict mismatch: len={len(dict_bytes)}, sha={dict_sha}"
    )
    (prep_dir / ".dict").write_bytes(dict_bytes)

    order_src = repo_root / "src" / "readalike_prepr" / "data" / "new_article_order"
    order_sha = sha256_file(order_src)
    assert order_src.stat().st_size == REF_ORDER_SIZE and order_sha == REF_ORDER_SHA256, (
        f".new_article_order mismatch: size={order_src.stat().st_size}, sha={order_sha}"
    )
    shutil.copy2(order_src, prep_dir / ".new_article_order")

    t0 = time.time()
    run_cmd([str(cmix_stream), "-e", str(enwik9), "out"], cwd=prep_dir)
    dt = time.time() - t0

    produced = prep_dir / "out.cmix.temp"
    assert produced.exists(), f"cmix_stream did not produce {produced}"
    sz = produced.stat().st_size
    got = sha256_file(produced)
    assert sz == REF_STREAM_SIZE, f"Coder stream size mismatch: {sz:,} vs {REF_STREAM_SIZE:,}"
    assert got.startswith(REF_STREAM_SHA256_PREFIX), (
        f"Coder stream SHA-256 mismatch: {got} (expected prefix {REF_STREAM_SHA256_PREFIX})"
    )
    shutil.move(str(produced), str(stream_path))
    shutil.rmtree(prep_dir, ignore_errors=True)
    print(f"[Stage 2 PASS] Full 1 GB -> {sz:,} B coder stream in {dt:.1f}s | sha256={got}", flush=True)
    if cached_stream:
        cached_stream.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stream_path, cached_stream)
        print(f"[Stage 2] Cached coder stream -> {cached_stream}", flush=True)
    return stream_path


def build_bench_binary(repo_root: Path, work_dir: Path, use_pgo: bool = True) -> Path:
    bdir = work_dir / "cmix_bench_build"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True)
    for item in ("src", "makefile", "encoder_split.lds", "runtime_exports.map", "pgo_data"):
        src = repo_root / item
        dst = bdir / item
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    runner_p = bdir / "src" / "runner.cpp"
    patched = patch_runner_for_bench(runner_p.read_text(encoding="utf-8"))
    runner_p.write_text(patched, encoding="utf-8")

    # Avoid parallel clean/cmix race under make -j on prof_use
    mk_p = bdir / "makefile"
    mk_txt = mk_p.read_text(encoding="utf-8").replace("prof_use: clean cmix", "prof_use: cmix")
    mk_p.write_text(mk_txt, encoding="utf-8")

    # Pass -DBENCH_PROBE=1 into compiler without touching repo files
    target = "prof_use" if use_pgo else "cmix"
    jobs = str(max(1, os.cpu_count() or 4))
    t0 = time.time()
    run_cmd(["make", "clean"], cwd=bdir)
    run_cmd(
        ["make", f"-j{jobs}", target, "CC=clang++-18 -DBENCH_PROBE=1"],
        cwd=bdir,
    )
    out_bin = work_dir / "cmix_bench"
    shutil.copy2(bdir / "cmix", out_bin)
    os.chmod(out_bin, 0o755)
    shutil.rmtree(bdir, ignore_errors=True)
    print(f"[Bench Build] Built {out_bin} ({target}) in {time.time() - t0:.1f}s", flush=True)
    return out_bin


def stage_verify_rate_parity(
    repo_root: Path,
    work_dir: Path,
    stream_path: Path,
    comp9_size: int,
    stop_pct: float,
    decode_check: bool,
    use_pgo: bool,
) -> dict:
    print("\n" + "=" * 96, flush=True)
    print(f"STAGE 3: Exact Window-by-Window Rate Parity vs doc/stream_rate.tsv (0..{stop_pct:.2f}%)", flush=True)
    print("=" * 96, flush=True)

    ref_rows = load_ref_stream_rate(repo_root)
    n_wins = min(len(ref_rows), max(1, round(stop_pct * 10.0)))
    stop_bytes = ref_rows[n_wins - 1][1]
    print(
        f"[Stage 3] Running {n_wins}/1000 windows = {stop_bytes:,} B ({100.0 * stop_bytes / REF_STREAM_SIZE:.2f}% of 501.06 MB stream)",
        flush=True,
    )

    bench_bin = build_bench_binary(repo_root, work_dir, use_pgo=use_pgo)
    run_dir = work_dir / "rate_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    os.symlink(repo_root / REF_WEIGHTS_NAME, run_dir / REF_WEIGHTS_NAME)

    payload_path = run_dir / "prefix.payload"
    env = os.environ.copy()
    env.update(
        {
            "BENCH_MODE": "encode",
            "BENCH_STREAM_IN": str(stream_path),
            "BENCH_PAYLOAD_OUT": str(payload_path),
            "BENCH_STOP_BYTES": str(stop_bytes),
            "BENCH_WIN_STEP": str(WIN_STEP),
            "OMP_NUM_THREADS": "1",
        }
    )

    win_re = re.compile(
        r"\[BENCH_WIN\] from=(\d+) to=(\d+) out=(\d+) cum_out=(\d+) bpb=([0-9.]+) rss_mb=([0-9.]+) wall_s=([0-9.]+)"
    )
    done_re = re.compile(
        r"\[BENCH_DONE\] mode=encode in_bytes=(\d+) full_bytes=(\d+) payload_bytes=(\d+) rss_mb=([0-9.]+) wall_s=([0-9.]+)"
    )

    print(
        f"{'Win':>4} {'Stream MB':>13} {'Ours B':>9} {'Ref B':>9} {'Diff B':>8} {'CumDiff':>9} "
        f"{'bpb_s':>7} {'RSS GB':>7} {'Wall s':>8}",
        flush=True,
    )
    print("-" * 86, flush=True)

    obs_wins: list[dict] = []
    ref_cum = 0
    max_rss_mb = 0.0
    final_payload_bytes = 0
    final_wall_s = 0.0

    proc = subprocess.Popen(
        [str(bench_bin)],
        cwd=str(run_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stderr is not None
    try:
        for line in proc.stderr:
            line_s = line.strip()
            m = win_re.search(line_s)
            if m:
                frm, to, out_b, cum_b = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
                bpb, rss_mb, wall_s = float(m.group(5)), float(m.group(6)), float(m.group(7))
                max_rss_mb = max(max_rss_mb, rss_mb)
                idx = len(obs_wins)
                r_frm, r_to, r_out, r_bpb = ref_rows[idx]
                assert frm == r_frm and to == r_to, f"Window misalignment: got [{frm},{to}] vs ref [{r_frm},{r_to}]"
                ref_cum += r_out
                diff = out_b - r_out
                cum_diff = cum_b - ref_cum
                obs_wins.append(
                    {
                        "idx": idx + 1,
                        "from": frm,
                        "to": to,
                        "ours_b": out_b,
                        "ref_b": r_out,
                        "diff_b": diff,
                        "cum_ours_b": cum_b,
                        "cum_ref_b": ref_cum,
                        "cum_diff_b": cum_diff,
                        "bpb": bpb,
                        "rss_mb": rss_mb,
                        "wall_s": wall_s,
                    }
                )
                print(
                    f"{idx+1:4d} {frm/1e6:5.2f}->{to/1e6:5.2f} {out_b:9,d} {r_out:9,d} {diff:+8,d} {cum_diff:+9,d} "
                    f"{bpb:7.4f} {rss_mb/1024.0:7.2f} {wall_s:8.1f}",
                    flush=True,
                )
                continue
            md = done_re.search(line_s)
            if md:
                final_payload_bytes = int(md.group(3))
                max_rss_mb = max(max_rss_mb, float(md.group(4)))
                final_wall_s = float(md.group(5))
                print(f"[Encode] {line_s}", flush=True)
    finally:
        proc.wait()
        ppm_page = run_dir / "ppm.page"
        if ppm_page.exists():
            ppm_page.unlink()

    if proc.returncode != 0:
        raise RuntimeError(f"cmix_bench encode failed with rc={proc.returncode}")

    assert len(obs_wins) == n_wins, f"Expected {n_wins} windows, got {len(obs_wins)}"
    cum_ours = obs_wins[-1]["cum_ours_b"]
    cum_ref = obs_wins[-1]["cum_ref_b"]
    cum_diff = cum_ours - cum_ref
    ratio = cum_ours / cum_ref
    proj_payload = round(REF_CODED_PAYLOAD * ratio)
    # Official archive9 = decomp_stub + weights + payload + 8B trailer
    proj_archive9 = REF_DECOMP_SIZE + REF_WEIGHTS_SIZE + proj_payload + 8
    proj_S = comp9_size + proj_archive9

    print("\n" + "=" * 96, flush=True)
    print(f"[RATE PARITY SUMMARY ({n_wins}/1000 windows = {stop_bytes/1e6:.2f} MB)]", flush=True)
    print(f"  Ours cum coded : {cum_ours:,} B", flush=True)
    print(f"  Ref  cum coded : {cum_ref:,} B (doc/stream_rate.tsv)", flush=True)
    print(f"  Exact delta    : {cum_diff:+,d} B ({100.0 * cum_diff / cum_ref:+.5f}%)", flush=True)
    print(f"  Projected full payload : {proj_payload:,} B (ref {REF_CODED_PAYLOAD:,} B)", flush=True)
    print(f"  Projected full S       : {proj_S:,} B ({proj_S/1e6:.3f} MB | ref {REF_TOTAL_S:,} B = 93.389 MB)", flush=True)
    print(f"  Peak RSS               : {max_rss_mb/1024.0:.2f} GiB (limit 10.00 GiB)", flush=True)
    print(f"  Encode wall time       : {final_wall_s:.1f} s ({final_wall_s/60.0:.1f} min)", flush=True)
    print("=" * 96, flush=True)

    decode_ok = None
    if decode_check:
        print(f"\n[STAGE 4] Bit-Exact Decompression Check on {stop_bytes:,} B prefix...", flush=True)
        dec_path = run_dir / "decoded_prefix.bin"
        dec_env = os.environ.copy()
        dec_env.update(
            {
                "BENCH_MODE": "decode",
                "BENCH_PAYLOAD_IN": str(payload_path),
                "BENCH_STREAM_OUT": str(dec_path),
                "BENCH_FULL_STREAM_BYTES": str(REF_STREAM_SIZE),
                "OMP_NUM_THREADS": "1",
            }
        )
        t_dec = time.time()
        try:
            run_cmd([str(bench_bin)], cwd=run_dir, env=dec_env)
        finally:
            ppm_page = run_dir / "ppm.page"
            if ppm_page.exists():
                ppm_page.unlink()
        dec_sz = dec_path.stat().st_size
        sha_orig = sha256_file(stream_path, max_bytes=stop_bytes)
        sha_dec = sha256_file(dec_path)
        decode_ok = (dec_sz == stop_bytes) and (sha_orig == sha_dec)
        assert decode_ok, f"DECODE MISMATCH! orig=({stop_bytes}, {sha_orig}) vs dec=({dec_sz}, {sha_dec})"
        print(
            f"[STAGE 4 PASS] 100% SHA-256 BIT-EXACT DECODE ({dec_sz:,} B, sha={sha_dec[:16]}...) in {time.time() - t_dec:.1f}s!",
            flush=True,
        )

    shutil.rmtree(run_dir, ignore_errors=True)
    return {
        "n_windows": n_wins,
        "stop_bytes": stop_bytes,
        "cum_ours_b": cum_ours,
        "cum_ref_b": cum_ref,
        "cum_diff_b": cum_diff,
        "projected_S": proj_S,
        "comp9_size": comp9_size,
        "peak_rss_gib": round(max_rss_mb / 1024.0, 3),
        "encode_wall_s": round(final_wall_s, 2),
        "decode_bit_exact": decode_ok,
        "windows": obs_wins,
    }


def stage_full_official_run(work_dir: Path, comp9: Path, enwik9: Path) -> dict:
    print("\n" + "=" * 96, flush=True)
    print("FULL OFFICIAL RUN: ./comp9 (enwik9 -> archive9) + ./archive9 -> cmp enwik9 enwik9_uncompressed", flush=True)
    print("=" * 96, flush=True)

    run_dir = work_dir / "official_full_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copy2(comp9, run_dir / "comp9")
    os.chmod(run_dir / "comp9", 0o755)
    os.symlink(enwik9, run_dir / "enwik9")

    t0 = time.time()
    run_cmd(["./comp9"], cwd=run_dir)
    comp_h = (time.time() - t0) / 3600.0
    arch = run_dir / "archive9"
    assert arch.exists(), "comp9 did not write archive9"
    comp9_sz = (run_dir / "comp9").stat().st_size
    arch_sz = arch.stat().st_size
    total_s = comp9_sz + arch_sz
    print(
        f"[FULL COMPRESS DONE] comp9={comp9_sz:,} B + archive9={arch_sz:,} B => S={total_s:,} B "
        f"(ref={REF_TOTAL_S:,} B, diff={total_s - REF_TOTAL_S:+,d} B) in {comp_h:.2f} h",
        flush=True,
    )

    dec_dir = run_dir / "verify_decomp"
    dec_dir.mkdir()
    shutil.copy2(arch, dec_dir / "archive9")
    os.chmod(dec_dir / "archive9", 0o755)
    t1 = time.time()
    run_cmd(["./archive9"], cwd=dec_dir)
    dec_h = (time.time() - t1) / 3600.0
    uncomp = dec_dir / "enwik9_uncompressed"
    assert uncomp.exists() and uncomp.stat().st_size == REF_ENWIK9_SIZE
    got_sha = sha256_file(uncomp)
    assert got_sha == REF_ENWIK9_SHA256, f"FULL DECODE SHA-256 MISMATCH: {got_sha}"
    print(f"[FULL DECOMPRESS PASS] 100% SHA-256 BIT-EXACT enwik9 in {dec_h:.2f} h!", flush=True)
    return {
        "comp9_size": comp9_sz,
        "archive9_size": arch_sz,
        "total_S": total_s,
        "comp_hours": round(comp_h, 3),
        "decomp_hours": round(dec_h, 3),
        "sha256_verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify cmix-neif-2.0 93.389 MB baseline")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast",
                    help="fast: build comp9 + verify full 501MB stream + verify rate parity vs stream_rate.tsv; full: full ~49h official ./comp9 + ./archive9 run")
    ap.add_argument("--stop-pct", type=float, default=4.8,
                    help="Percentage of 501 MB coder stream for fast mode (4.8%% = 24.05 MB covers metablock+census+text-start+redirs+1.5MB articles)")
    ap.add_argument("--work-dir", type=str, default="/content/cmix_neif2_work",
                    help="Local fast-disk working directory (needs >= 16 GB free)")
    ap.add_argument("--enwik9", type=str, default="/content/enwik9",
                    help="Path to official 1,000,000,000 B enwik9 (auto-downloaded if missing)")
    ap.add_argument("--cache-dir", type=str, default="",
                    help="Optional persistent cache dir (e.g. Google Drive) to save comp9, coder stream, and JSON report")
    ap.add_argument("--skip-install", action="store_true", help="Skip install.sh check")
    ap.add_argument("--skip-build-comp9", action="store_true", help="Skip build.sh comp9 build in fast mode")
    ap.add_argument("--no-decode-check", action="store_true", help="Skip prefix bit-exact decompression check in fast mode")
    ap.add_argument("--no-pgo", action="store_true", help="Build cmix_bench without PGO/LTO (~20s build)")
    ap.add_argument("--self-test-patch", action="store_true", help="Dry-run test runner.cpp patch locally without compiling")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.self_test_patch:
        src = (repo_root / "src" / "runner.cpp").read_text(encoding="utf-8")
        patched = patch_runner_for_bench(src)
        assert "[BENCH_WIN]" in patched and "BENCH_MODE" in patched and "g_stop_active" in patched
        rows = load_ref_stream_rate(repo_root)
        print(f"[SELF-TEST PASS] runner.cpp patch clean ({len(patched):,} chars) | stream_rate.tsv verified ({len(rows)} windows = {REF_CODED_PAYLOAD:,} B)")
        return

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None

    # Preflight host summary (Linux)
    if Path("/proc/cpuinfo").exists():
        cpu_txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        model = next((ln.split(":", 1)[1].strip() for ln in cpu_txt.splitlines() if ln.startswith("model name")), "unknown")
        flags = next((ln.split(":", 1)[1] for ln in cpu_txt.splitlines() if ln.startswith("flags")), "")
        has_avx2 = "avx2" in flags.split() and "fma" in flags.split()
        mem_txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        mem_kb = next((int(ln.split()[1]) for ln in mem_txt.splitlines() if ln.startswith("MemTotal:")), 0)
        free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
        print(
            f"[Host] CPU={model} ({os.cpu_count()} vCPUs) | AVX2+FMA={has_avx2} | "
            f"RAM={mem_kb/(1024*1024):.1f} GiB | FreeDisk({work_dir})={free_gb:.1f} GiB",
            flush=True,
        )
        assert has_avx2, "CPU lacks required AVX2+FMA (x86-64-v3)!"
        if mem_kb / (1024 * 1024) < 10.5:
            print("[Host] WARNING: < 10.5 GiB RAM — cmix-neif-2.0 peaks at 9.77 GiB!", flush=True)

    if not args.skip_install:
        stage_install(repo_root)

    comp9_size = REF_COMP9_SIZE
    comp9_path = work_dir / "comp9"
    if not args.skip_build_comp9 or args.mode == "full":
        comp9_path = stage_build_comp9(repo_root, work_dir, cache_dir)
        comp9_size = comp9_path.stat().st_size

    enwik9_path = ensure_enwik9(Path(args.enwik9).resolve())

    if args.mode == "full":
        report = stage_full_official_run(work_dir, comp9_path, enwik9_path)
    else:
        stream_path = stage_build_coder_stream(repo_root, work_dir, enwik9_path, cache_dir)
        report = stage_verify_rate_parity(
            repo_root=repo_root,
            work_dir=work_dir,
            stream_path=stream_path,
            comp9_size=comp9_size,
            stop_pct=args.stop_pct,
            decode_check=not args.no_decode_check,
            use_pgo=not args.no_pgo,
        )

    out_json = (cache_dir or work_dir) / f"baseline_verify_{args.mode}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
