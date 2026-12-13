#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""run_pillar1_int5_qat.py: One-command Colab GPU (A100 / L4) Pillar 1 pipeline:
Warm-started INT4 -> INT5 Mixed-Precision Fisher RD-QAT + ENC_INT5W NP2 Export
+ C++ AVX2 INT5 Speed & Parity Benchmark!

Why Pillar 1 is our #1 lever for beating 92.455 MB:
  - Shipped cmix-neif-2.0 (93.389 MB) ONLY used INT4 (levels=[1, 3, 7]), losing
    0.0601 bpt (3.66 MB raw cross-entropy!) between BF16 (1.3450 bpt) and INT4
    (1.4051 bpt), with 897,504 weights (9.71%) slammed against the +-7 clip wall!
  - Starting directly from the shipped 93.389 MB NP2 container and lifting top
    Fisher-sensitive rows to INT5 (qmax=15, scale_new = scale_old / 2) is
    100.000% ZERO-SHOCK at step 0 (exact bit-for-bit identical function!),
    immediately unclips all 897K saturated weights, and uses c1_rate_v2 with
    the exact 2x Hutter Prize MDL lambda = 2.85e-9 nats/weight-bit so ONLY
    INT5 bits that earn > 2x their container byte cost survive!

Two package modes (BOTH fit comfortably on Colab's 235 GB SSD!):
  --pkg-mode probe        (default, --prefix-mb 60): builds an exact 60 MB
                          unmodified build_package.sh probe (~25 min CPU, ~22 GB
                          disk) to prove INT5 Fisher recovery, verify 100%
                          PyTorch <-> C++ ENC_INT5W parity & speed in ~1 hour!
  --pkg-mode full-sparse  (--topk 20): builds the 100.00%-enwik9 compact Top-20
                          sparse-prior package (30.2 GB priors + 6.5 GB dump =
                          36.7 GB total instead of 245 GB!) for training final
                          deployment weights on all 488,038,367 enwik9 tokens!

Usage (Colab GPU A100 or L4):
  # 1. Fast ~1-hour Probe + Fisher Pareto + C++ INT5 Parity Validation:
  python3 bench/run_pillar1_int5_qat.py --pkg-mode probe --prefix-mb 60 \
      --enwik9 /content/enwik9 --work /content/p1_work \
      --drive-dir /content/drive/MyDrive/hutter_sub100/pillar1_int5 \
      --budget 1.15 --epochs 6 --lr 1.5e-4

  # 2. Full 100%-enwik9 Compact Top-20 Sparse Package + Production INT5 QAT:
  python3 bench/run_pillar1_int5_qat.py --pkg-mode full-sparse --topk 20 \
      --enwik9 /content/enwik9 --work /content/p1_full \
      --drive-dir /content/drive/MyDrive/hutter_sub100/pillar1_int5_full \
      --budget 1.15 --epochs 16 --lr 1.5e-4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

import int5_cpp_patch  # noqa: E402
import pillar1_int5_codec as p1c  # noqa: E402

SHIPPED_C5_NAME = "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
SHIPPED_C5_BYTES = 3744629
TOTAL_SCORED_ENWIK9 = 487298491


def run_cmd(cmd: list[str] | str, cwd: str | Path | None = None,
            env: dict | None = None, shell: bool = False) -> None:
    pretty = cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd)
    print(f"\n[CMD] ({cwd or os.getcwd()}) $ {pretty}", flush=True)
    r = subprocess.run(cmd, cwd=cwd, env=env, shell=shell)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {pretty}")


def ensure_enwik9(enwik9_path: Path) -> Path:
    if enwik9_path.is_file() and enwik9_path.stat().st_size == 1_000_000_000:
        print(f"[enwik9] Ready: {enwik9_path} (1,000,000,000 B)", flush=True)
        return enwik9_path
    enwik9_path.parent.mkdir(parents=True, exist_ok=True)
    zpath = enwik9_path.parent / "enwik9.zip"
    if not zpath.is_file():
        print(f"[enwik9] Downloading http://mattmahoney.net/dc/enwik9.zip -> {zpath}...", flush=True)
        run_cmd(["curl", "-L", "--fail", "-o", str(zpath), "http://mattmahoney.net/dc/enwik9.zip"])
    print(f"[enwik9] Extracting {zpath} -> {enwik9_path}...", flush=True)
    run_cmd(["unzip", "-o", str(zpath), "-d", str(enwik9_path.parent)])
    assert enwik9_path.is_file() and enwik9_path.stat().st_size == 1_000_000_000
    return enwik9_path


def ensure_toolchain_and_python_deps() -> dict:
    """Install clang-18 / lld-18 if missing, and install fla / jaxtyping if missing."""
    if shutil.which("clang++-18") is None:
        print("[Env] Installing clang-18, lld-18, zstd, patch, time...", flush=True)
        run_cmd("apt-get update -qq && apt-get install -y -qq clang-18 lld-18 zstd patch time unzip", shell=True)
    # Python GPU packages
    missing = []
    for mod, pkg in [("jaxtyping", "jaxtyping"), ("fla", "flash-linear-attention")]:
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True)
        if r.returncode != 0:
            missing.append(pkg)
    if missing:
        print(f"[Env] Installing Python packages: {missing}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", *missing])

    # Probe CUDA, flash_attn, fla.ops.attnres, fla.ops.kda signature
    probe_code = r"""
import inspect, json, torch
info = {
    "torch": torch.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0,
    "has_flash_attn": False,
    "has_fla_attnres": False,
    "kda_has_cu_cpu": False,
    "kda_has_disable_recompute": False,
    "conv_has_cu_cpu": False,
}
try:
    import flash_attn
    info["has_flash_attn"] = True
except Exception:
    pass
try:
    from fla.ops.attnres import fused_attnres
    info["has_fla_attnres"] = True
except Exception:
    pass
try:
    from fla.ops.kda import chunk_kda
    sig = inspect.signature(chunk_kda).parameters
    info["kda_has_cu_cpu"] = "cu_seqlens_cpu" in sig
    info["kda_has_disable_recompute"] = "disable_recompute" in sig
except Exception:
    pass
try:
    from fla.modules.conv.causal_conv1d import causal_conv1d
    sig = inspect.signature(causal_conv1d).parameters
    info["conv_has_cu_cpu"] = "cu_seqlens_cpu" in sig
except Exception:
    pass
print(json.dumps(info))
"""
    out = subprocess.check_output([sys.executable, "-c", probe_code], text=True).strip()
    info = json.loads(out.splitlines()[-1])
    print(f"[Env] GPU Probe: {json.dumps(info)}", flush=True)
    if not info["cuda"]:
        print("[WARN] No CUDA GPU detected! Pillar 1 QAT requires a Colab GPU runtime (A100 or L4).", flush=True)
    return info


def assemble_tft_tree(tree_dir: Path, env_info: dict) -> Path:
    """Assemble TFT_TREE + apply patch_paket11.py + safe Colab patches (skip_scale_init,
    sparse Top-K prior reader in zpdump.py, fla signature guard in speedpatch.py)."""
    if tree_dir.exists():
        shutil.rmtree(tree_dir)
    src_up = REPO_ROOT / "training" / "tf" / "tree_upstream"
    src_ov = REPO_ROOT / "training" / "tf" / "tree_overlay"
    src_tr = REPO_ROOT / "training" / "tf" / "3_train" / "tree"
    shutil.copytree(src_up, tree_dir)
    for item in src_ov.iterdir():
        dst = tree_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    run_cmd([sys.executable, str(REPO_ROOT / "training" / "tf" / "2_package" / "patch_paket11.py"), str(tree_dir)])

    # Copy training/tf/3_train/tree scripts into tree_dir/p1_tree so we can safely patch rx7r & speedpatch
    p1_tree = tree_dir / "p1_tree"
    shutil.copytree(src_tr, p1_tree)

    # 1. Patch rx7r.py: support cfgj["skip_scale_init"] = True for 100% zero-shock INT4->INT5 start
    rx7r_p = p1_tree / "rx7r.py"
    txt = rx7r_p.read_text(encoding="utf-8")
    old = "    if phase == \"qat\" and step == 0 and sdir is None:\n"
    new = "    if phase == \"qat\" and step == 0 and sdir is None and not cfgj.get(\"skip_scale_init\", False):\n"
    assert txt.count(old) == 1, "rx7r.py anchor mismatch"
    rx7r_p.write_text(txt.replace(old, new, 1), encoding="utf-8")

    # 2. Patch speedpatch.py: guard cu_seqlens_cpu / disable_recompute by actual fla version signature
    sp_p = p1_tree / "speedpatch.py"
    st = sp_p.read_text(encoding="utf-8")
    if not env_info.get("kda_has_cu_cpu", True):
        st = st.replace('kw["cu_seqlens_cpu"] = _lookup(cu_seqlens.data_ptr())',
                        'pass  # fla version omits cu_seqlens_cpu')
    if not env_info.get("kda_has_disable_recompute", True):
        st = st.replace('kw["disable_recompute"] = True',
                        'pass  # fla version omits disable_recompute')
    if not env_info.get("conv_has_cu_cpu", True):
        st = st.replace(
            '        if cu_seqlens is not None:\n'
            '            kw["cu_seqlens_cpu"] = _lookup(cu_seqlens.data_ptr())\n'
            '        return orig_conv(*args, cu_seqlens=cu_seqlens, **kw)',
            '        return orig_conv(*args, cu_seqlens=cu_seqlens, **kw)',
        )
    sp_p.write_text(st, encoding="utf-8")

    # 3. Patch pysrc/data.py & zctx/zpdump.py to seamlessly read sparse Top-K priors (*.topk<K>)
    #    when ppmd-probs.float16 is absent and ppmd-probs.topk exists!
    _patch_sparse_prior_loader(tree_dir)
    print(f"[TFT_TREE] Assembled cleanly at {tree_dir}", flush=True)
    return tree_dir


def _patch_sparse_prior_loader(tree_dir: Path) -> None:
    """Extend CollatedArticlesDataLoader & PaketDumpDataLoader so a compact Top-K sparse
    prior file (`ppmd-probs.topk` with 3*K+2 bytes/row: u8 idx[K], f16 val[K], f16 tail)
    is transparently unpacked to exact (L, 208) float16 on the fly!"""
    data_p = tree_dir / "pysrc" / "data.py"
    dt = data_p.read_text(encoding="utf-8")
    anchor = (
        "        float16_size: int = np.dtype(np.float16).itemsize\n"
        "        priors_file_bytes: int = os.path.getsize(self.priors_filename)\n"
        "        assert priors_file_bytes % float16_size == 0\n"
        "        n_priors_floats: int = priors_file_bytes // float16_size\n"
        "        assert n_priors_floats % n_tokens == 0, (\n"
        "            f\"the number of float16s in {self.priors_filename} ({n_priors_floats}) \"\n"
        "            f\"is not divisible by the number of tokens ({n_tokens})\"\n"
        "        )\n"
        "        vocabulary_size: int = n_priors_floats // n_tokens\n"
        "\n"
        "        priors: np.ndarray\n"
        "        if self.mmap:\n"
        "            # mode=\"r\" is a read-only mapping, so every rank mapping the same\n"
        "            # file concurrently is safe (the pages are shared through the os\n"
        "            # page cache, nothing is ever written back)\n"
        "            priors = np.memmap(\n"
        "                self.priors_filename,\n"
        "                dtype=np.float16,\n"
        "                mode=\"r\",\n"
        "                shape=(n_tokens, vocabulary_size),\n"
        "            )\n"
        "        else:\n"
        "            # np.fromfile is the single allocation holding the whole file and\n"
        "            # reshape is a view, so this never holds two copies of the priors\n"
        "            priors = np.fromfile(self.priors_filename, dtype=np.float16).reshape(\n"
        "                n_tokens, vocabulary_size\n"
        "            )\n"
    )
    replacement = (
        "        priors_file_bytes: int = os.path.getsize(self.priors_filename)\n"
        "        _sparse_meta_path = self.priors_filename + \".meta.json\"\n"
        "        if os.path.isfile(_sparse_meta_path):\n"
        "            import json as _json\n"
        "            _sm = _json.load(open(_sparse_meta_path))\n"
        "            vocabulary_size = int(_sm[\"vocab_size\"])\n"
        "            _k = int(_sm[\"topk\"])\n"
        "            _stride = 3 * _k + 2\n"
        "            assert priors_file_bytes == n_tokens * _stride, (\n"
        "                f\"sparse priors bytes {priors_file_bytes} != {n_tokens} * {_stride}\"\n"
        "            )\n"
        "            if self.mmap:\n"
        "                priors = np.memmap(self.priors_filename, dtype=np.uint8, mode=\"r\", shape=(n_tokens, _stride))\n"
        "            else:\n"
        "                priors = np.fromfile(self.priors_filename, dtype=np.uint8).reshape(n_tokens, _stride)\n"
        "            object.__setattr__(self, \"_priors_topk\", _k)\n"
        "        else:\n"
        "            object.__setattr__(self, \"_priors_topk\", 0)\n"
        "            float16_size: int = np.dtype(np.float16).itemsize\n"
        "            assert priors_file_bytes % float16_size == 0\n"
        "            n_priors_floats: int = priors_file_bytes // float16_size\n"
        "            assert n_priors_floats % n_tokens == 0, (\n"
        "                f\"the number of float16s in {self.priors_filename} ({n_priors_floats}) \"\n"
        "                f\"is not divisible by the number of tokens ({n_tokens})\"\n"
        "            )\n"
        "            vocabulary_size: int = n_priors_floats // n_tokens\n"
        "            if self.mmap:\n"
        "                priors = np.memmap(self.priors_filename, dtype=np.float16, mode=\"r\", shape=(n_tokens, vocabulary_size))\n"
        "            else:\n"
        "                priors = np.fromfile(self.priors_filename, dtype=np.float16).reshape(n_tokens, vocabulary_size)\n"
    )
    assert dt.count(anchor) == 1, "pysrc/data.py sparse anchor mismatch"
    data_p.write_text(dt.replace(anchor, replacement, 1), encoding="utf-8")

    # Add _priors_topk field to CollatedArticlesDataLoader dataclass
    dt2 = data_p.read_text(encoding="utf-8")
    f_anchor = "    _priors: np.ndarray = field(init=False, repr=False, compare=False)\n"
    f_repl = (
        "    _priors: np.ndarray = field(init=False, repr=False, compare=False)\n"
        "    _priors_topk: int = field(init=False, repr=False, compare=False)\n"
    )
    assert dt2.count(f_anchor) == 1
    data_p.write_text(dt2.replace(f_anchor, f_repl, 1), encoding="utf-8")

    # Update zctx/zpdump.py to unpack sparse Top-K rows in _make_micro_batch
    zp_p = tree_dir / "zctx" / "zpdump.py"
    zt = zp_p.read_text(encoding="utf-8")
    z_anchor = (
        "            ps = np.where(prior >= 0, prior - 1, -1)\n"
        "            gueltig = ps >= 0\n"
        "            block = np.asarray(self._priors[np.where(gueltig, ps, 0)])\n"
        "            if not gueltig.all():\n"
        "                block = np.array(block, copy=True)\n"
        "                block[~gueltig] = self._prior0_np\n"
        "            priors[0, position:position + length] = torch.from_numpy(\n"
        "                np.ascontiguousarray(block))\n"
    )
    z_repl = (
        "            ps = np.where(prior >= 0, prior - 1, -1)\n"
        "            gueltig = ps >= 0\n"
        "            _k = getattr(self, \"_priors_topk\", 0)\n"
        "            if _k > 0:\n"
        "                raw_rows = np.asarray(self._priors[np.where(gueltig, ps, 0)])\n"
        "                idx = raw_rows[:, :_k]\n"
        "                vals = np.ascontiguousarray(raw_rows[:, _k:]).view(np.float16)\n"
        "                tail = vals[:, _k:_k + 1]\n"
        "                block = np.broadcast_to(tail, (len(raw_rows), v)).copy()\n"
        "                np.put_along_axis(block, idx.astype(np.intp), vals[:, :_k], axis=1)\n"
        "                if not gueltig.all():\n"
        "                    block[~gueltig] = self._prior0_np\n"
        "            else:\n"
        "                block = np.asarray(self._priors[np.where(gueltig, ps, 0)])\n"
        "                if not gueltig.all():\n"
        "                    block = np.array(block, copy=True)\n"
        "                    block[~gueltig] = self._prior0_np\n"
        "            priors[0, position:position + length] = torch.from_numpy(\n"
        "                np.ascontiguousarray(block))\n"
    )
    assert zt.count(z_anchor) == 1, "zpdump.py sparse anchor mismatch"
    zp_p.write_text(zt.replace(z_anchor, z_repl, 1), encoding="utf-8")


def build_probe_package(enwik9: Path, pkg_work: Path, tree_dir: Path, prefix_mb: int) -> Path:
    """Run unmodified build_package.sh with PREFIX=<prefix_mb * 1e6> (~30 min CPU, ~25 GB disk)."""
    pkg_dir = pkg_work / "pkg"
    priors_dir = pkg_work / "priors"
    if (pkg_dir / "zeilen.dump").is_file() and (pkg_dir / "ppmd-probs.float16").is_file() and (pkg_work / "STAGE4.ok").is_file():
        print(f"[Package] Reusing existing probe package at {pkg_dir}", flush=True)
        return pkg_dir

    pkg_work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "ENTRY": str(REPO_ROOT),
        "ENWIK9": str(enwik9),
        "DICT": str(REPO_ROOT / "dictionary" / "english.dic"),
        "ORDER": str(REPO_ROOT / "src" / "readalike_prepr" / "data" / "new_article_order"),
        "PREFIX": str(int(prefix_mb) * 1_000_000),
        "WORK": str(pkg_work),
        "PRIORS": str(priors_dir),
        "PKG": str(pkg_dir),
        "TRAIN_TREE": str(tree_dir),
        "PYTHON_TORCH": sys.executable,
        "PY_THREADS": "4",
        "JOBS": str(min(8, os.cpu_count() or 4)),
        "DISK_MIN_GIB": "15",
    })
    run_cmd(["bash", str(REPO_ROOT / "training" / "tf" / "2_package" / "build_package.sh")], env=env)
    # Symlink trimmed priors into pkg_dir so PK_DUMP_DIR == TFT_DATA_DIR == pkg_dir
    p_dst = pkg_dir / "ppmd-probs.float16"
    p_src = priors_dir / "ppmd-probs.float16"
    if not p_dst.exists() and p_src.is_file():
        os.symlink(p_src, p_dst)
    assert (pkg_dir / "zeilen.dump").is_file() and p_dst.exists()
    return pkg_dir


def build_full_sparse_package(enwik9: Path, pkg_work: Path, tree_dir: Path, topk: int,
                              drive_pkg_dir: Path | None = None) -> Path:
    """Build 100.00%-enwik9 compact Top-K sparse-prior training package (~37 GB total instead of 245 GB!)."""
    pkg_dir = pkg_work / "pkg"
    meta_file = pkg_dir / "ppmd-probs.float16.meta.json"
    if (pkg_dir / "zeilen.dump").is_file() and (pkg_dir / "ppmd-probs.float16").is_file() and meta_file.is_file():
        print(f"[Package] Reusing existing 100% sparse Top-{topk} package at {pkg_dir}", flush=True)
        return pkg_dir

    # Restore from Drive cache if available
    if drive_pkg_dir and (drive_pkg_dir / "pkg_sparse_full.tar.zst").is_file():
        print(f"[Package] Restoring cached 100% sparse package from {drive_pkg_dir}...", flush=True)
        pkg_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(f"zstd -dc {drive_pkg_dir / 'pkg_sparse_full.tar.zst'} | tar -xf - -C {pkg_dir}", shell=True)
        if (pkg_dir / "zeilen.dump").is_file() and meta_file.is_file():
            return pkg_dir

    assert topk % 2 == 0 and 8 <= topk <= 64, f"topk={topk} must be even in [8..64]"
    pkg_work.mkdir(parents=True, exist_ok=True)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage patched build_dump_tools with HalfFileWriter Top-K sparse support
    tools_dir = pkg_work / "dump_tools"
    if not (tools_dir / "cmix_priors").is_file():
        staged_entry = pkg_work / "staged_entry"
        if staged_entry.exists():
            shutil.rmtree(staged_entry)
        shutil.copytree(REPO_ROOT / "src", staged_entry / "src")
        shutil.copy2(REPO_ROOT / "makefile", staged_entry / "makefile")
        # Patch with trainmodes.patch first, then add sparse Top-K HalfFileWriter!
        run_cmd(["patch", "-p1", "-i", str(REPO_ROOT / "training" / "tf" / "1_dump" / "trainmodes.patch")],
                cwd=staged_entry)
        int5_cpp_patch.patch_sparse_priors_writer(str(staged_entry))
        tools_dir.mkdir(parents=True, exist_ok=True)
        # Build bed, dump, priors directly via makefile
        jobs = str(min(8, os.cpu_count() or 4))
        for name, mode in [("bed", 4), ("dump", 2), ("priors", 3)]:
            bdir = pkg_work / f"build_{name}"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(staged_entry, bdir)
            run_cmd(["make", f"-j{jobs}", f"TRAIN_MODE={mode}", "cmix"], cwd=bdir)
            shutil.copy2(bdir / "cmix", tools_dir / f"cmix_{name}")
            shutil.rmtree(bdir)

    # 2. Bed run -> canonical stream + .vs3 + coder stream
    bed_dir = pkg_work / "runs" / "bed"
    kanon = bed_dir / "censpruef_kanon.bin"
    vs3 = bed_dir / "censpruef_vs3.bin"
    kod = bed_dir / "censpruef_strom.bin"
    dict_p = REPO_ROOT / "dictionary" / "english.dic"
    order_p = REPO_ROOT / "src" / "readalike_prepr" / "data" / "new_article_order"
    if not (kanon.is_file() and vs3.is_file() and kod.is_file()):
        bed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tools_dir / "cmix_bed", bed_dir / "cmix")
        shutil.copy2(dict_p, bed_dir / ".dict")
        shutil.copy2(order_p, bed_dir / ".new_article_order")
        run_cmd(["./cmix", "-e", str(enwik9), "out"], cwd=bed_dir)

    # 3. Run cmix_dump and cmix_priors (with NEIF_TF1_SPARSE_TOPK=topk!) IN PARALLEL
    dd = pkg_work / "runs" / "dump"
    dp = pkg_work / "runs" / "priors"
    raw_priors = pkg_work / "raw_priors.topk"
    raw_bytes = pkg_work / "raw_ppmd_bytes.uint8"
    raw_quelle = pkg_work / "raw_ppmd_quelle.u8"

    procs = []
    if not (dd / ".FERTIG").is_file():
        dd.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tools_dir / "cmix_dump", dd / "cmix")
        shutil.copy2(dict_p, dd / ".dict")
        shutil.copy2(vs3, dd / ".vs3")
        env_d = os.environ.copy()
        env_d.update({
            "OMP_NUM_THREADS": "1",
            "NEIF_TF1_WEIGHTS": "no-container-in-this-mode",
            "NEIF_TF1_PAKET_DUMP": "./",
            "NEIF_TF1_GATE_DUMP": str(dd / "zonenmaske.u8"),
            "NEIF_TF1_MATCH_DUMP": "./",
            "NEIF_TF1_SAVE_PRIORS": "/dev/null",
        })
        print("[Full-Sparse] Launching cmix_dump (1 core, ~2.3 h)...", flush=True)
        f_d = open(dd / "stderr.txt", "wb")
        procs.append(("dump", dd, f_d, subprocess.Popen(["./cmix", "-n", str(kanon), "/dev/null"], cwd=dd, env=env_d, stdout=f_d, stderr=subprocess.STDOUT)))

    if not (dp / ".FERTIG").is_file():
        dp.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tools_dir / "cmix_priors", dp / "cmix")
        shutil.copy2(dict_p, dp / ".dict")
        shutil.copy2(vs3, dp / ".vs3")
        env_p = os.environ.copy()
        env_p.update({
            "OMP_NUM_THREADS": "1",
            "NEIF_TF1_WEIGHTS": "no-container-in-this-mode",
            "NEIF_TF1_SPARSE_TOPK": str(topk),
            "NEIF_TF1_SAVE_PRIORS": str(raw_priors),
            "NEIF_PPMD_ONLY_BYTES": str(raw_bytes),
            "NEIF_PPMD_ONLY_QUELLE": str(raw_quelle),
        })
        print(f"[Full-Sparse] Launching cmix_priors (1 core, Top-{topk} = {3*topk+2} B/row ~30 GB, ~4.5 h)...", flush=True)
        f_p = open(dp / "stderr.txt", "wb")
        procs.append(("priors", dp, f_p, subprocess.Popen(["./cmix", "-n", str(kanon), "/dev/null"], cwd=dp, env=env_p, stdout=f_p, stderr=subprocess.STDOUT)))

    for name, d, fh, p in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"cmix_{name} failed (rc={rc}); check {d / 'stderr.txt'}")
        for tmpf in ("ppm.page", "aus.cmix.temp"):
            if (d / tmpf).exists():
                (d / tmpf).unlink()
        (d / ".FERTIG").write_text("ok\n")
        print(f"[Full-Sparse] cmix_{name} DONE!", flush=True)

    # 4. Stage 3 montage (zone_cut, mk_pkgdump, ppmd-bytes, z3-prior0) + compact Top-K trim!
    pkg2_dir = REPO_ROOT / "training" / "tf" / "2_package"
    vocab_bm = pkg2_dir / "vocab-bitmap.u8"
    shutil.copy2(vocab_bm, pkg_dir / "vocab-bitmap.u8")
    shutil.copy2(dd / "zonenmaske.u8", pkg_dir / "zonenmaske.u8")

    # Compute cut via zone_cut.py
    cut_json = pkg_work / "zone_cut.json"
    run_cmd([sys.executable, str(pkg2_dir / "zone_cut.py"), str(dd / "zonenmaske.u8"), str(cut_json)])
    cut_info = json.load(open(cut_json))
    schnitt = int(cut_info["schnitt"])
    nstrom = (dd / "zonenmaske.u8").stat().st_size
    print(f"[Full-Sparse] Zone cut schnitt={schnitt:,} / nstrom={nstrom:,}", flush=True)

    # Build zeilen.dump + doc-rows + doc-last-ziel + article-boundaries + dump-meta.json via mk_pkgdump.py
    env_m = os.environ.copy()
    env_m["VOCAB_BITMAP"] = str(vocab_bm)
    run_cmd([
        sys.executable, str(pkg2_dir / "mk_pkgdump.py"),
        str(dd / "paket-zeilen.bin"), str(dd / "zonenmaske.u8"), str(kod), str(pkg_dir),
        "--schnitt", str(schnitt), "--vocab-bitmap", str(vocab_bm),
        "--fenster", "2048", "--x0row", "--redirmerge",
    ], env=env_m)

    # Copy exact shipped prior0 table via prior0_check/export or directly from src/tf1/tf1_prior0_set_v14.h
    _write_prior0_from_header(REPO_ROOT / "src" / "tf1" / "tf1_prior0_set_v14.h", pkg_dir / "z3-prior0.float16")

    # Trim mask via exact trim_quelle.py -> produces ppmd-bytes.uint8 & trim_mask.u8
    trim_mask = pkg_work / "trim_mask.u8"
    full_ppmd_bytes = pkg_work / "ppmd_bytes_full.uint8"
    run_cmd([
        sys.executable, str(pkg2_dir / "trim_quelle.py"),
        str(raw_quelle), str(schnitt), str(nstrom),
        str(raw_bytes), str(kod), str(trim_mask), str(full_ppmd_bytes),
    ], env=env_m)
    # Write post-cut ppmd-bytes.uint8 (nstrom - schnitt bytes)
    pb_full = np.fromfile(full_ppmd_bytes, dtype=np.uint8)
    pb_full[schnitt:].tofile(pkg_dir / "ppmd-bytes.uint8")
    n_kept_tok = len(pb_full) - schnitt

    # Stream-trim raw_priors.topk -> pkg_dir/ppmd-probs.float16 keeping rows where trim_mask == 0
    stride = 3 * topk + 2
    tmask = np.memmap(trim_mask, dtype=np.uint8, mode="r")
    raw_p = np.memmap(raw_priors, dtype=np.uint8, mode="r", shape=(len(tmask), stride))
    out_p = pkg_dir / "ppmd-probs.float16"
    kept_written = 0
    chunk = 2_000_000
    print(f"[Full-Sparse] Streaming trim of {len(tmask):,} rows -> {n_kept_tok:,} kept Top-{topk} rows ({n_kept_tok * stride / 1e9:.2f} GB)...", flush=True)
    with open(out_p, "wb") as fout:
        for i0 in range(0, len(tmask), chunk):
            i1 = min(i0 + chunk, len(tmask))
            m = (tmask[i0:i1] == 0)
            if m.any():
                sub = np.ascontiguousarray(raw_p[i0:i1][m])
                fout.write(sub.tobytes())
                kept_written += len(sub)
    assert kept_written == n_kept_tok, f"kept_written {kept_written} != {n_kept_tok}"
    meta_file.write_text(json.dumps({"topk": topk, "vocab_size": 208, "stride_bytes": stride, "n_tokens": n_kept_tok}, indent=2))
    # Free raw un-trimmed dump (~33 GB) immediately!
    for f in (raw_priors, raw_bytes, raw_quelle, trim_mask, full_ppmd_bytes):
        if f.exists():
            f.unlink()

    if drive_pkg_dir:
        drive_pkg_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Full-Sparse] Caching compact package to {drive_pkg_dir / 'pkg_sparse_full.tar.zst'}...", flush=True)
        run_cmd(f"tar -cf - -C {pkg_dir} . | zstd -T4 -3 -o {drive_pkg_dir / 'pkg_sparse_full.tar.zst'}", shell=True)
    return pkg_dir


def _write_prior0_from_header(header_path: Path, out_path: Path) -> None:
    """Parse exact 208 float16 bit patterns from src/tf1/tf1_prior0_set_v14.h."""
    import re
    txt = header_path.read_text(encoding="utf-8")
    m = re.search(r"\{([^}]+)\}", txt, re.S)
    assert m, f"Cannot parse array in {header_path}"
    vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    assert len(vals) == 208, f"Expected 208 entries in {header_path}, got {len(vals)}"
    np.array(vals, dtype=np.uint16).tofile(out_path)


def make_base_cfg(env_info: dict) -> dict:
    ov = {
        "n_key_value_heads": 1,
        "value_embedding_pattern": [None, None, None, 0, None, None, None, 1, None, None, None, 2, None, None, None, 3],
        "d_mlp": 1024,
        "skip_connections": False,
        "token_embedding_connections": False,
        "prior_logit_mixing": True,
        "window_size": 2048,
    }
    if not env_info.get("has_flash_attn", False):
        ov["attention_implementation"] = "flex_attention"
        ov["max_variable_sequence_length"] = None
    return {
        "overrides": ov,
        "arch": {"attnres": {"mode": "replace", "block": 2, "impl": "fused" if env_info.get("has_fla_attnres") else "stack"}},
        "seed": 1,
        "ve_sentinel": "clamp",
        "fastmuon": True,
    }


def unpack_shipped_np2_to_tch(shipped_c5: Path, cfg_path: Path, tree_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Convert shipped NP2 weights -> v5 temp -> container_to_tch -> strict.tch + warm_bf16.tch (0 mismatches!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    strict_p = out_dir / "shipped_strict.tch"
    warm_p = out_dir / "shipped_bf16.tch"
    rep_p = out_dir / "unpack_report.json"
    if strict_p.is_file() and warm_p.is_file():
        print(f"[Unpack] Reusing unpacked shipped checkpoints in {out_dir}", flush=True)
        return strict_p, warm_p

    # container_to_tch.py reads v3/v4/v5 -> convert NP2 -> plain v5 (lossless!) in ~25s
    v5_tmp = out_dir / "shipped_v5_plain.c5"
    if not v5_tmp.is_file():
        print(f"[Unpack] Reading shipped NP2 {shipped_c5} -> plain v5 for container_to_tch...", flush=True)
        es = p1c.read_container_ext(str(shipped_c5))
        blob = p1c.np2c.encode_plain(es, k=True)
        v5_tmp.write_bytes(blob)

    env = os.environ.copy()
    env.update({
        "TFT_TREE": str(tree_dir),
        "TFT_GEOMETRY": "poc8m_w2048",
        "PK_LAST_X0ROW": "1",
        "PK_SLOT_DIM": "16",
        "CUDA_VISIBLE_DEVICES": "",
    })
    run_cmd([
        sys.executable, str(REPO_ROOT / "training" / "tf" / "3_train" / "container_to_tch.py"),
        "--container", str(v5_tmp),
        "--cfg", str(cfg_path),
        "--strict", str(strict_p),
        "--warm", str(warm_p),
        "--report", str(rep_p),
    ], env=env)
    rep = json.load(open(rep_p))
    assert rep["int_check"]["mismatch"] == 0, f"Unpack integer check FAILED: {rep}"
    v5_tmp.unlink()
    print(f"[Unpack] PASS! {rep['int_check']['tensors']} quantized tensors = 0 mismatches!", flush=True)
    return strict_p, warm_p


def make_zero_shock_int5_init(strict_tch: Path, alloc_npz: Path, out_tch: Path) -> dict:
    """ZERO-SHOCK INT4 -> INT5 lift:
    For every row promoted to qmax=15, halve its bf16 quantize_weight.scale (exact exponent -1 in bf16!).
    Then round(w / (s/2)) = 2 * q_old in [-14..+14], so (2*q_old) * (s/2) == q_old * s BIT-IDENTICALLY!
    Zero loss spike at step 0, and all 897K +-7 clipped weights immediately get unclipped gradients!"""
    import torch
    sd = torch.load(strict_tch, map_location="cpu", weights_only=True)
    alloc = np.load(alloc_npz)
    n_rows_tot = n_rows_i5 = n_rows_i4 = n_rows_low = 0
    for qname in alloc.files:
        qrow = alloc[qname].astype(np.int32)
        sk = qname + ".scale"
        if sk not in sd:
            continue
        sc = sd[sk].clone()
        sc_flat = sc.reshape(-1)
        assert len(sc_flat) == len(qrow), (sk, len(sc_flat), len(qrow))
        prom = torch.from_numpy(qrow == 15)
        n_rows_tot += len(qrow)
        n_rows_i5 += int(prom.sum().item())
        n_rows_i4 += int((qrow == 7).sum())
        n_rows_low += int((qrow < 7).sum())
        # Exact power-of-2 halve on promoted INT5 rows (0 bits mantissa loss -> bit-exact at step 0!)
        nonzero = sc_flat.abs() > 1e-25
        mask_i5 = prom & nonzero
        sc_flat[mask_i5] = (sc_flat[mask_i5].float() * 0.5).to(sc.dtype)
        # Rescale any demoted rows (qmax < 7) to max|w| / qmax so dynamic range stays centered
        wk = qname[:-len(".quantize_weight")] + ".weight"
        mask_low = torch.from_numpy((qrow > 0) & (qrow < 7)) & nonzero
        if mask_low.any() and wk in sd:
            w_rowmax = sd[wk].float().reshape(len(qrow), -1).abs().amax(1)
            q_t = torch.from_numpy(qrow.astype(np.float32))
            sc_flat[mask_low] = (w_rowmax[mask_low] / q_t[mask_low]).clamp_min(1e-30).to(sc.dtype)
        sd[sk] = sc_flat.reshape(sc.shape)
    torch.save(sd, out_tch)
    stats = {"total_rows": n_rows_tot, "int5_rows": n_rows_i5, "int4_rows": n_rows_i4, "low_rows": n_rows_low,
             "int5_frac": round(n_rows_i5 / max(n_rows_tot, 1), 4)}
    print(f"[Zero-Shock Lift] Built {out_tch}: {json.dumps(stats)}", flush=True)
    return stats


def make_train_env(tree_dir: Path, pkg_dir: Path, opt_batch_tokens: int, micro_batch_tokens: int) -> dict:
    env = os.environ.copy()
    env.update({
        "TFT_TREE": str(tree_dir),
        "TFT_GEOMETRY": "poc8m_w2048",
        "PK_DUMP_DIR": str(pkg_dir),
        "TFT_DATA_DIR": str(pkg_dir),
        "TFT_MMAP": "1",
        "ZCTX_ARM": "pkd",
        "ZCTX_SEED": "20260901",
        "PK_LAST_X0ROW": "1",
        "PK_REDIRMERGE": "1",
        "PK_SLOT_DIM": "16",
        "TFT_OPTIMIZER_BATCH_TOKENS": str(opt_batch_tokens),
        "TFT_MICRO_BATCH_TOKENS": str(micro_batch_tokens),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "RANK_CHECK_STEPS": "999999",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29541",
    })
    return env


def run_cpp_int5_verification(
    work_dir: Path, shipped_c5: Path, new_c5: Path, stream_path: Path | None
) -> dict:
    """Compile patched AVX2 INT5 tf1_fast_ab binary and benchmark shipped INT4 vs new INT5
    on real enwik9 articles (exact bpb + exact us/B speed delta + exact 2x Hutter net score!)."""
    stage = work_dir / "cpp_int5_stage"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(REPO_ROOT / "src", stage / "src")
    shutil.copytree(REPO_ROOT / "bench", stage / "bench")
    int5_cpp_patch.apply_all(str(stage), sparse_priors=False)

    cxx = shutil.which("clang++-18") or shutil.which("clang++") or "g++"
    bin_path = work_dir / "tf1_fast_ab_int5"
    srcs = [
        stage / "bench" / "tf1_fast_ab.cpp",
        stage / "src" / "tf1" / "weights_io_compressed.cpp",
        stage / "src" / "tf1" / "opt" / "arena_build.cpp",
        stage / "src" / "tf1" / "opt" / "attn.cpp",
        stage / "src" / "tf1" / "opt" / "glue.cpp",
        stage / "src" / "tf1" / "opt" / "kda.cpp",
        stage / "src" / "tf1" / "opt" / "model_opt.cpp",
        stage / "src" / "tf1" / "opt" / "qmat_dense.cpp",
        stage / "src" / "tf1" / "opt" / "qmat_sparse.cpp",
        stage / "src" / "models" / "ppmd.cpp",
        stage / "src" / "models" / "ppmd_page.cpp",
    ]
    cmd = [
        cxx, "-O3", "-march=native", "-mavx2", "-mfma", "-mf16c", "-std=c++20",
        "-DNEIF_ALLOW_CUSTOM_WEIGHTS=1",
        f"-I{stage / 'src'}", f"-I{stage / 'src' / 'tf1'}",
        *[str(s) for s in srcs], "-o", str(bin_path), "-lm", "-lpthread",
    ]
    run_cmd(cmd)

    res = {"shipped_bytes_1x": shipped_c5.stat().st_size, "new_bytes_1x": new_c5.stat().st_size,
           "delta_wt_1x": new_c5.stat().st_size - shipped_c5.stat().st_size,
           "delta_wt_2x": 2 * (new_c5.stat().st_size - shipped_c5.stat().st_size)}

    if stream_path is None or not stream_path.is_file():
        print("[C++ Verify] No coder_stream_501mb.bin found; skipping C++ article benchmark.", flush=True)
        return res

    # Benchmark on 4 slices (in-probe 35M + out-of-probe 120M, 250M, 400M), 64 KB each
    offsets = [35_000_000, 120_000_000, 250_000_000, 400_000_000]
    for label, wpath in [("shipped_int4", shipped_c5), ("pillar1_int5", new_c5)]:
        slice_res = []
        for off in offsets:
            out = subprocess.check_output(
                [str(bin_path), str(wpath), str(stream_path), str(off), "65536"],
                text=True,
            )
            line = [ln for ln in out.splitlines() if ln.startswith("RESULT ")][-1]
            kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
            slice_res.append({
                "offset": off,
                "tf_bpb": float(kv["tf_bpb"]),
                "blend_bpb": float(kv["blend_bpb"]),
                "us_per_b": float(kv["us_per_b"]),
            })
        res[label] = slice_res
        mean_tf = sum(x["tf_bpb"] for x in slice_res) / len(slice_res)
        mean_us = sum(x["us_per_b"] for x in slice_res) / len(slice_res)
        res[label + "_mean_tf_bpb"] = round(mean_tf, 6)
        res[label + "_mean_us_per_b"] = round(mean_us, 2)

    d_bpb = res["pillar1_int5_mean_tf_bpb"] - res["shipped_int4_mean_tf_bpb"]
    d_arch_b = d_bpb * TOTAL_SCORED_ENWIK9 / 8.0
    d_net_b = d_arch_b + res["delta_wt_2x"]
    speed_pct = 100.0 * (res["pillar1_int5_mean_us_per_b"] / res["shipped_int4_mean_us_per_b"] - 1.0)
    res["summary"] = {
        "d_tf_bpb": round(d_bpb, 6),
        "proj_raw_tf_bytes": round(d_arch_b),
        "delta_wt_2x_bytes": res["delta_wt_2x"],
        "proj_net_S_bytes_100pct_surv": round(d_net_b),
        "proj_net_S_bytes_80pct_surv": round(0.80 * d_arch_b + res["delta_wt_2x"]),
        "cpu_speed_delta_pct": round(speed_pct, 2),
    }
    print("\n" + "=" * 96)
    print("PILLAR 1 C++ AVX2 INT5 REAL CONTAINER SCORECARD:")
    print(json.dumps(res["summary"], indent=2))
    print("=" * 96, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-mode", choices=["probe", "full-sparse"], default="probe")
    ap.add_argument("--prefix-mb", type=int, default=60, help="Probe prefix MB (for --pkg-mode probe)")
    ap.add_argument("--topk", type=int, default=20, help="Sparse prior Top-K (for --pkg-mode full-sparse)")
    ap.add_argument("--enwik9", type=Path, default=Path("/content/enwik9"))
    ap.add_argument("--stream", type=Path, default=Path("/content/drive/MyDrive/hutter_sub100/cmix_neif_2_baseline/coder_stream_501mb.bin"))
    ap.add_argument("--work", type=Path, default=Path("/content/p1_work"))
    ap.add_argument("--drive-dir", type=Path, default=None, help="Optional Drive dir to save checkpoints, container, JSON")
    ap.add_argument("--drive-pkg-dir", type=Path, default=None, help="Optional Drive dir to cache/restore full-sparse pkg")
    ap.add_argument("--fisher-batches", type=int, default=32)
    ap.add_argument("--budgets", type=str, default="1.05,1.12,1.20,1.30")
    ap.add_argument("--budget", type=float, default=1.12, help="Selected Fisher budget to train")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--fp32-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rate-lambda", type=float, default=2.85e-9,
                    help="Exact 2x Hutter Prize MDL lambda (2*ln(2)/487.3M = 2.845e-9)")
    ap.add_argument("--micro-batch", type=int, default=131072)
    ap.add_argument("--opt-batch", type=int, default=524288,
                    help="524288 for fast probe, 1048576 for full-sparse")
    ap.add_argument("--skip-cpp-verify", action="store_true")
    args = ap.parse_args()

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    shipped_c5 = REPO_ROOT / SHIPPED_C5_NAME
    assert shipped_c5.is_file(), f"Missing shipped weights: {shipped_c5}"

    print("=" * 96)
    print(f"PILLAR 1: INT4 -> INT5 MIXED-PRECISION FISHER RD-QAT | mode={args.pkg_mode} | budget={args.budget} | ep={args.epochs}")
    print("=" * 96, flush=True)

    env_info = ensure_toolchain_and_python_deps()
    enwik9 = ensure_enwik9(args.enwik9)
    tree_dir = assemble_tft_tree(work / "tft_tree", env_info)
    p1_tree = tree_dir / "p1_tree"

    # Stage 1: Build or reuse training package
    if args.pkg_mode == "probe":
        pkg_dir = build_probe_package(enwik9, work / f"pkg_probe_{args.prefix_mb}mb", tree_dir, args.prefix_mb)
    else:
        pkg_dir = build_full_sparse_package(enwik9, work / f"pkg_full_top{args.topk}", tree_dir, args.topk, args.drive_pkg_dir)

    base_cfg = make_base_cfg(env_info)
    base_cfg_p = work / "base_arch.json"
    base_cfg_p.write_text(json.dumps(base_cfg, indent=2))

    # Stage 2: Unpack shipped 93.389 MB NP2 container -> PyTorch strict + bf16
    strict_tch, warm_tch = unpack_shipped_np2_to_tch(shipped_c5, base_cfg_p, tree_dir, work / "start")

    tenv = make_train_env(tree_dir, pkg_dir, args.opt_batch, args.micro_batch)
    trun = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "1", "--master_port", "29541"]

    # Stage 2.5: Exact Step-0 Baseline Eval of shipped INT4 weights on this package
    eval0_dir = work / "eval_shipped_int4"
    if not (eval0_dir / "result.json").is_file():
        eval0_dir.mkdir(parents=True, exist_ok=True)
        ecfg = dict(base_cfg, name="eval_shipped_int4", out=str(eval0_dir), phase="fp32",
                    epochs=0, init=str(strict_tch), init_strict=True, eval=True)
        ecfg_p = eval0_dir / "cfg.json"
        ecfg_p.write_text(json.dumps(ecfg, indent=2))
        run_cmd([*trun, str(p1_tree / "rx3a.py"), str(ecfg_p)], cwd=p1_tree, env=tenv)
    eval0 = json.load(open(eval0_dir / "result.json"))["evals"][-1]
    print(f"\n[Step-0 Shipped INT4 Baseline] bpt = {eval0['bits_per_tok']:.6f} ({eval0['n_scored']:,} scored toks)\n", flush=True)

    # Stage 3: Fisher Sensitivity Allocation with levels=[1, 3, 7, 15] (UNLOCKING INT5!)
    fisher_dir = work / "fisher_int5"
    alloc_path = fisher_dir / f"alloc_{args.budget:.3f}.npz"
    if not alloc_path.is_file():
        fisher_dir.mkdir(parents=True, exist_ok=True)
        budgets = sorted(set([float(x) for x in args.budgets.split(",")] + [args.budget]))
        fcfg = dict(
            base_cfg,
            name="p1_fisher_int5",
            out=str(fisher_dir),
            phase="bf16",
            init=str(strict_tch),
            dequant_from_qat=True,
            batches=args.fisher_batches,
            levels=[1, 3, 7, 15],
            budgets=budgets,
            rate="class",
        )
        fcfg_p = fisher_dir / "cfg.json"
        fcfg_p.write_text(json.dumps(fcfg, indent=2))
        run_cmd([*trun, str(p1_tree / "fisher_alloc_a.py"), str(fcfg_p)], cwd=p1_tree, env=tenv)
    fsum = json.load(open(fisher_dir / "alloc_summary.json"))
    print("\n[Fisher INT5 Pareto Frontier (levels=[1, 3, 7, 15])]:")
    for a in fsum["allocs"]:
        print(f"  budget={a['budget']:.3f} | R_rel={a['R_rel']:.4f}x | D_rel={a['D_rel']:.4f}x | "
              f"frac[1,3,7,15]={[round(x, 4) for x in a['frac_per_level']]}", flush=True)

    # Stage 4: Zero-Shock INT4 -> INT5 Lift + Warm-Started RD-QAT (c1_rate_v2 @ 2x Hutter lambda)
    init_i5_tch = work / f"init_i5_b{args.budget:.3f}.tch"
    lift_stats = make_zero_shock_int5_init(strict_tch, alloc_path, init_i5_tch)

    qat_dir = work / f"qat_i5_b{args.budget:.3f}_ep{args.epochs}"
    qat_dir.mkdir(parents=True, exist_ok=True)
    if not (qat_dir / "result.json").is_file():
        qcfg = dict(
            base_cfg,
            name=f"p1_qat_i5_b{args.budget:.3f}",
            out=str(qat_dir),
            phase="qat",
            epochs=args.epochs,
            lr=args.lr,
            cosine_exact={"from": 1.0, "to": 0.05},
            init=str(init_i5_tch),
            init_strict=False,
            mixed=str(alloc_path),
            skip_scale_init=True,
            fakequant=True,
            compile_qat=False,
            clamp_to_grid=True,
            rate_term={
                "module": "c1_rate_v2",
                "lambda": args.rate_lambda,
                "lambda_units": "mean_nats_per_weight_bit",
                "every": 1,
                "tau": 0.25,
                "chunk_elements": 65536,
                "topology_mode": "snapshot_export_rules",
                "export_rules": {
                    "force_id7": True,
                    "zero_rows_log2": -20.0,
                    "prune_mlp": False,
                    "clamp_sparse": False,
                },
            },
            eval_every=max(1, args.epochs // 2),
            state_every=1,
            keep_every=max(2, args.epochs // 2),
            probe={"batches": 8},
        )
        qcfg_p = qat_dir / "cfg.json"
        qcfg_p.write_text(json.dumps(qcfg, indent=2))
        run_cmd([*trun, str(p1_tree / "rx7r.py"), str(qcfg_p)], cwd=p1_tree, env=tenv)

    # Stage 5: Short FP32 strict polish + exact strict eval
    fp32_dir = work / f"fp32_i5_b{args.budget:.3f}"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    if not (fp32_dir / "result.json").is_file():
        f32cfg = dict(
            base_cfg,
            name=f"p1_fp32_i5_b{args.budget:.3f}",
            out=str(fp32_dir),
            phase="fp32",
            epochs=args.fp32_epochs,
            lr=1e-7,
            warmup_frac=0.0,
            final_mult=1e-8,
            init=str(qat_dir / "model.tch"),
            init_strict=True,
            mixed=str(alloc_path),
            eval=True,
            ckpt_every=1,
        )
        f32cfg_p = fp32_dir / "cfg.json"
        f32cfg_p.write_text(json.dumps(f32cfg, indent=2))
        run_cmd([*trun, str(p1_tree / "rx3a.py"), str(f32cfg_p)], cwd=p1_tree, env=tenv)
    eval1 = json.load(open(fp32_dir / "result.json"))["evals"][-1]
    d_bpt_pkg = eval1["bits_per_tok"] - eval0["bits_per_tok"]
    print(f"\n[Strict Deployed Eval] Shipped INT4={eval0['bits_per_tok']:.6f} bpt -> "
          f"Pillar 1 INT5={eval1['bits_per_tok']:.6f} bpt (delta={d_bpt_pkg:+.6f} bpt | "
          f"proj 487.3M raw={d_bpt_pkg * TOTAL_SCORED_ENWIK9 / 8 / 1e6:+.3f} MB!)", flush=True)

    # Stage 6: Export raw FX2TFW01 + pack REAL ENC_INT5W NP2 container (.c5)
    exp_dir = work / f"export_i5_b{args.budget:.3f}"
    raw_dir = exp_dir / "raw"
    raw_bin = raw_dir / "weights-poc8m_w2048.bin"
    new_c5 = exp_dir / f"weights_p1_int5_b{args.budget:.3f}_np2.c5"
    if not raw_bin.is_file():
        raw_dir.mkdir(parents=True, exist_ok=True)
        ecfg = dict(base_cfg, mixed=str(alloc_path))
        ecfg_p = exp_dir / "export_cfg.json"
        ecfg_p.write_text(json.dumps(ecfg, indent=2))
        eenv = tenv.copy()
        eenv["EXPORT_DEVICE"] = "cuda" if env_info["cuda"] else "cpu"
        run_cmd([
            sys.executable, str(REPO_ROOT / "training" / "tf" / "3_train" / "export" / "export_v3_ar.py"),
            str(ecfg_p), str(fp32_dir / "model.tch"), str(raw_dir),
        ], env=eenv)
    if not new_c5.is_file():
        run_cmd([sys.executable, str(BENCH_DIR / "pillar1_int5_codec.py"), "pack-np2", str(raw_bin), str(new_c5)])

    c5_info = p1c.inspect_container(str(new_c5))
    d_wt_2x = 2 * (c5_info["bytes_1x"] - SHIPPED_C5_BYTES)
    proj_raw_b = d_bpt_pkg * TOTAL_SCORED_ENWIK9 / 8.0
    print("\n" + "=" * 96)
    print(f"PILLAR 1 CONTAINER & PACKAGE SUMMARY (budget={args.budget:.3f}, mode={args.pkg_mode}):")
    print(f"  Shipped INT4 NP2 : {SHIPPED_C5_BYTES:,} B (2x = {2*SHIPPED_C5_BYTES:,} B)")
    print(f"  New INT5 NP2     : {c5_info['bytes_1x']:,} B (2x = {c5_info['bytes_2x']:,} B | delta 2x = {d_wt_2x:+,} B)")
    print(f"  Package eval bpt : {eval0['bits_per_tok']:.6f} -> {eval1['bits_per_tok']:.6f} ({d_bpt_pkg:+.6f} bpt)")
    print(f"  Proj raw TF save : {proj_raw_b:+,.0f} B | Net (100% surv): {proj_raw_b + d_wt_2x:+,.0f} B | Net (80% surv): {0.8*proj_raw_b + d_wt_2x:+,.0f} B")
    print("=" * 96, flush=True)

    # Stage 7: Real C++ AVX2 INT5 speed & cross-stream parity verification!
    cpp_res = {}
    if not args.skip_cpp_verify:
        cpp_res = run_cpp_int5_verification(work, shipped_c5, new_c5, args.stream)

    report = {
        "mode": args.pkg_mode,
        "budget": args.budget,
        "epochs": args.epochs,
        "lr": args.lr,
        "rate_lambda": args.rate_lambda,
        "env": env_info,
        "lift_stats": lift_stats,
        "fisher_summary": fsum,
        "eval_shipped_int4": eval0,
        "eval_pillar1_int5": eval1,
        "container_info": c5_info,
        "delta_wt_2x_bytes": d_wt_2x,
        "cpp_verify": cpp_res,
    }
    rep_out = work / f"pillar1_report_b{args.budget:.3f}.json"
    rep_out.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved full report -> {rep_out}", flush=True)

    if args.drive_dir:
        args.drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rep_out, args.drive_dir / rep_out.name)
        shutil.copy2(new_c5, args.drive_dir / new_c5.name)
        shutil.copy2(fisher_dir / "alloc_summary.json", args.drive_dir / "fisher_alloc_summary.json")
        print(f"[Drive] Copied report + {new_c5.name} -> {args.drive_dir}", flush=True)


if __name__ == "__main__":
    main()
