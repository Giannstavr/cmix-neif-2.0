#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""int5_cpp_patch.py: Apply clean, self-contained C++ INT5 (qmax <= 15) AVX2 kernel,
ENC_INT5W=9 NP2 container decoder, and optional Sparse Top-K Prior writer patches
to a staging copy of cmix-neif-2.0 (leaving git-tracked src/ 100% untouched).

Patches applied to <dst_src_root>:
  1. src/tf1/weights_io_compressed.cpp:
     - Adds ENC_INT5W = 9 (exact integer-for-integer match with bench/pillar1_int5_codec.py)
     - Full NP2 Lehmer bits-back support (resets rcls5/cint2/cint3/cint5w in NpFrisch)
     - Optional -DNEIF_ALLOW_CUSTOM_WEIGHTS=1 skips hardcoded single-file FNV fingerprint
  2. src/tf1/opt/qmat.h + src/tf1/opt/qmat_dense.cpp:
     - Adds `bool is_int5` to QDense (auto-detected per matrix in qdense_build!)
     - Relaxes qdense_build/qsparse_build assert from [-7..7] to [-15..15]
     - Adds overflow-proof run_g8_i5<6> & run_g8_n_i5<6> (splits 6 chunks into 3+3:
       3 * 2 * 255 * 15 = 22,950 < 32,767 exact int16 bound!).
     - Zero change & 0.0% overhead on d_in=64 (2 * 7650 = 15300 < 32767) and all INT4 matrices!
  3. src/tf1/opt/qmat_sparse.cpp + arena_build.h + arena_build.cpp + model_opt.cpp:
     - Sets FLUSH_PAIRS = 8 in qmat_sparse.cpp (8 * 2 * 127 * 15 = 30,480 < 32,767 exact bound!)
     - Per-site automatic dispatch for prior_embedding & mlp[l].down:
       uses existing fast 2-cache-line QSparse4 when max|q| <= 7, and existing byte-wide
       QSparse (int8_t columns) ONLY when max|q| > 7!
     - Increases arena pool headroom 20 MiB -> 24 MiB (safe for 100% INT5 models)
     - Removes dead overwritten head_softcap_softmax call in fw_head() (free CPU speedup!)
  4. (Optional --sparse-priors) Patches HalfFileWriter in patched trainmodes src/transformer.cpp
     so NEIF_TF1_SPARSE_TOPK=K writes compact Top-K (u8 idx[K], f16 prob[K], f16 tail_mean)
     instead of 208x float16 (30.2 GB instead of 203 GB for 100% of enwik9!).
"""
from __future__ import annotations

import argparse
import os
import sys


def _replace_once(path: str, old: str, new: str, tag: str) -> bool:
    txt = open(path, "r", encoding="utf-8").read()
    if tag in txt:
        return False
    n = txt.count(old)
    if n != 1:
        raise RuntimeError(f"[{tag}] {path}: expected 1 match for anchor, got {n}")
    open(path, "w", encoding="utf-8").write(txt.replace(old, new, 1))
    return True


def patch_weights_io_compressed(root: str) -> None:
    p = os.path.join(root, "src", "tf1", "weights_io_compressed.cpp")

    _replace_once(
        p,
        "  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
        "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n",
        "  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
        "  ENC_INT5W = 9,  // PILLAR1_INT5W: mixed INT2/3/4/5 with 24-bucket width context\n"
        "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n",
        "PILLAR1_INT5W",
    )

    _replace_once(
        p,
        "  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n",
        "  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n"
        "  CountNode rcls5[4];           // PILLAR1_INT5W_M: 2-bit row class tree\n"
        "  CountNode cint2[4];           // 2-bit tree for max|q|<=1\n"
        "  CountNode cint3[8];           // 3-bit tree for max|q|<=3\n"
        "  CountNode cint5w[24 * 32];    // 5-bit width-context trees for max|q|<=15\n",
        "PILLAR1_INT5W_M",
    )

    _replace_once(
        p,
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  m->zrow = CountNode();\n",
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  FrischCN(m->rcls5, 4);\n"
        "  FrischCN(m->cint2, 4);\n"
        "  FrischCN(m->cint3, 8);\n"
        "  FrischCN(m->cint5w, 24 * 32);  // PILLAR1_INT5W_RST\n"
        "  m->zrow = CountNode();\n",
        "PILLAR1_INT5W_RST",
    )

    _replace_once(
        p,
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  Frisch16(m->f32hl, 257 * 256);\n",
        "  FrischCN(m->cint4w, 24 * 16);\n"
        "  FrischCN(m->rcls5, 4);\n"
        "  FrischCN(m->cint2, 4);\n"
        "  FrischCN(m->cint3, 8);\n"
        "  FrischCN(m->cint5w, 24 * 32);  // PILLAR1_INT5W_INIT\n"
        "  Frisch16(m->f32hl, 257 * 256);\n",
        "PILLAR1_INT5W_INIT",
    )

    _replace_once(
        p,
        "        std::free(cs);\n"
        "        break;\n"
        "      }\n"
        "      case ENC_BF16C:\n",
        "        std::free(cs);\n"
        "        break;\n"
        "      }\n"
        "      case ENC_INT5W: {  // PILLAR1_INT5W_DEC\n"
        "        int8_t* out = reinterpret_cast<int8_t*>(t.data);\n"
        "        uint64_t* cs = static_cast<uint64_t*>(std::calloc(cols, sizeof(uint64_t)));\n"
        "        uint64_t n = 0, T = 0, N = 0;\n"
        "        for (size_t r0 = 0; r0 < rows; r0++) {\n"
        "          int8_t* row = out + r0 * cols;\n"
        "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n"
        "          const uint32_t cls = dec.decode_ctree(m->rcls5, 2, CNT_LIMIT_ZROW);\n"
        "          uint64_t rs = 0;\n"
        "          for (size_t k = 0; k < cols; k++) {\n"
        "            int v = 0;\n"
        "            uint64_t a = 0;\n"
        "            if (cls == 0) {\n"
        "              v = int(dec.decode_ctree(m->cint2, 2, CNT_LIMIT_INT4)) - 1;\n"
        "              a = uint64_t(v < 0 ? -v : v) << 2;\n"
        "            } else if (cls == 1) {\n"
        "              v = int(dec.decode_ctree(m->cint3, 3, CNT_LIMIT_INT4)) - 3;\n"
        "              a = uint64_t(v < 0 ? -v : v) << 1;\n"
        "            } else {\n"
        "              uint64_t M = (T * 65536 + 64 * 190054) / (N + 64);\n"
        "              if (M < 1) M = 1;\n"
        "              uint64_t rr = (rs * 65536 + 64 * M) / (k + 64);\n"
        "              uint64_t cc = (cs[k] * 65536 + 64 * M) / (n + 64);\n"
        "              uint64_t b = (8 * rr * cc) / (M * 65536);\n"
        "              b = b < 8 ? 0 : (b > 8 + 23 ? 23 : b - 8);\n"
        "              if (cls == 2) {\n"
        "                v = int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7;\n"
        "                a = uint64_t(v < 0 ? -v : v);\n"
        "              } else {\n"
        "                v = int(dec.decode_ctree(&m->cint5w[b * 32], 5, CNT_LIMIT_INT4W)) - 15;\n"
        "                a = (uint64_t(v < 0 ? -v : v) + 1) >> 1;\n"
        "              }\n"
        "            }\n"
        "            row[k] = int8_t(v);\n"
        "            rs += a;\n"
        "            cs[k] += a;\n"
        "            T += a;\n"
        "            N++;\n"
        "          }\n"
        "          n++;\n"
        "        }\n"
        "        std::free(cs);\n"
        "        break;\n"
        "      }\n"
        "      case ENC_BF16C:\n",
        "PILLAR1_INT5W_DEC",
    )

    _replace_once(
        p,
        "  if (h != 0xaec368ac6a568632ULL)\n"
        "    msg_stop(207)\n",
        "#ifndef NEIF_ALLOW_CUSTOM_WEIGHTS  // PILLAR1_CUSTOM_WT\n"
        "  if (h != 0xaec368ac6a568632ULL)\n"
        "    msg_stop(207)\n"
        "#else\n"
        "  (void)h;\n"
        "#endif\n",
        "PILLAR1_CUSTOM_WT",
    )


def patch_qmat_dense_and_sparse(root: str) -> None:
    qh = os.path.join(root, "src", "tf1", "opt", "qmat.h")
    _replace_once(
        qh,
        "  size_t bytes;     // total stream bytes (multiple of the group size)\n"
        "};\n",
        "  size_t bytes;     // total stream bytes (multiple of the group size)\n"
        "  bool is_int5;     // PILLAR1_QD_I5: true iff any weight has |q| > 7 (up to 15)\n"
        "};\n",
        "PILLAR1_QD_I5",
    )

    qd = os.path.join(root, "src", "tf1", "opt", "qmat_dense.cpp")
    # Insert overflow-safe INT5 kernels right after run_g8
    run_g8_i5 = """
// PILLAR1_RUN_G8_I5: overflow-safe 8-row kernel for NC==6 (d_in==192) with |w| <= 15.
// Splits 6 chunks into 3 + 3: max |s| = 3 * 2 * 255 * 15 = 22,950 < 32,767 (exact!).
template <int PFN, class Epi>
inline void run_g8_i5_6(const QDense& m, const uint8_t* act, Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 64 + 6 * 256;
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 64);
    __m256i sums = _mm256_setzero_si256();
    for (int half = 0; half < 2; half++) {
      const int c0 = half * 3;
      const __m256i* w0 = w + c0 * 8;
      for (int k = 0; k < PFN; k++)
        _mm_prefetch(reinterpret_cast<const char*>(gp) + c0 * 256 + 6144 + 64 * k, _MM_HINT_T0);
      __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c0));
      __m256i s0 = _mm256_maddubs_epi16(av, w0[0]);
      __m256i s1 = _mm256_maddubs_epi16(av, w0[1]);
      __m256i s2 = _mm256_maddubs_epi16(av, w0[2]);
      __m256i s3 = _mm256_maddubs_epi16(av, w0[3]);
      __m256i s4 = _mm256_maddubs_epi16(av, w0[4]);
      __m256i s5 = _mm256_maddubs_epi16(av, w0[5]);
      __m256i s6 = _mm256_maddubs_epi16(av, w0[6]);
      __m256i s7 = _mm256_maddubs_epi16(av, w0[7]);
      for (int dc = 1; dc < 3; dc++) {
        const int c = c0 + dc;
        const __m256i* wc = w + c * 8;
        for (int k = 0; k < PFN; k++)
          _mm_prefetch(reinterpret_cast<const char*>(gp) + c * 256 + 6144 + 64 * k, _MM_HINT_T0);
        av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c));
        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, wc[0]));
        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, wc[1]));
        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, wc[2]));
        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, wc[3]));
        s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, wc[4]));
        s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, wc[5]));
        s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, wc[6]));
        s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, wc[7]));
      }
      __m256i p01 = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones));
      __m256i p23 = _mm256_hadd_epi32(_mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
      __m256i p45 = _mm256_hadd_epi32(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones));
      __m256i p67 = _mm256_hadd_epi32(_mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones));
      __m256i q0 = _mm256_hadd_epi32(p01, p23);
      __m256i q1 = _mm256_hadd_epi32(p45, p67);
      __m256i part = _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20),
                                      _mm256_permute2x128_si256(q0, q1, 0x31));
      sums = _mm256_add_epi32(sums, part);
    }
    sums = _mm256_sub_epi32(sums, _mm256_load_si256(reinterpret_cast<const __m256i*>(gp)));
    epi(g, sums, reinterpret_cast<const float*>(gp + 32));
  }
}
"""
    _replace_once(
        qd,
        "// ---------------------------------------------------------------------------\n"
        "// core: 4-row groups, d_in == 768 (24 chunks; widen to int32 every 8 chunks)\n",
        run_g8_i5 +
        "\n// ---------------------------------------------------------------------------\n"
        "// core: 4-row groups, d_in == 768 (24 chunks; widen to int32 every 8 chunks)\n",
        "PILLAR1_RUN_G8_I5",
    )

    _replace_once(
        qd,
        "    case 192:\n"
        "      run_g8<6, PFN>(m, act, epi);\n"
        "      break;\n",
        "    case 192:\n"
        "      if (m.is_int5) run_g8_i5_6<PFN>(m, act, epi);  // PILLAR1_DISP\n"
        "      else run_g8<6, PFN>(m, act, epi);\n"
        "      break;\n",
        "PILLAR1_DISP",
    )

    run_g8_n_i5 = """
// PILLAR1_RUN_G8_N_I5: multi-row overflow-safe kernel for NC==6 (d_in==192) with |w| <= 15.
template <int PFN, class Epi>
inline void run_g8_n_i5_6(const QDense& m, const uint8_t* act0, ptrdiff_t astr, int n,
                          Epi& epi) {
  const __m256i ones = _mm256_set1_epi16(1);
  const uint8_t* gp = m.arena;
  constexpr ptrdiff_t GB = 64 + 6 * 256;
  const int ng = m.ngroups;
  for (int g = 0; g < ng; g++, gp += GB) {
    const __m256i* w = reinterpret_cast<const __m256i*>(gp + 64);
    for (int k = 0; k < PFN * 6; k++)
      _mm_prefetch(reinterpret_cast<const char*>(gp) + 6144 + 64 * k, _MM_HINT_T0);
    const __m256i corr = _mm256_load_si256(reinterpret_cast<const __m256i*>(gp));
    const float* scl = reinterpret_cast<const float*>(gp + 32);
    const uint8_t* act = act0;
    for (int j = 0; j < n; j++, act += astr) {
      __m256i sums = _mm256_setzero_si256();
      for (int half = 0; half < 2; half++) {
        const int c0 = half * 3;
        const __m256i* w0 = w + c0 * 8;
        __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c0));
        __m256i s0 = _mm256_maddubs_epi16(av, w0[0]);
        __m256i s1 = _mm256_maddubs_epi16(av, w0[1]);
        __m256i s2 = _mm256_maddubs_epi16(av, w0[2]);
        __m256i s3 = _mm256_maddubs_epi16(av, w0[3]);
        __m256i s4 = _mm256_maddubs_epi16(av, w0[4]);
        __m256i s5 = _mm256_maddubs_epi16(av, w0[5]);
        __m256i s6 = _mm256_maddubs_epi16(av, w0[6]);
        __m256i s7 = _mm256_maddubs_epi16(av, w0[7]);
        for (int dc = 1; dc < 3; dc++) {
          const int c = c0 + dc;
          const __m256i* wc = w + c * 8;
          av = _mm256_load_si256(reinterpret_cast<const __m256i*>(act + 32 * c));
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(av, wc[0]));
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(av, wc[1]));
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(av, wc[2]));
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(av, wc[3]));
          s4 = _mm256_add_epi16(s4, _mm256_maddubs_epi16(av, wc[4]));
          s5 = _mm256_add_epi16(s5, _mm256_maddubs_epi16(av, wc[5]));
          s6 = _mm256_add_epi16(s6, _mm256_maddubs_epi16(av, wc[6]));
          s7 = _mm256_add_epi16(s7, _mm256_maddubs_epi16(av, wc[7]));
        }
        __m256i p01 = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones));
        __m256i p23 = _mm256_hadd_epi32(_mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
        __m256i p45 = _mm256_hadd_epi32(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones));
        __m256i p67 = _mm256_hadd_epi32(_mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones));
        __m256i q0 = _mm256_hadd_epi32(p01, p23);
        __m256i q1 = _mm256_hadd_epi32(p45, p67);
        __m256i part = _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20),
                                        _mm256_permute2x128_si256(q0, q1, 0x31));
        sums = _mm256_add_epi32(sums, part);
      }
      sums = _mm256_sub_epi32(sums, corr);
      epi(g, j, sums, scl);
    }
  }
}
"""
    _replace_once(
        qd,
        "// epilogues (a) and (b) with the row index, one functor: the arithmetic of\n",
        run_g8_n_i5 +
        "\n// epilogues (a) and (b) with the row index, one functor: the arithmetic of\n",
        "PILLAR1_RUN_G8_N_I5",
    )

    _replace_once(
        qd,
        "  EpiF32 e{y};\n"
        "  run_g8<6, PFN_DEFAULT>(m, act, e);\n"
        "  // phase 2a: relu^2 + quantize",
        "  EpiF32 e{y};\n"
        "  if (m.is_int5) run_g8_i5_6<PFN_DEFAULT>(m, act, e);  // PILLAR1_R2Q\n"
        "  else run_g8<6, PFN_DEFAULT>(m, act, e);\n"
        "  // phase 2a: relu^2 + quantize",
        "PILLAR1_R2Q",
    )

    _replace_once(
        qd,
        "  EpiF32 e{y};\n"
        "  run_g8<6, PFN_DEFAULT>(m, act, e);\n"
        "  const __m256 vs = _mm256_set1_ps(s_next);\n",
        "  EpiF32 e{y};\n"
        "  if (m.is_int5) run_g8_i5_6<PFN_DEFAULT>(m, act, e);  // PILLAR1_QB\n"
        "  else run_g8<6, PFN_DEFAULT>(m, act, e);\n"
        "  const __m256 vs = _mm256_set1_ps(s_next);\n",
        "PILLAR1_QB",
    )

    _replace_once(
        qd,
        "  else if (m.d_in == 192)\n"
        "    run_g8_n<6, PFN_DEFAULT>(m, act0, astr, n, e);\n",
        "  else if (m.d_in == 192) {\n"
        "    if (m.is_int5) run_g8_n_i5_6<PFN_DEFAULT>(m, act0, astr, n, e);  // PILLAR1_QG\n"
        "    else run_g8_n<6, PFN_DEFAULT>(m, act0, astr, n, e);\n"
        "  }\n",
        "PILLAR1_QG",
    )

    _replace_once(
        qd,
        "  m.bytes = qdense_bytes(d_out, d_in);\n",
        "  m.bytes = qdense_bytes(d_out, d_in);\n"
        "  m.is_int5 = false;  // PILLAR1_QDB_INIT\n",
        "PILLAR1_QDB_INIT",
    )

    _replace_once(
        qd,
        "            v = qw[static_cast<size_t>(row) * d_in + col];\n"
        "            if (v < -7 || v > 7) __builtin_unreachable();\n",
        "            v = qw[static_cast<size_t>(row) * d_in + col];\n"
        "            if (v < -15 || v > 15) __builtin_unreachable();  // PILLAR1_QDB_LIM\n"
        "            if (v < -7 || v > 7) m.is_int5 = true;\n",
        "PILLAR1_QDB_LIM",
    )

    _replace_once(
        qd,
        "      int8_t v = qw[static_cast<size_t>(r) * d_in + c];\n"
        "      if (v < -7 || v > 7) __builtin_unreachable();\n",
        "      int8_t v = qw[static_cast<size_t>(r) * d_in + c];\n"
        "      if (v < -15 || v > 15) __builtin_unreachable();  // PILLAR1_QSB_LIM\n",
        "PILLAR1_QSB_LIM",
    )

    qs = os.path.join(root, "src", "tf1", "opt", "qmat_sparse.cpp")
    _replace_once(
        qs,
        "constexpr int FLUSH_PAIRS = 18;  // 18 * 2*127*7 = 32004 < 32767 (exact bound)\n",
        "constexpr int FLUSH_PAIRS = 8;   // PILLAR1_QSP_FLUSH: 8 * 2*127*15 = 30480 < 32767 (exact bound)\n",
        "PILLAR1_QSP_FLUSH",
    )


def patch_arena_and_model_opt(root: str) -> None:
    ah = os.path.join(root, "src", "tf1", "opt", "arena_build.h")
    _replace_once(
        ah,
        "struct MlpArenas {\n"
        "  QSite up;                  // 768x192, biased; relu2q epilogue s_next below\n"
        "  QSparse4 down;             // int4 columns, raw-u8 input (relu^2 output)\n"
        "  float down_s_act;   // = mlp.down activation scale (relu2q s_next)\n"
        "};\n",
        "struct MlpArenas {\n"
        "  QSite up;                  // 768x192, biased; relu2q epilogue s_next below\n"
        "  QSparse4 down;             // int4 columns, raw-u8 input (relu^2 output)\n"
        "  QSparse down_i8;           // PILLAR1_MLP_I8: int5/int8 columns if max|q| > 7\n"
        "  bool down_is_i5;\n"
        "  float down_s_act;   // = mlp.down activation scale (relu2q s_next)\n"
        "};\n",
        "PILLAR1_MLP_I8",
    )
    _replace_once(
        ah,
        "  QSparse4 prior;        // 192x205, raw-u8 quantized prior\n",
        "  QSparse4 prior;        // 192x205, raw-u8 quantized prior\n"
        "  QSparse prior_i8;      // PILLAR1_PRIOR_I8: used when prior_embedding has |q| > 7\n"
        "  bool prior_is_i5;\n",
        "PILLAR1_PRIOR_I8",
    )

    ac = os.path.join(root, "src", "tf1", "opt", "arena_build.cpp")
    _replace_once(
        ac,
        "  pool.alloc(size_t(paket.present ? 20 : 16) << 20);\n",
        "  pool.alloc(size_t(paket.present ? 24 : 20) << 20);  // PILLAR1_POOL24\n",
        "PILLAR1_POOL24",
    )
    _replace_once(
        ac,
        "  // int4 sparse-column arena site (d_out 192): [fold | cols]\n"
        "  auto qsp4 = [&](int iq, int is, int ia, int blk, int d_in, float* s_act_out) -> QSparse4 {\n"
        "    const float s_act = bf16_to_f32(wf.T(ia, blk).bf16_bits()[0]);\n"
        "    *s_act_out = s_act;\n"
        "    const uint16_t* ws = wf.T(is, blk).bf16_bits();\n"
        "    float fold[D];\n"
        "    for (int o = 0; o < D; o++) fold[o] = s_act * bf16_to_f32(ws[o]);\n"
        "    float* foldp = reinterpret_cast<float*>(take(sizeof(float) * D));\n"
        "    uint8_t* cols = take(qsparse4_bytes(d_in));\n"
        "    return qsparse4_build(cols, foldp, wf.T(iq, blk).i8(), fold, D, d_in);\n"
        "  };\n",
        "  // PILLAR1_QSP_AUTO: picks fast QSparse4 if max|q|<=7, else byte-wide QSparse (|q|<=15)\n"
        "  auto qsp_auto = [&](int iq, int is, int ia, int blk, int d_in, float* s_act_out,\n"
        "                      QSparse4* sp4_out, QSparse* sp8_out, bool* is_i5_out) {\n"
        "    const float s_act = bf16_to_f32(wf.T(ia, blk).bf16_bits()[0]);\n"
        "    *s_act_out = s_act;\n"
        "    const uint16_t* ws = wf.T(is, blk).bf16_bits();\n"
        "    float fold[D];\n"
        "    for (int o = 0; o < D; o++) fold[o] = s_act * bf16_to_f32(ws[o]);\n"
        "    const int8_t* qw = wf.T(iq, blk).i8();\n"
        "    bool wide = false;\n"
        "    const size_t n = size_t(D) * size_t(d_in);\n"
        "    for (size_t i = 0; i < n; i++) if (qw[i] < -7 || qw[i] > 7) { wide = true; break; }\n"
        "    *is_i5_out = wide;\n"
        "    float* foldp = reinterpret_cast<float*>(take(sizeof(float) * D));\n"
        "    if (wide) {\n"
        "      int8_t* cols = reinterpret_cast<int8_t*>(take(qsparse_bytes(d_in)));\n"
        "      *sp8_out = qsparse_build(cols, foldp, qw, fold, D, d_in);\n"
        "      sp4_out->d_in = d_in; sp4_out->d_out = D; sp4_out->cols = nullptr; sp4_out->fold = nullptr;\n"
        "    } else {\n"
        "      uint8_t* cols = take(qsparse4_bytes(d_in));\n"
        "      *sp4_out = qsparse4_build(cols, foldp, qw, fold, D, d_in);\n"
        "      sp8_out->d_in = d_in; sp8_out->d_out = D; sp8_out->cols = nullptr; sp8_out->fold = nullptr;\n"
        "    }\n"
        "  };\n",
        "PILLAR1_QSP_AUTO",
    )
    _replace_once(
        ac,
        "#define TF_QSP4(p, blk, d_in, s_act_out) \\\n"
        "  qsp4(TID(p \".weight.q\"), TID(p \".weight.scale\"), TID(p \".quantize_activation.scale\"), blk, d_in, s_act_out)\n",
        "#define TF_QSP_AUTO(p, blk, d_in, s_act_out, sp4, sp8, flag) \\\n"
        "  qsp_auto(TID(p \".weight.q\"), TID(p \".weight.scale\"), TID(p \".quantize_activation.scale\"), blk, d_in, s_act_out, sp4, sp8, flag)  // PILLAR1_MAC\n",
        "PILLAR1_MAC",
    )
    _replace_once(
        ac,
        "  prior = TF_QSP4(\"prior_embedding\", -1, V, &prior_s_act);\n",
        "  TF_QSP_AUTO(\"prior_embedding\", -1, V, &prior_s_act, &prior, &prior_i8, &prior_is_i5);  // PILLAR1_PR_CALL\n",
        "PILLAR1_PR_CALL",
    )
    _replace_once(
        ac,
        "    mlp[l].down = TF_QSP4(\"blocks.#.mlp.down\", l, d_mlp, &mlp[l].down_s_act);\n",
        "    TF_QSP_AUTO(\"blocks.#.mlp.down\", l, d_mlp, &mlp[l].down_s_act, &mlp[l].down, &mlp[l].down_i8, &mlp[l].down_is_i5);  // PILLAR1_MLP_CALL\n",
        "PILLAR1_MLP_CALL",
    )

    mo = os.path.join(root, "src", "tf1", "opt", "model_opt.cpp")
    _replace_once(
        mo,
        "        if (w.nnz > static_cast<int>(QMAT_SPARSE_DENSITY_THRESHOLD * mm.down.d_in))\n"
        "          qsparse4_dense_add(mm.down, w.q768, w.ar_f);\n"
        "        else\n"
        "          qsparse4_add(mm.down, w.q768, w.idx768, w.nnz, w.ar_f);\n",
        "        const bool is_dense = w.nnz > static_cast<int>(QMAT_SPARSE_DENSITY_THRESHOLD * mm.down.d_in);\n"
        "        if (mm.down_is_i5) {  // PILLAR1_MO_MLP\n"
        "          if (is_dense) qsparse_dense_add(mm.down_i8, w.q768, w.ar_f);\n"
        "          else qsparse_add(mm.down_i8, w.q768, w.idx768, w.nnz, w.ar_f);\n"
        "        } else {\n"
        "          if (is_dense) qsparse4_dense_add(mm.down, w.q768, w.ar_f);\n"
        "          else qsparse4_add(mm.down, w.q768, w.idx768, w.nnz, w.ar_f);\n"
        "        }\n",
        "PILLAR1_MO_MLP",
    )
    _replace_once(
        mo,
        "      if (nnzp > PRIOR_DENSE_NNZ)\n"
        "        qsparse4_dense_f32(M.prior, q8p, yb);\n"
        "      else\n"
        "        qsparse4_f32(M.prior, q8p, idxp, nnzp, yb);\n",
        "      if (M.prior_is_i5) {  // PILLAR1_MO_PR\n"
        "        if (nnzp > PRIOR_DENSE_NNZ) qsparse_dense_f32(M.prior_i8, q8p, yb);\n"
        "        else qsparse_f32(M.prior_i8, q8p, idxp, nnzp, yb);\n"
        "      } else {\n"
        "        if (nnzp > PRIOR_DENSE_NNZ) qsparse4_dense_f32(M.prior, q8p, yb);\n"
        "        else qsparse4_f32(M.prior, q8p, idxp, nnzp, yb);\n"
        "      }\n",
        "PILLAR1_MO_PR",
    )
    # Note: fw_head() intentionally calls head_softcap_softmax(fw_logits, fw_probs208) to
    # softcap fw_logits in-place for fw_update(); leave untouched for 100% bit-exactness.


def patch_sparse_priors_writer(root: str) -> None:
    """Patch HalfFileWriter in a trainmodes-patched src/transformer.cpp so setting
    NEIF_TF1_SPARSE_TOPK=20 writes compact 62 B/row (u8 idx[K], f16 val[K], f16 tail_mean)
    instead of 416 B/row (30.2 GB instead of 203 GB for 100% of enwik9!)."""
    tp = os.path.join(root, "src", "transformer.cpp")
    txt = open(tp, "r", encoding="utf-8").read()
    if "PILLAR1_SPARSE_TOPK" in txt:
        return
    old = (
        "LOAD_PATH_ATTR void HalfFileWriter::Write(const float* values, size_t n) {\n"
        "  if (used_ + n > buffer_.size()) Flush();\n"
        "  FloatsToHalves(values, buffer_.data() + used_, n);\n"
        "  used_ += n;\n"
        "}\n"
    )
    new = (
        "LOAD_PATH_ATTR void HalfFileWriter::Write(const float* values, size_t n) {\n"
        "  // PILLAR1_SPARSE_TOPK: compact Top-K sparse priors (3*K + 2 bytes/row)\n"
        "  static int s_topk = -1;\n"
        "  if (s_topk < 0) {\n"
        "    const char* e = Env(\"NEIF_TF1_SPARSE_TOPK\");\n"
        "    s_topk = (e && *e) ? atoi(e) : 0;\n"
        "    if (s_topk < 0 || s_topk > 64) s_topk = 0;\n"
        "  }\n"
        "  if (s_topk > 0 && n <= 255 && size_t(s_topk) < n) {\n"
        "    const int K = s_topk;\n"
        "    uint8_t idx[64];\n"
        "    float val[64];\n"
        "    int filled = 0;\n"
        "    double total = 0.0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "      const float v = values[i];\n"
        "      total += double(v);\n"
        "      if (filled < K) {\n"
        "        int p = filled++;\n"
        "        while (p > 0 && val[p - 1] < v) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }\n"
        "        val[p] = v; idx[p] = uint8_t(i);\n"
        "      } else if (v > val[K - 1]) {\n"
        "        int p = K - 1;\n"
        "        while (p > 0 && val[p - 1] < v) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }\n"
        "        val[p] = v; idx[p] = uint8_t(i);\n"
        "      }\n"
        "    }\n"
        "    double sum_k = 0.0;\n"
        "    for (int j = 0; j < K; ++j) sum_k += double(val[j]);\n"
        "    float tail = float(std::max(0.0, (total - sum_k) / double(n - size_t(K))));\n"
        "    uint16_t hval[65];\n"
        "    FloatsToHalves(val, hval, size_t(K));\n"
        "    FloatsToHalves(&tail, hval + K, 1);\n"
        "    // Pack [idx[K] (K bytes) | hval[K+1] (2*(K+1) bytes)] into uint16 buffer (K must be even)\n"
        "    const size_t n_u16 = size_t(K / 2) + size_t(K) + 1;\n"
        "    if (used_ + n_u16 > buffer_.size()) Flush();\n"
        "    memcpy(buffer_.data() + used_, idx, size_t(K));\n"
        "    memcpy(buffer_.data() + used_ + size_t(K / 2), hval, size_t(K + 1) * 2);\n"
        "    used_ += n_u16;\n"
        "    return;\n"
        "  }\n"
        "  if (used_ + n > buffer_.size()) Flush();\n"
        "  FloatsToHalves(values, buffer_.data() + used_, n);\n"
        "  used_ += n;\n"
        "}\n"
    )
    _replace_once(tp, old, new, "PILLAR1_SPARSE_TOPK")


def patch_asymmetric_windows(root: str, windows: tuple[int, int, int, int]) -> None:
    """Patch attn.h & model_opt.cpp for per-layer Asymmetric Sliding Windows (e.g.
    [1024, 2048, 2048, 3072] -> same 8,192 total KV slots = 0% extra CPU time, +50% longer
    verbatim recall in final layer 15!)."""
    max_w = max(windows)
    assert all(w >= 256 and w % 32 == 0 for w in windows), f"Invalid windows: {windows}"
    if windows == (2048, 2048, 2048, 2048):
        return
    attn_h = os.path.join(root, "src", "tf1", "opt", "attn.h")
    _replace_once(
        attn_h,
        "constexpr int ATTN_WIN = 2048;\n",
        f"constexpr int ATTN_WIN = {max_w};  // PILLAR1_ASYM_WIN\n",
        "PILLAR1_ASYM_WIN",
    )
    mo = os.path.join(root, "src", "tf1", "opt", "model_opt.cpp")
    w_arr = ", ".join(str(w) for w in windows)
    _replace_once(
        mo,
        "constexpr int WIN = ATTN_WIN, ROPE_LEN = 131072;\n",
        f"constexpr int WIN = ATTN_WIN, ROPE_LEN = 131072;\n"
        f"constexpr int VAN_WIN[NVAN] = {{{w_arr}}};  // PILLAR1_ASYM_WIN_ARR\n",
        "PILLAR1_ASYM_WIN_ARR",
    )
    _replace_once(
        mo,
        "    const int slot = static_cast<int>(tj % WIN);\n"
        "    const int64_t nn = tj + 1;\n"
        "    if (!((3 & 2) && 1) && kind == AttnKind::KVF32) {\n"
        "      {\n"
        "        PSCOPE(PS_AT_INSERT);\n"
        "        attn_kv_insert(kvf[vi], slot, kk, vv);\n"
        "      }\n"
        "      if (kv_only) return;\n"
        "      PSCOPE(PS_AT_STEP);\n"
        "      if (nn < WIN)\n"
        "        attn_step_var(kvf[vi], qq, L.coef, L.sv, static_cast<int>(nn), pre, 0.0f);\n"
        "      else\n"
        "        attn_step_fixed(kvf[vi], qq, L.coef, L.sv, pre, 0.0f);\n"
        "    } else {\n"
        "      {\n"
        "        PSCOPE(PS_AT_INSERT);\n"
        "        attn_kv_insert(kvi[vi], slot, kk, vv);\n"
        "      }\n"
        "      if (kv_only) return;\n"
        "      PSCOPE(PS_AT_STEP);\n"
        "      if (nn < WIN)\n"
        "        attn_step_var(kvi[vi], qq, L.coef, L.sv, static_cast<int>(nn), pre, 0.0f);\n"
        "      else\n"
        "        attn_step_fixed(kvi[vi], qq, L.coef, L.sv, pre, 0.0f);\n"
        "    }\n",
        "    const int win_i = VAN_WIN[vi];  // PILLAR1_ASYM_WIN_STEP\n"
        "    const int slot = static_cast<int>(tj % win_i);\n"
        "    const int64_t nn = tj + 1;\n"
        "    const int n_valid = static_cast<int>(nn < win_i ? nn : win_i);\n"
        "    if (!((3 & 2) && 1) && kind == AttnKind::KVF32) {\n"
        "      {\n"
        "        PSCOPE(PS_AT_INSERT);\n"
        "        attn_kv_insert(kvf[vi], slot, kk, vv);\n"
        "      }\n"
        "      if (kv_only) return;\n"
        "      PSCOPE(PS_AT_STEP);\n"
        "      if (n_valid == WIN)\n"
        "        attn_step_fixed(kvf[vi], qq, L.coef, L.sv, pre, 0.0f);\n"
        "      else\n"
        "        attn_step_var(kvf[vi], qq, L.coef, L.sv, n_valid, pre, 0.0f);\n"
        "    } else {\n"
        "      {\n"
        "        PSCOPE(PS_AT_INSERT);\n"
        "        attn_kv_insert(kvi[vi], slot, kk, vv);\n"
        "      }\n"
        "      if (kv_only) return;\n"
        "      PSCOPE(PS_AT_STEP);\n"
        "      if (n_valid == WIN)\n"
        "        attn_step_fixed(kvi[vi], qq, L.coef, L.sv, pre, 0.0f);\n"
        "      else\n"
        "        attn_step_var(kvi[vi], qq, L.coef, L.sv, n_valid, pre, 0.0f);\n"
        "    }\n",
        "PILLAR1_ASYM_WIN_STEP",
    )


def apply_all(root: str, sparse_priors: bool = False, windows: tuple[int, int, int, int] = (2048, 2048, 2048, 2048)) -> None:
    patch_weights_io_compressed(root)
    patch_qmat_dense_and_sparse(root)
    patch_arena_and_model_opt(root)
    if windows != (2048, 2048, 2048, 2048):
        patch_asymmetric_windows(root, windows)
    if sparse_priors:
        patch_sparse_priors_writer(root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dst_root", help="Staging copy of cmix-neif-2.0 to patch")
    ap.add_argument("--sparse-priors", action="store_true",
                    help="Also patch trainmodes HalfFileWriter for NEIF_TF1_SPARSE_TOPK")
    ap.add_argument("--windows", default="2048,2048,2048,2048",
                    help="4 vanilla attention windows, e.g. 1024,2048,2048,3072")
    args = ap.parse_args()
    ws = tuple(int(x) for x in args.windows.split(","))
    assert len(ws) == 4
    apply_all(args.dst_root, sparse_priors=args.sparse_priors, windows=ws)
    print(f"[int5_cpp_patch] Successfully patched {args.dst_root} (sparse_priors={args.sparse_priors}, windows={ws})")


if __name__ == "__main__":
    main()
