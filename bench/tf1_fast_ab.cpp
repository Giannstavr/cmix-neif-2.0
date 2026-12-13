// SPDX-License-Identifier: GPL-3.0-only
// Fast standalone C++ A/B harness linking directly against cmix-neif-2.0's
// exact AVX2 TransformerOpt (src/tf1/opt/model_opt.cpp) + exact SEMCACHE replay.
//
// Modes:
//   --mode fw          Run TransformerOpt + Fast-Weight Head on [offset, offset+len)
//                      with realistic causal Order-5 byte prior + hash match channel.
//   --mode dump_sem    Run TransformerOpt on [offset, offset+len) and write compact
//                      binary trace (bytes, probs_f16[208], LastKey_f16[192], flags)
//                      so SEMCACHE ablations replay in ~5-10 seconds per config.
//   --mode sem_replay  Replay 100%-exact C++ SEMCACHE on a dumped trace with runtime
//                      knobs (--gap, --zscore, --proj-bin, --temp, --pre, --flip,
//                      --qp, --wtmax, --cen) and exact 8-bit online logistic scoring.

#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/vocab_frozen.h"
#include "src/semantic_cache.h"
#include "src/tf1/opt/model_opt.h"

// Define semantic_cache::Log1p / Log2 locally for standalone build
namespace semantic_cache {
double Log1p(double x) { return std::log1p(x); }
double Log2(double x) { return std::log2(x); }
}

namespace {

constexpr int V = 208;
// Stamped article separator in token-index space (src/tf1/tf1_engine.cpp:204)
constexpr uint8_t kSep[8] = {0x0b, 0x0b, 0x28, 0x1a, 0xaf, 0x68, 0x2a, 0x08};

// Build exact 256 -> [0..207] and [0..207] -> byte tables from vocab_frozen.h
struct VocabMap {
  int b2i[256];
  uint8_t i2b[V];
  VocabMap() {
    int k = 0;
    for (int i = 0; i < 256; ++i) {
      if (vocab_frozen::InSet(i)) {
        b2i[i] = k;
        i2b[k] = static_cast<uint8_t>(i);
        ++k;
      } else {
        b2i[i] = -1;
      }
    }
  }
};

// Fast realistic causal Order-5 byte prior (~1 us/byte, ~12 MB RAM) so
// TransformerOpt's prior_logit_mixing & SEMCACHE p1 threshold operate on
// realistic non-uniform priors without waiting for 14 GiB PPMd.
struct FastCausalPrior {
  static constexpr uint32_t kSlots = 1u << 20;  // 1M hash buckets (~12 MB)
  struct Entry {
    uint32_t tag;
    uint8_t syms[4];
    uint8_t cnts[4];
  };
  std::vector<Entry> tab;
  uint32_t o0[V];
  uint64_t o0_sum;
  std::vector<uint32_t> o1_cnt;
  std::vector<uint32_t> o1_sum;
  uint8_t hist[8];
  int hlen;

  // Lightweight hash match channel (for PaketChannels match_byte / match_class)
  static constexpr uint32_t kMTab = 1u << 20;
  std::vector<uint32_t> mtab;
  const uint8_t* stream_ptr = nullptr;
  size_t stream_len = 0;
  int match_len = 0;
  uint32_t match_pos = 0;

  FastCausalPrior()
      : tab(kSlots), o0_sum(V), o1_cnt(V * V, 0), o1_sum(V, 0), hlen(0), mtab(kMTab, 0) {
    for (int i = 0; i < V; ++i) o0[i] = 1;
    std::memset(hist, 0, sizeof(hist));
  }

  static inline uint32_t mix(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return static_cast<uint32_t>(h);
  }

  void predict(float out[V], uint16_t out_f16[V]) const {
    // Base blend: order-0 + order-1
    const float inv0 = 1.0f / static_cast<float>(o0_sum);
    if (hlen >= 1) {
      const int p1 = hist[0];
      const uint32_t s1 = o1_sum[p1];
      const float w1 = static_cast<float>(s1) / (static_cast<float>(s1) + 16.0f);
      const float inv1 = s1 > 0 ? w1 / static_cast<float>(s1) : 0.0f;
      const float w0 = (1.0f - w1) * inv0;
      const uint32_t* row = &o1_cnt[size_t(p1) * V];
      for (int i = 0; i < V; ++i) out[i] = w0 * static_cast<float>(o0[i]) + inv1 * static_cast<float>(row[i]);
    } else {
      for (int i = 0; i < V; ++i) out[i] = inv0 * static_cast<float>(o0[i]);
    }

    // Blend orders 2..5 from hash table (higher order gets stronger weight when confident)
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    if (hlen >= 1) h = h * 257ULL + hist[0] + 1;
    const int max_ord = std::min(hlen, 5);
    for (int ord = 2; ord <= max_ord; ++ord) {
      h = h * 257ULL + hist[ord - 1] + 1;
      const uint32_t mh = mix(h ^ (uint64_t(ord) << 56));
      const Entry& e = tab[mh & (kSlots - 1)];
      if (e.tag != (mh | 1u)) continue;
      int tot = 0;
      for (int j = 0; j < 4; ++j) tot += e.cnts[j];
      if (tot <= 0) continue;
      // Adaptive interpolation weight
      const float alpha = static_cast<float>(tot) / (static_cast<float>(tot) + (ord == 2 ? 6.0f : (ord == 3 ? 4.0f : 2.5f)));
      const float keep = 1.0f - alpha;
      for (int i = 0; i < V; ++i) out[i] *= keep;
      const float add_scale = alpha / static_cast<float>(tot);
      for (int j = 0; j < 4; ++j) {
        if (e.cnts[j] > 0 && e.syms[j] < V) out[e.syms[j]] += add_scale * static_cast<float>(e.cnts[j]);
      }
    }

    // Normalize & convert to float16 via F16C
    float s = 0.0f;
    for (int i = 0; i < V; ++i) {
      if (out[i] < 1e-6f) out[i] = 1e-6f;
      s += out[i];
    }
    const float invs = 1.0f / s;
    for (int i = 0; i < V; ++i) out[i] *= invs;
    for (int i = 0; i < V; i += 8) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out_f16 + i),
                       _mm256_cvtps_ph(_mm256_loadu_ps(out + i), _MM_FROUND_TO_NEAREST_INT));
    }
  }

  void update(uint8_t tok) {
    // Update orders 2..5
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    if (hlen >= 1) h = h * 257ULL + hist[0] + 1;
    const int max_ord = std::min(hlen, 5);
    for (int ord = 2; ord <= max_ord; ++ord) {
      h = h * 257ULL + hist[ord - 1] + 1;
      const uint32_t mh = mix(h ^ (uint64_t(ord) << 56));
      Entry& e = tab[mh & (kSlots - 1)];
      const uint32_t tag = mh | 1u;
      if (e.tag != tag) {
        e.tag = tag;
        e.syms[0] = tok; e.cnts[0] = 2;
        e.syms[1] = e.syms[2] = e.syms[3] = 0;
        e.cnts[1] = e.cnts[2] = e.cnts[3] = 0;
      } else {
        int slot = -1, min_j = 0;
        for (int j = 0; j < 4; ++j) {
          if (e.cnts[j] > 0 && e.syms[j] == tok) { slot = j; break; }
          if (e.cnts[j] < e.cnts[min_j]) min_j = j;
        }
        if (slot >= 0) {
          if (e.cnts[slot] < 240) {
            e.cnts[slot] += 2;
          } else {
            for (int j = 0; j < 4; ++j) e.cnts[j] = (e.cnts[j] + 1) >> 1;
          }
        } else {
          e.syms[min_j] = tok;
          e.cnts[min_j] = 2;
        }
      }
    }
    if (hlen >= 1) {
      const int p1 = hist[0];
      o1_cnt[size_t(p1) * V + tok]++;
      o1_sum[p1]++;
      if (o1_sum[p1] > 16384) {
        uint32_t ns = 0;
        for (int i = 0; i < V; ++i) {
          o1_cnt[size_t(p1) * V + i] >>= 1;
          ns += o1_cnt[size_t(p1) * V + i];
        }
        o1_sum[p1] = ns;
      }
    }
    o0[tok]++;
    o0_sum++;
    for (int i = 7; i > 0; --i) hist[i] = hist[i - 1];
    hist[0] = tok;
    if (hlen < 8) ++hlen;
  }

  void match_query(const uint8_t* data, size_t pos, const VocabMap& vm,
                   int& out_tok, int& out_cls) {
    out_tok = V;
    out_cls = 0;
    if (pos < 8) return;
    // Extend existing match if valid
    if (match_len > 0 && match_pos > 0 && match_pos < pos && data[match_pos - 1] == data[pos - 1]) {
      match_len = std::min(match_len + 1, 255);
      match_pos++;
    } else {
      match_len = 0;
      uint64_t kh = 0;
      for (int k = 1; k <= 6; ++k) kh = kh * 1315423911ULL ^ data[pos - k];
      uint32_t cand = mtab[mix(kh) & (kMTab - 1)];
      if (cand >= 6 && cand < pos) {
        int ml = 0;
        while (ml < 64 && cand > static_cast<uint32_t>(ml) &&
               data[cand - 1 - ml] == data[pos - 1 - ml]) ++ml;
        if (ml >= 4) {
          match_len = ml;
          match_pos = cand;
        }
      }
    }
    // Insert current pos into hash table (6-byte context)
    {
      uint64_t kh = 0;
      for (int k = 1; k <= 6; ++k) kh = kh * 1315423911ULL ^ data[pos - k];
      mtab[mix(kh) & (kMTab - 1)] = static_cast<uint32_t>(pos);
    }
    if (match_len >= 4 && match_pos < pos) {
      int tk = vm.b2i[data[match_pos]];
      if (tk >= 0) {
        out_tok = tk;
        // Rough match_class 1..15 (log-binned length)
        int cls = 1;
        if (match_len >= 6) cls = 3;
        if (match_len >= 8) cls = 5;
        if (match_len >= 12) cls = 8;
        if (match_len >= 20) cls = 11;
        if (match_len >= 40) cls = 14;
        if (match_len >= 80) cls = 15;
        out_cls = cls;
      }
    }
  }
};

// Compact trace record for instant (~5-10s) exact C++ SEMCACHE replays
#pragma pack(push, 1)
struct SemTraceRec {
  uint8_t byte;
  uint8_t tok;
  uint8_t flags;      // bit0=art_start
  uint8_t top1_byte;
  float p1;
  uint16_t probs_f16[V];
  uint16_t key_f16[192];
};
#pragma pack(pop)
static_assert(sizeof(SemTraceRec) == 8 + 208 * 2 + 192 * 2, "trace record size");

struct TraceHeader {
  char magic[8];
  uint64_t n_recs;
  uint64_t stream_offset;
  uint64_t warmup_bytes;
};

static inline uint32_t sem_rng(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
}

// Verbatim SemDotPm1 from src/predictor.cpp:671
template <int N>
void sem_dot_pm1(const int8_t* rows, int nr, const int8_t* x, int32_t* out) {
  constexpr int kV = N / 32;
  const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
  __m256i xv[kV];
  for (int v = 0; v < kV; ++v) xv[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * v));
  for (int r = 0; r < nr; r += 4) {
    __m256i acc[4];
    for (int i = 0; i < 4; ++i) {
      const int8_t* h = rows + size_t(r + i) * N;
      __m256i a = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h))));
      for (int v = 1; v < kV; ++v)
        a = _mm256_add_epi16(a, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv[v], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + 32 * v)))));
      acc[i] = _mm256_madd_epi16(a, one16);
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0], acc[1]), _mm256_hadd_epi32(acc[2], acc[3]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r),
                     _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
  }
}

// General int8 projection (|rows[r][c]| <= 63, |x[c]| <= 127, zero overflow!)
template <int N>
void sem_dot_i8(const int8_t* rows, int nr, const int8_t* x, int32_t* out) {
  constexpr int kV = N / 32;
  const __m256i one16 = _mm256_set1_epi16(1);
  __m256i xv[kV], axv[kV];
  for (int v = 0; v < kV; ++v) {
    xv[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * v));
    axv[v] = _mm256_abs_epi8(xv[v]);
  }
  for (int r = 0; r < nr; r += 4) {
    __m256i acc[4];
    for (int i = 0; i < 4; ++i) {
      const int8_t* h = rows + size_t(r + i) * N;
      __m256i s = _mm256_setzero_si256();
      for (int v = 0; v < kV; ++v) {
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + 32 * v));
        __m256i p = _mm256_maddubs_epi16(axv[v], _mm256_sign_epi8(w, xv[v]));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(p, one16));
      }
      acc[i] = s;
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0], acc[1]), _mm256_hadd_epi32(acc[2], acc[3]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r),
                     _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
  }
}

static inline void sem_put4(uint8_t* dst, const int8_t* k) {
  constexpr int n = semantic_cache::kD;
  __m256i am = _mm256_setzero_si256();
  for (int a = 0; a < n; a += 32)
    am = _mm256_max_epu8(am, _mm256_abs_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + a))));
  __m128i m8 = _mm_max_epu8(_mm256_castsi256_si128(am), _mm256_extracti128_si256(am, 1));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 8));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 4));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 2));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 1));
  const int m = _mm_cvtsi128_si32(m8) & 0xFF;
  const float f = m > 0 ? 7.0f / static_cast<float>(m) : 0.0f;
  const __m256 fv = _mm256_set1_ps(f);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i lo4 = _mm256_set1_epi16(0x000F), hi4 = _mm256_set1_epi16(0x00F0);
  for (int a = 0; a < n; a += 32) {
    __m256i r[4];
    for (int i = 0; i < 4; ++i)
      r[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                 _mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + a + 8 * i)))), fv));
    const __m256i b = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]),
                                                                      _mm256_packs_epi32(r[2], r[3])), perm);
    const __m256i w = _mm256_or_si256(_mm256_and_si256(b, lo4), _mm256_and_si256(_mm256_srli_epi16(b, 4), hi4));
    const __m256i o = _mm256_permute4x64_epi64(_mm256_packus_epi16(w, w), 0x08);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (a >> 1)), _mm256_castsi256_si128(o));
  }
}

static inline int sem_oldest(const semantic_cache::Slot* sl) {
  int um = 0;
  uint32_t mn = sl[0].e1;
  for (int u = 1; u < semantic_cache::kM; ++u) {
    if (sl[u].e1 < mn) { mn = sl[u].e1; um = u; }
  }
  return um;
}

static inline double clamp_d(double x, double a) { return x > a ? a : (x < -a ? -a : x); }

// ---------------------------------------------------------------------------
// Mode 1 & 2: TransformerOpt + Fast-Weight Head benchmark / trace dumper
// ---------------------------------------------------------------------------
int run_tf_mode(const std::string& mode, const std::string& weights_path,
                const std::string& stream_path, uint64_t offset, uint64_t length,
                uint64_t warmup, const std::string& dump_path, bool print_prof) {
  VocabMap vm;
  FILE* fp = std::fopen(stream_path.c_str(), "rb");
  if (!fp) { std::fprintf(stderr, "Cannot open stream: %s\n", stream_path.c_str()); return 1; }
  std::fseek(fp, 0, SEEK_END);
  const uint64_t fsz = static_cast<uint64_t>(std::ftell(fp));
  const uint64_t read_start = offset >= warmup ? (offset - warmup) : 0;
  const uint64_t actual_warm = offset - read_start;
  const uint64_t read_len = std::min(actual_warm + length + 1, fsz - read_start);
  std::vector<uint8_t> buf(read_len);
  std::fseek(fp, static_cast<long>(read_start), SEEK_SET);
  if (std::fread(buf.data(), 1, read_len, fp) != read_len) {
    std::fprintf(stderr, "Short read on stream\n");
    std::fclose(fp);
    return 1;
  }
  std::fclose(fp);

  FILE* dfp = nullptr;
  if (mode == "dump_sem") {
    dfp = std::fopen(dump_path.c_str(), "wb");
    if (!dfp) { std::fprintf(stderr, "Cannot open dump: %s\n", dump_path.c_str()); return 1; }
    TraceHeader hdr{};
    std::memcpy(hdr.magic, "SEMTRA01", 8);
    hdr.n_recs = (read_len > actual_warm + 1) ? (read_len - actual_warm - 1) : 0;
    hdr.stream_offset = offset;
    hdr.warmup_bytes = actual_warm;
    std::fwrite(&hdr, sizeof(hdr), 1, dfp);
  }

  fx2::opt::TransformerOpt opt(weights_path.c_str(), fx2::opt::AttnKind::KVI8);
  opt.begin_article(0);
  FastCausalPrior prior;

  alignas(32) float prior_f32[V];
  alignas(32) uint16_t prior_f16[V];
  alignas(32) float tf_probs[V];

  uint8_t sep_win[8] = {};
  int prev1 = 216, prev2 = 216;
  bool fw_have = false;
  uint64_t scored = 0;
  double bits_tf = 0.0, bits_fw = 0.0, bits_ppm = 0.0;
  // Online 2-expert log-linear blend (exact analogue of cmix mixing TF + FW)
  double mix_w_tf = 0.65, mix_w_fw = 0.35;
  double bits_blend = 0.0;
  double bits_blend50 = 0.0;
  uint64_t art_cnt = 0;
  uint64_t art_tok = 0;

  if (print_prof) fx2::opt::prof_reset();
  auto t0 = std::chrono::steady_clock::now();
  bool prof_reset_done = false;

  for (uint64_t i = 0; i + 1 < read_len; ++i) {
    const uint8_t b = buf[i];
    const int tok = vm.b2i[b];
    if (tok < 0) continue;
    const uint8_t nb = buf[i + 1];
    const int ntok = vm.b2i[nb];
    if (ntok < 0) continue;

    // Fast-weight update on previous read row with current token
    if (fw_have) {
      opt.fw_update(static_cast<uint8_t>(tok));
      fw_have = false;
    }

    // Update prior with current token, then predict prior for NEXT token
    prior.update(static_cast<uint8_t>(tok));
    prior.predict(prior_f32, prior_f16);

    // Article separator detection (exact kSep[8] in token space)
    std::memmove(sep_win, sep_win + 1, 7);
    sep_win[7] = static_cast<uint8_t>(tok);
    bool art_start = false;
    if (std::memcmp(sep_win, kSep, 8) == 0 || art_tok >= 131000) {
      opt.begin_article(0);
      prev1 = 216;
      prev2 = 216;
      art_tok = 0;
      art_cnt++;
      art_start = true;
    }

    fx2::PaketChannels ch{};
    ch.prev1 = prev1;
    ch.prev2 = prev2;
    prior.match_query(buf.data(), i + 1, vm, ch.match_byte, ch.match_class);

    opt.set_gelesen(true);
    opt.step(static_cast<uint8_t>(tok), prior_f16, tf_probs, ch);
    fw_have = true;

    prev2 = prev1;
    prev1 = tok;
    art_tok++;

    const float* fw_p = opt.fw_probs();

    if (i >= actual_warm) {
      if (!prof_reset_done) {
        if (print_prof) fx2::opt::prof_reset();
        t0 = std::chrono::steady_clock::now();
        prof_reset_done = true;
      }
      const double pt = std::max<double>(tf_probs[ntok], 3e-8);
      const double pf = std::max<double>(fw_p[ntok], 1e-6);
      const double pp = std::max<double>(prior_f32[ntok], 1e-6);
      bits_tf += -std::log2(pt);
      bits_fw += -std::log2(pf);
      bits_ppm += -std::log2(pp);
      bits_blend50 += -std::log2(0.5 * pt + 0.5 * pf);
      const double pb = mix_w_tf * pt + mix_w_fw * pf;
      bits_blend += -std::log2(pb);
      // Simple exponential-weights hedge update on (mix_w_tf, mix_w_fw)
      const double lt = std::log(pt), lf = std::log(pf);
      const double eta = 0.02;
      double wt = mix_w_tf * std::exp(eta * (lt - std::max(lt, lf)));
      double wf = mix_w_fw * std::exp(eta * (lf - std::max(lt, lf)));
      double ws = wt + wf;
      mix_w_tf = std::max(0.05, std::min(0.95, wt / ws));
      mix_w_fw = 1.0 - mix_w_tf;
      scored++;

      if (dfp) {
        SemTraceRec rec{};
        rec.byte = nb;
        rec.tok = static_cast<uint8_t>(ntok);
        rec.flags = art_start ? 1u : 0u;
        // Exact top1 and p1 as in predictor.cpp:928-933
        int best_i = 0;
        float best_v = tf_probs[0];
        double ssum = 0.0;
        for (int k = 0; k < V; ++k) {
          ssum += static_cast<double>(tf_probs[k]);
          if (tf_probs[k] > best_v) { best_v = tf_probs[k]; best_i = k; }
        }
        rec.top1_byte = vm.i2b[best_i];
        const double rest = std::max(0.0, ssum - static_cast<double>(best_v));
        rec.p1 = static_cast<float>(ssum > 0.0 ? (1.0 - rest / ssum) : 0.0);
        for (int k = 0; k < V; k += 8) {
          _mm_storeu_si128(reinterpret_cast<__m128i*>(rec.probs_f16 + k),
                           _mm256_cvtps_ph(_mm256_loadu_ps(tf_probs + k), _MM_FROUND_TO_NEAREST_INT));
        }
        const float* lk = opt.last_key();
        for (int k = 0; k < 192; k += 8) {
          _mm_storeu_si128(reinterpret_cast<__m128i*>(rec.key_f16 + k),
                           _mm256_cvtps_ph(_mm256_loadu_ps(lk + k), _MM_FROUND_TO_NEAREST_INT));
        }
        std::fwrite(&rec, sizeof(rec), 1, dfp);
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  const double wall_s = std::chrono::duration<double>(t1 - t0).count();
  if (dfp) std::fclose(dfp);

  const double us_per_b = scored > 0 ? (wall_s * 1e6 / static_cast<double>(scored)) : 0.0;
  std::printf(
      "RESULT offset=%llu scored=%llu articles=%llu wall_s=%.2f us_per_b=%.1f "
      "ppm_bpb=%.6f tf_bpb=%.6f fw_bpb=%.6f blend50_bpb=%.6f blend_bpb=%.6f w_fw=%.4f\n",
      static_cast<unsigned long long>(offset),
      static_cast<unsigned long long>(scored),
      static_cast<unsigned long long>(art_cnt),
      wall_s, us_per_b,
      bits_ppm / std::max<uint64_t>(scored, 1),
      bits_tf / std::max<uint64_t>(scored, 1),
      bits_fw / std::max<uint64_t>(scored, 1),
      bits_blend50 / std::max<uint64_t>(scored, 1),
      bits_blend / std::max<uint64_t>(scored, 1),
      mix_w_fw);
  std::fflush(stdout);

  if (print_prof && fx2::opt::prof_enabled()) {
    fx2::opt::prof_print(1.0, static_cast<long>(scored));
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Mode 3: Exact C++ SEMCACHE Replay (~5-10 seconds per config!)
// ---------------------------------------------------------------------------
struct SemReplayCfg {
  int gap = semantic_cache::kGap;     // default 1024
  int zscore = 0;                     // 0=mean only (baseline), 1=online causal z-score
  int temp_e3 = semantic_cache::kTE3; // default 20
  int kk = semantic_cache::kK;        // default 32 (up to 64)
  int pre = semantic_cache::kPre;     // default 128
  int flip = semantic_cache::kFlip;   // default 3
  int qp_e3 = semantic_cache::kQpE3;  // default 990
  int sp_e3 = semantic_cache::kSpE3;  // default 950
  int wtmax = semantic_cache::kWtMax; // default 24
  uint32_t cen = 262144;              // warmup lookups for mean/std (or 1048576)
  int eval_skip = 524288;             // warm up cache before measuring bit log-loss
  int proj_mode = 0;                  // 0=random +-1, 1=loaded +-1, 2=loaded int8
  std::string proj_path;
};

int run_sem_replay(const std::string& trace_path, const SemReplayCfg& cfg) {
  using namespace semantic_cache;
  VocabMap vm;

  int fd = ::open(trace_path.c_str(), O_RDONLY);
  if (fd < 0) { std::fprintf(stderr, "Cannot open trace: %s\n", trace_path.c_str()); return 1; }
  struct stat st{};
  ::fstat(fd, &st);
  void* map = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) { std::fprintf(stderr, "mmap trace failed\n"); return 1; }

  const TraceHeader* hdr = static_cast<const TraceHeader*>(map);
  if (std::memcmp(hdr->magic, "SEMTRA01", 8) != 0) {
    std::fprintf(stderr, "Bad trace magic\n");
    ::munmap(map, static_cast<size_t>(st.st_size));
    return 1;
  }
  const uint64_t n_recs = hdr->n_recs;
  const SemTraceRec* recs = reinterpret_cast<const SemTraceRec*>(static_cast<const uint8_t*>(map) + sizeof(TraceHeader));

  // Allocate exact SEMCACHE tables (sized cleanly: 2^22 ring = 256 MB, 16 x 2^17 x 15 buckets = 480 MB for fast replay?
  // NO: use EXACT production geometry kN=2^24? On 3M trace, kN=2^22 (4.19M entries) never wraps and uses 256 MB + 960 MB buckets = 1.2 GB,
  // keeping EXACT kL=16, kB=18, kM=15 bucket collisions!)
  constexpr uint32_t kNLoc = 1u << 22;  // 4.19M > 3M trace (zero wrap difference!)
  std::vector<uint8_t> key(size_t(kNLoc) * kKB, 0);
  std::vector<uint8_t> val(kNLoc, 0);
  std::vector<uint32_t> epos(kNLoc, 0);
  std::vector<uint8_t> hist(kHist, 0);
  std::vector<Slot> slot(((size_t)kL << kB) * kM);
  std::memset(slot.data(), 0, slot.size() * sizeof(Slot));

  alignas(32) int8_t proj[kD][192];
  alignas(32) int8_t hyp[kL * kB][kD];
  alignas(32) int8_t skp[kSkGen][kD];
  uint64_t r = 0x5EC0CAC4E2ULL;
  for (int a = 0; a < kD; ++a)
    for (int c = 0; c < 192; ++c) proj[a][c] = (sem_rng(r) >> 31) ? 1 : -1;
  for (int h = 0; h < kL * kB; ++h)
    for (int a = 0; a < kD; ++a) hyp[h][a] = (sem_rng(r) >> 31) ? 1 : -1;
  for (int h = 0; h < kSkGen; ++h)
    for (int a = 0; a < kD; ++a) skp[h][a] = (sem_rng(r) >> 31) ? 1 : -1;

  int proj_mode = cfg.proj_mode;
  if (!cfg.proj_path.empty()) {
    FILE* pf = std::fopen(cfg.proj_path.c_str(), "rb");
    if (!pf) { std::fprintf(stderr, "Cannot open proj file: %s\n", cfg.proj_path.c_str()); return 1; }
    if (std::fread(proj, 1, sizeof(proj), pf) != sizeof(proj)) {
      std::fprintf(stderr, "Short proj read\n"); std::fclose(pf); return 1;
    }
    std::fclose(pf);
    if (proj_mode == 0) proj_mode = 2;
  }

  double kmu[192] = {};
  double ksq[192] = {};
  float kmuf[192] = {};
  float kinvf[192] = {};
  for (int c = 0; c < 192; ++c) kinvf[c] = 1.0f;
  uint32_t kcnt = 0;
  bool kmf = false;

  uint32_t nh[4096] = {};
  uint64_t nins = 0;
  bool pend = false;
  alignas(32) int8_t ck[kD] = {};
  uint64_t c01 = 0;
  uint32_t c2 = 0;
  uint32_t chb[kL] = {};

  const int kProbeRt = cfg.flip + 1;
  const int kCandMaxRt = kL * kProbeRt * kM;
  std::vector<uint8_t> cand_hm(kCandMaxRt);
  std::vector<uint32_t> cand_e(kCandMaxRt);
  std::vector<uint32_t> ord_e(kCandMaxRt);
  constexpr int kDedupRt = 1024;
  uint32_t dke[kDedupRt] = {}, dst[kDedupRt] = {};
  uint32_t dstamp = 0;

  // Follower state (exact 4 generations, up to 64 neighbours/gen)
  constexpr int kKMax = 64;
  constexpr int kNbMax = kKMax * (1 + kG);
  const int kKRt = std::max(1, std::min(kKMax, cfg.kk));
  const int kNbRt = kKRt * (1 + kG);
  int fn[1 + kG] = {};
  uint64_t fq[1 + kG] = {};
  uint64_t fvp[1 + kG][kKMax] = {};
  double fsim[1 + kG][kKMax] = {};
  uint8_t fal[1 + kG][kKMax] = {};
  int ghead = 0;

  // Exact bit-level online logistic mixer (1 per bit position 0..7, 6 features):
  // f = [tf_bit_logit, sem_rx, sem_rc * sem_rx, sem_smax * sem_rx, agr_sign * sem_rx, 1.0]
  // Starts at w = [1, 0, 0, 0, 0, 0] ("TF unchanged").
  double mw[8][6] = {};
  double mg[8][6] = {};
  for (int b = 0; b < 8; ++b) mw[b][0] = 1.0;

  double bits_tf_total = 0.0, bits_sem_total = 0.0;
  uint64_t eval_bytes = 0, queries = 0, hits = 0, top1_hits = 0, top1_tot = 0;
  uint64_t total_nn_found = 0;

  auto t0 = std::chrono::steady_clock::now();
  uint8_t prev_byte = 0;

  for (uint64_t spos = 0; spos < n_recs; ++spos) {
    const SemTraceRec& rec = recs[spos];
    // 1. Insert pending entry (previous byte's key -> previous byte)
    if (pend) {
      const uint32_t ri = static_cast<uint32_t>(nins & (kNLoc - 1));
      sem_put4(&key[size_t(ri) * kKB], ck);
      val[ri] = prev_byte;
      for (int t = 0; t < kL; ++t) {
        Slot* sl = &slot[(((size_t)t << kB) + chb[t]) * kM];
        const int um = sem_oldest(sl);
        sl[um].e1 = static_cast<uint32_t>(nins) + 1u;
        sl[um].s2 = c2;
        sl[um].s01 = c01;
      }
      epos[ri] = static_cast<uint32_t>(spos - 1);
      ++nins;
      pend = false;
    }

    // 2. History & follower survival
    if (spos > 0) {
      hist[(spos - 1) & (kHist - 1)] = prev_byte;
      for (int g = 0; g <= kG; ++g) {
        if (fn[g] <= 0) continue;
        const uint64_t t = spos - fq[g];
        if (t > static_cast<uint64_t>(cfg.wtmax)) { fn[g] = 0; continue; }
        for (int j = 0; j < fn[g]; ++j)
          if (fal[g][j] && hist[(fvp[g][j] + t - 1) & (kHist - 1)] != prev_byte) fal[g][j] = 0;
      }
    }
    nh[spos & 4095] = static_cast<uint32_t>(nins);

    // 3. Reconstruct TF probs[256] for bit-level evaluation
    alignas(32) float p208[V];
    for (int k = 0; k < V; k += 8) {
      _mm256_storeu_ps(p208 + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rec.probs_f16 + k))));
    }
    double p256[256] = {};
    double psum = 0.0;
    for (int k = 0; k < V; ++k) {
      double pv = std::max<double>(p208[k], 3e-8);
      p256[vm.i2b[k]] = pv;
      psum += pv;
    }
    const double inv_psum = 1.0 / psum;
    for (int i = 0; i < 256; ++i) p256[i] *= inv_psum;

    const double p1 = static_cast<double>(rec.p1);
    const bool q_ok = p1 < static_cast<double>(cfg.qp_e3) / 1000.0;
    const bool s_ok = p1 < static_cast<double>(cfg.sp_e3) / 1000.0;

    int nn = 0;
    uint8_t nbyte[kNbMax];
    double nw[kNbMax];
    double wsum = 0.0;
    double smax_cur = 0.0;
    int agr = 0;

    if (q_ok || s_ok) {
      // Unpack key_f16[192]
      alignas(32) float x[192];
      for (int c = 0; c < 192; c += 8) {
        _mm256_storeu_ps(x + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rec.key_f16 + c))));
      }
      // Mean (and optional online causal variance!) centering
      const bool kc_ok = p1 < static_cast<double>(kCalqE3) / 1000.0;
      if (kc_ok && kcnt < cfg.cen) {
        for (int c = 0; c < 192; ++c) {
          const double xc_raw = static_cast<double>(x[c]);
          kmu[c] += xc_raw;
          ksq[c] += xc_raw * xc_raw;
        }
        ++kcnt;
      }
      alignas(32) float xc[192];
      if (kcnt < cfg.cen) {
        const double inv = kcnt ? 1.0 / static_cast<double>(kcnt) : 0.0;
        if (cfg.zscore && kcnt >= 64) {
          for (int c = 0; c < 192; ++c) {
            const double mu = kmu[c] * inv;
            const double var = std::max(1e-6, ksq[c] * inv - mu * mu);
            xc[c] = static_cast<float>((static_cast<double>(x[c]) - mu) / std::sqrt(var));
          }
        } else {
          for (int c = 0; c < 192; ++c) xc[c] = x[c] - static_cast<float>(kmu[c] * inv);
        }
      } else {
        if (!kmf) {
          const double inv = 1.0 / static_cast<double>(kcnt);
          for (int c = 0; c < 192; ++c) {
            const double mu = kmu[c] * inv;
            kmuf[c] = static_cast<float>(mu);
            if (cfg.zscore) {
              const double var = std::max(1e-6, ksq[c] * inv - mu * mu);
              kinvf[c] = static_cast<float>(1.0 / std::sqrt(var));
            } else {
              kinvf[c] = 1.0f;
            }
          }
          kmf = true;
        }
        if (cfg.zscore) {
          for (int c = 0; c < 192; ++c) xc[c] = (x[c] - kmuf[c]) * kinvf[c];
        } else {
          for (int c = 0; c < 192; ++c) xc[c] = x[c] - kmuf[c];
        }
      }

      // Quantize xc[192] -> int8 q[192]
      alignas(32) int8_t q[192];
      float mx = 0.0f;
      for (int c = 0; c < 192; ++c) { float a = std::fabs(xc[c]); if (a > mx) mx = a; }
      const float rv = mx > 0.0f ? 127.0f / mx : 1.0f;
      for (int c = 0; c < 192; ++c) {
        float v = std::max(-127.0f, std::min(127.0f, xc[c] * rv));
        q[c] = static_cast<int8_t>(std::lrintf(v));
      }

      int32_t y[kD];
      if (proj_mode == 2) sem_dot_i8<192>(&proj[0][0], kD, q, y);
      else sem_dot_pm1<192>(&proj[0][0], kD, q, y);

      int32_t ym = 0;
      for (int a = 0; a < kD; ++a) { int32_t av = y[a] < 0 ? -y[a] : y[a]; if (av > ym) ym = av; }
      uint32_t n2 = 0;
      for (int a = 0; a < kD; ++a) {
        int32_t v = ym > 0 ? static_cast<int32_t>((static_cast<int64_t>(y[a]) * 127LL) / ym) : 0;
        ck[a] = static_cast<int8_t>(v);
        n2 += static_cast<uint32_t>(v * v);
      }

      size_t bix[kL * 8];
      const uint32_t part = static_cast<uint32_t>(((static_cast<uint64_t>(prev_byte) + 1u) * 0x9E3779B97F4A7C15ULL) >> (64 - kB));
      int32_t dh[kL * kB];
      sem_dot_pm1<kD>(&hyp[0][0], kL * kB, ck, dh);
      for (int tb = 0; tb < kL; ++tb) {
        uint32_t h = 0;
        int32_t ad[kB];
        for (int j = 0; j < kB; ++j) {
          const int32_t d = dh[tb * kB + j];
          h = (h << 1) | (d > 0 ? 1u : 0u);
          ad[kB - 1 - j] = d < 0 ? -d : d;
        }
        h ^= part;
        chb[tb] = h;
        int ord[kB];
        for (int pp = 0; pp < kB; ++pp) {
          int j = pp;
          while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
          ord[j] = pp;
        }
        bix[tb * kProbeRt] = (static_cast<size_t>(tb) << kB) + h;
        for (int fl = 1; fl < kProbeRt; ++fl)
          bix[tb * kProbeRt + fl] = (static_cast<size_t>(tb) << kB) + (h ^ (1u << ord[fl - 1]));
      }

      uint64_t q01 = 0;
      uint32_t q2 = 0;
      {
        int32_t dk[kSk];
        sem_dot_pm1<kD>(&skp[0][0], kSk, ck, dk);
        for (int j = 0; j < kSk; ++j) {
          if (dk[j] > 0) {
            if (j < 64) q01 |= 1ULL << j; else q2 |= 1u << (j - 64);
          }
        }
      }
      c01 = q01; c2 = q2; pend = s_ok;

      if (q_ok) {
        if (spos >= static_cast<uint64_t>(cfg.eval_skip)) queries++;
        const int kNB = kL * kProbeRt;
        const uint64_t oldest = nins > kNLoc ? nins - kNLoc : 0;
        const uint64_t enear = spos + 1 >= static_cast<uint64_t>(cfg.gap)
                                   ? nh[(spos + 1 - cfg.gap) & 4095] : 0;
        int nc = 0;
        int cnt[kSk + 2] = {};
        for (int tp = 0; tp < kNB; ++tp) {
          const Slot* sl = &slot[bix[tp] * kM];
          for (int u = 0; u < kM; ++u) {
            const uint32_t e1 = sl[u].e1;
            if (e1 == 0u || static_cast<uint64_t>(e1 - 1u) < oldest) continue;
            if (static_cast<uint64_t>(e1 - 1u) >= enear) continue;
            const int hm = __builtin_popcountll(q01 ^ sl[u].s01) + __builtin_popcount(q2 ^ sl[u].s2);
            cand_hm[nc] = static_cast<uint8_t>(hm);
            cand_e[nc] = e1 - 1u;
            ++cnt[hm + 1];
            ++nc;
          }
        }
        for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];
        for (int i = 0; i < nc; ++i) ord_e[cnt[cand_hm[i]]++] = cand_e[i];

        int npre = 0;
        uint32_t pid[512];
        if (++dstamp == 0) { std::memset(dst, 0, sizeof(dst)); dstamp = 1; }
        const uint32_t stmp = dstamp;
        const int nall = cnt[kSk];
        for (int i = 0; i < nall && npre < cfg.pre; ++i) {
          const uint32_t e = ord_e[i];
          for (uint32_t xi = (e * 0x9E3779B1u) >> 22;; xi = (xi + 1) & (kDedupRt - 1)) {
            if (dst[xi] != stmp) { dst[xi] = stmp; dke[xi] = e; pid[npre++] = e; break; }
            if (dke[xi] == e) break;
          }
        }

        int nk = 0;
        uint32_t kid[kKMax];
        double ks[kKMax];
        const double qn = n2 > 0 ? 1.0 / std::sqrt(static_cast<double>(n2)) : 0.0;
        __m256i cev[2], cov[2], aev[2], aov[2];
        alignas(32) int8_t ce[kKB], co[kKB];
        for (int c = 0; c < kKB; ++c) { ce[c] = ck[2 * c]; co[c] = ck[2 * c + 1]; }
        for (int v = 0; v < 2; ++v) {
          cev[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(ce + 32 * v));
          cov[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(co + 32 * v));
          aev[v] = _mm256_abs_epi8(cev[v]);
          aov[v] = _mm256_abs_epi8(cov[v]);
        }
        const __m256i m0f = _mm256_set1_epi8(0x0F), m08 = _mm256_set1_epi8(8), one16 = _mm256_set1_epi16(1);
        for (int a = 0; a < npre; ++a) {
          const uint32_t ri = pid[a] & (kNLoc - 1);
          const uint8_t* kk = &key[size_t(ri) * kKB];
          __m256i da = _mm256_setzero_si256(), na = _mm256_setzero_si256();
          for (int v = 0; v < 2; ++v) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kk + 32 * v));
            const __m256i lo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(xv, m0f), m08), m08);
            const __m256i hi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(xv, 4), m0f), m08), m08);
            da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aev[v], _mm256_sign_epi8(lo, cev[v])));
            da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aov[v], _mm256_sign_epi8(hi, cov[v])));
            const __m256i al = _mm256_abs_epi8(lo), ah = _mm256_abs_epi8(hi);
            na = _mm256_add_epi16(na, _mm256_maddubs_epi16(al, al));
            na = _mm256_add_epi16(na, _mm256_maddubs_epi16(ah, ah));
          }
          const __m256i tv = _mm256_hadd_epi32(_mm256_madd_epi16(da, one16), _mm256_madd_epi16(na, one16));
          const __m128i u = _mm_add_epi32(_mm256_castsi256_si128(tv), _mm256_extracti128_si256(tv, 1));
          const __m128i w = _mm_hadd_epi32(u, u);
          const int32_t d = _mm_cvtsi128_si32(w);
          const uint32_t kn2 = static_cast<uint32_t>(_mm_extract_epi32(w, 1));
          const double sim = kn2 > 0 ? d * qn / std::sqrt(static_cast<double>(kn2)) : 0.0;
          if (nk < kKRt || sim > ks[nk - 1]) {
            int j = nk < kKRt ? nk++ : kKRt - 1;
            while (j > 0 && ks[j - 1] < sim) { ks[j] = ks[j - 1]; kid[j] = kid[j - 1]; --j; }
            ks[j] = sim; kid[j] = ri;
          }
        }

        // Followers
        const bool ngen = !(p1 < static_cast<double>(kGqE3) / 1000.0);
        if (!ngen) {
          if (fn[0] > 0) {
            ghead = ghead % kG + 1;
            fn[ghead] = fn[0]; fq[ghead] = fq[0];
            for (int j = 0; j < fn[0]; ++j) { fvp[ghead][j] = fvp[0][j]; fsim[ghead][j] = fsim[0][j]; fal[ghead][j] = fal[0][j]; }
          }
          fn[0] = nk; fq[0] = spos;
          for (int j = 0; j < nk; ++j) {
            fvp[0][j] = epos[kid[j]];
            fsim[0][j] = ks[j];
            fal[0][j] = (spos - epos[kid[j]] < kHist) ? 1 : 0;
          }
        }

        // Gather fresh + surviving followed neighbours
        const double invT = 1000.0 / static_cast<double>(cfg.temp_e3);
        if (nk > 0) {
          smax_cur = ks[0];
          for (int j = 0; j < nk; ++j) {
            nbyte[nn] = val[kid[j]];
            nw[nn] = std::exp((ks[j] - smax_cur) * invT);
            wsum += nw[nn];
            ++nn;
          }
        }
        const int g0 = ngen ? 0 : 1;
        for (int g = g0; g <= kG; ++g) {
          if (fn[g] <= 0) continue;
          const uint64_t t = spos - fq[g];
          if (t == 0 || t > static_cast<uint64_t>(cfg.wtmax)) continue;
          double gm = -1e9;
          for (int j = 0; j < fn[g]; ++j) if (fal[g][j] && fsim[g][j] > gm) gm = fsim[g][j];
          if (gm < -1e8) continue;
          if (gm > smax_cur) smax_cur = gm;
          for (int j = 0; j < fn[g] && nn < kNbRt; ++j) {
            if (!fal[g][j]) continue;
            const uint64_t np = fvp[g][j] + t;
            if (np >= spos || spos - np >= kHist) continue;
            nbyte[nn] = hist[np & (kHist - 1)];
            nw[nn] = std::exp((fsim[g][j] - gm) * invT);
            wsum += nw[nn];
            ++nn;
          }
        }

        if (nn > 0 && wsum > 0.0) {
          double bmass[256] = {};
          for (int j = 0; j < nn; ++j) bmass[nbyte[j]] += nw[j];
          int ctop = 0;
          for (int b = 1; b < 256; ++b) if (bmass[b] > bmass[ctop]) ctop = b;
          agr = (ctop == rec.top1_byte) ? 1 : 0;
          if (spos >= static_cast<uint64_t>(cfg.eval_skip)) {
            hits++;
            total_nn_found += static_cast<uint64_t>(nn);
            top1_tot++;
            if (ctop == rec.byte) top1_hits++;
          }
        }
      }
    }

    // 4. Exact 8-bit arithmetic evaluation (TF alone vs TF + SEMCACHE online AdaGrad mixer!)
    int prefix_lo = 0, prefix_hi = 256;
    const uint8_t target = rec.byte;
    for (int bitpos = 0; bitpos < 8; ++bitpos) {
      const int mid = (prefix_lo + prefix_hi) >> 1;
      double m0 = 0.0, m1 = 0.0;
      for (int b = prefix_lo; b < mid; ++b) m0 += p256[b];
      for (int b = mid; b < prefix_hi; ++b) m1 += p256[b];
      const double p_tf = (m0 + m1) > 0.0 ? std::max(1e-7, std::min(1.0 - 1e-7, m1 / (m0 + m1))) : 0.5;
      const int bit = (target >> (7 - bitpos)) & 1;
      const double z_tf = std::log(p_tf / (1.0 - p_tf));

      double p_mix = p_tf;
      if (nn > 0 && wsum > 0.0) {
        double sm0 = 0.0, sm1 = 0.0;
        for (int j = 0; j < nn; ++j) {
          const int nb = nbyte[j];
          if (nb >= prefix_lo && nb < prefix_hi) {
            if (nb < mid) sm0 += nw[j]; else sm1 += nw[j];
          }
        }
        const double sm = sm0 + sm1;
        if (sm > 0.0) {
          const double rc = sm / wsum;
          const double rx = clamp_d(std::log((sm1 / sm + 0.01) / (sm0 / sm + 0.01)), 8.0);
          const double f[6] = {z_tf, rx, rc * rx, smax_cur * rx, (agr ? 1.0 : -1.0) * rx, 1.0};
          double z = 0.0;
          for (int k = 0; k < 6; ++k) z += mw[bitpos][k] * f[k];
          z = clamp_d(z, 16.0);
          p_mix = 1.0 / (1.0 + std::exp(-z));
          const double err = p_mix - static_cast<double>(bit);
          const double lr = 0.03;
          for (int k = 0; k < 6; ++k) {
            const double g = err * f[k];
            mg[bitpos][k] += g * g;
            mw[bitpos][k] -= lr * g / (std::sqrt(mg[bitpos][k]) + 1e-6);
          }
        }
      }

      if (spos >= static_cast<uint64_t>(cfg.eval_skip)) {
        const double pt_b = bit ? p_tf : (1.0 - p_tf);
        const double pm_b = bit ? p_mix : (1.0 - p_mix);
        bits_tf_total += -std::log2(std::max(1e-9, pt_b));
        bits_sem_total += -std::log2(std::max(1e-9, pm_b));
      }

      if (bit == 0) prefix_hi = mid; else prefix_lo = mid;
    }

    if (spos >= static_cast<uint64_t>(cfg.eval_skip)) eval_bytes++;
    prev_byte = target;
  }

  auto t1 = std::chrono::steady_clock::now();
  const double wall_s = std::chrono::duration<double>(t1 - t0).count();
  ::munmap(map, static_cast<size_t>(st.st_size));

  const double tf_bpb = bits_tf_total / std::max<uint64_t>(eval_bytes, 1);
  const double sem_bpb = bits_sem_total / std::max<uint64_t>(eval_bytes, 1);
  const double delta_bpb = sem_bpb - tf_bpb;
  // Project to 478 MB text stream (in KB)
  const double proj_kb = delta_bpb * 478000000.0 / 8.0 / 1024.0;
  std::printf(
      "SEM_RESULT gap=%d zscore=%d proj=%d temp=%d kk=%d pre=%d flip=%d qp=%d wtmax=%d "
      "eval_b=%llu wall_s=%.2f tf_bpb=%.6f sem_bpb=%.6f delta_bpb=%+.6f proj_478M_kb=%+.1f "
      "hit_rate=%.4f top1_acc=%.4f avg_nn=%.1f\n",
      cfg.gap, cfg.zscore, proj_mode, cfg.temp_e3, kKRt, cfg.pre, cfg.flip, cfg.qp_e3, cfg.wtmax,
      static_cast<unsigned long long>(eval_bytes), wall_s,
      tf_bpb, sem_bpb, delta_bpb, proj_kb,
      queries ? static_cast<double>(hits) / static_cast<double>(queries) : 0.0,
      top1_tot ? static_cast<double>(top1_hits) / static_cast<double>(top1_tot) : 0.0,
      hits ? static_cast<double>(total_nn_found) / static_cast<double>(hits) : 0.0);
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "fw";
  std::string weights_path, stream_path, dump_path, trace_path;
  uint64_t offset = 23050000, length = 524288, warmup = 65536;
  bool print_prof = false;
  SemReplayCfg scfg;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
    if (a == "--mode") mode = next();
    else if (a == "--weights") weights_path = next();
    else if (a == "--stream") stream_path = next();
    else if (a == "--offset") offset = std::stoull(next());
    else if (a == "--length") length = std::stoull(next());
    else if (a == "--warmup") warmup = std::stoull(next());
    else if (a == "--dump") dump_path = next();
    else if (a == "--trace") trace_path = next();
    else if (a == "--prof") print_prof = true;
    else if (a == "--gap") scfg.gap = std::stoi(next());
    else if (a == "--zscore") scfg.zscore = std::stoi(next());
    else if (a == "--temp") scfg.temp_e3 = std::stoi(next());
    else if (a == "--kk") scfg.kk = std::stoi(next());
    else if (a == "--pre") scfg.pre = std::stoi(next());
    else if (a == "--flip") scfg.flip = std::stoi(next());
    else if (a == "--qp") scfg.qp_e3 = std::stoi(next());
    else if (a == "--sp") scfg.sp_e3 = std::stoi(next());
    else if (a == "--wtmax") scfg.wtmax = std::stoi(next());
    else if (a == "--cen") scfg.cen = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--eval-skip") scfg.eval_skip = std::stoi(next());
    else if (a == "--proj-bin") scfg.proj_path = next();
    else if (a == "--proj-mode") scfg.proj_mode = std::stoi(next());
  }

  if (mode == "fw" || mode == "dump_sem") {
    return run_tf_mode(mode, weights_path, stream_path, offset, length, warmup, dump_path, print_prof);
  } else if (mode == "sem_replay") {
    return run_sem_replay(trace_path, scfg);
  }
  std::fprintf(stderr, "Unknown --mode %s\n", mode.c_str());
  return 1;
}
