#pragma once
/**
 * QUILLAN.CPP v2.0 — NATIVE C++20 / AVX2 / I2_S INFERENCE ENGINE
 * ===============================================================
 * Architecture: Quillan-Ronin v5.4.0-ONI (Mini 24L GQA & Flagship 16L GQA)
 *
 * Capabilities:
 *   1. Dynamic QLON v2 binary loader (supports Mini 24L H=896 14Q/2KV & Flagship 16L H=2048 32Q/8KV)
 *   2. Native BitNet I2_S 2-bit packed ternary GEMV (4 weights/byte, 128-weight 32B interleaved stride)
 *      via AVX2 _mm256_maddubs_epi16 (vpmaddubsw) + OpenMP multi-threading
 *   3. Exact ONI Transformer Block: RMSNorm + GQA Attention + Half-Split RoPE + SwiGLU (silu(gate)*act)
 *   4. OpenMP + AVX2 FMA tied LM-head projection over full 151,648 vocabulary
 *   5. Contiguous KV-Cache, HardwareGovernor, LeeMach6Governor, NextVerse QCC/QSVM, Quantum math helpers
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <intrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) || defined(_MSC_VER) || defined(__x86_64__)
#include <immintrin.h>
#define QUILLAN_HAS_AVX2 1
#else
#define QUILLAN_HAS_AVX2 0
#endif

namespace quillan {

// ---------------------------------------------------------------------------
// 1. Model Configuration & QLON v2 Binary Header
// ---------------------------------------------------------------------------
constexpr uint32_t QLON_MAGIC = 0x514C4F4EU; // "QLON"
constexpr uint32_t QLON_VERSION = 2U;

struct QlonHeaderV2 {
    uint32_t magic       = QLON_MAGIC;
    uint32_t version     = QLON_VERSION;
    uint32_t vocab_size  = 151648;
    uint32_t hidden_dim  = 896;
    uint32_t ffn_dim     = 4864;
    uint32_t n_layers    = 24;
    uint32_t n_heads     = 14;
    uint32_t n_kv_heads  = 2;
    uint32_t head_dim    = 64;
    uint32_t max_seq_len = 2048;
    uint32_t quant_mode  = 1;       // 1 = I2_S 2-bit interleaved 128-stride + per-row fp32 scale
    float    rope_theta  = 1000000.0f;
    float    eps         = 1e-6f;
};
static_assert(sizeof(QlonHeaderV2) == 52, "QlonHeaderV2 must remain 52 bytes");

struct ModelConfig {
    int vocab_size  = 151648;
    int hidden_dim  = 896;
    int ffn_dim     = 4864;
    int n_layers    = 24;
    int n_heads     = 14;
    int n_kv_heads  = 2;
    int head_dim    = 64;
    int max_seq_len = 2048;
    float rope_theta = 1000000.0f;
    float eps        = 1e-6f;
    uint32_t magic   = QLON_MAGIC;
    uint32_t version = QLON_VERSION;
};

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
    uint32_t exp  = (h & 0x7C00U) >> 10;
    uint32_t mant = (h & 0x03FFU);
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFU;
            f = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000U | (mant << 13);
    } else {
        f = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// ---------------------------------------------------------------------------
// 2. Hardware Memory & Governor Utilities
// ---------------------------------------------------------------------------
class HardwareGovernor {
public:
    static void applyHighPerformanceProfile() {
#ifdef _WIN32
        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        SetProcessPriorityBoost(GetCurrentProcess(), FALSE);
        EmptyWorkingSet(GetCurrentProcess());
#endif
    }

    static size_t getWorkingSetKB() {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            return pmc.WorkingSetSize / 1024;
        }
#endif
        return 0;
    }

    static uint64_t getCycleCount() {
#ifdef _WIN32
        return __rdtsc();
#else
        return 0;
#endif
    }
};

class LeeMach6Governor {
public:
    float target_latency_ms = 50.0f;
    float current_scale     = 1.0f;
    std::vector<float> latency_history;

    float regulate(float step_latency_ms) {
        latency_history.push_back(step_latency_ms);
        if (latency_history.size() > 16) {
            latency_history.erase(latency_history.begin());
        }
        float sum = 0.0f;
        for (float v : latency_history) sum += v;
        float avg = sum / static_cast<float>(latency_history.size());

        if (avg > target_latency_ms * 1.3f) {
            current_scale = std::max(0.70f, current_scale * 0.95f);
        } else if (avg < target_latency_ms * 0.7f) {
            current_scale = std::min(1.0f, current_scale * 1.05f);
        }
        return current_scale;
    }
};

// ---------------------------------------------------------------------------
// 3. 32-Byte Aligned Buffer for AVX2 Vectors
// ---------------------------------------------------------------------------
template <typename T>
class AlignedBuffer {
public:
    size_t count = 0;
    T* data = nullptr;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t n) { allocate(n); }
    ~AlignedBuffer() { free(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept {
        data = other.data;
        count = other.count;
        other.data = nullptr;
        other.count = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            free();
            data = other.data;
            count = other.count;
            other.data = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        free();
        count = n;
        if (n == 0) return;
        size_t bytes = ((n * sizeof(T) + 31) / 32) * 32;
#ifdef _WIN32
        data = static_cast<T*>(_aligned_malloc(bytes, 32));
#else
        data = static_cast<T*>(aligned_alloc(32, bytes));
#endif
        if (!data) throw std::bad_alloc();
        std::memset(data, 0, bytes);
    }

    void free() {
        if (data) {
#ifdef _WIN32
            _aligned_free(data);
#else
            ::free(data);
#endif
            data = nullptr;
            count = 0;
        }
    }

    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
};

// ---------------------------------------------------------------------------
// 4. BitNet 1.58b I2_S Packed Ternary Matrix (2-bit packed, 4 weights/byte)
// ---------------------------------------------------------------------------
struct TernaryWeightMatrix {
    int in_features  = 0;
    int out_features = 0;
    bool has_bias    = false;
    // Packed as 128-weight blocks (32 bytes/block):
    // byte b in [0..31] stores columns j+b (bits 0..1), j+32+b (bits 2..3), j+64+b (bits 4..5), j+96+b (bits 6..7)
    // unsigned 2-bit offset values w_u2 = (w_ternary + 1) in {0, 1, 2}.
    AlignedBuffer<uint8_t> w_packed;
    AlignedBuffer<float>   row_scales;
    AlignedBuffer<float>   bias;

    void init(int in_f, int out_f, bool with_bias = false) {
        in_features = in_f;
        out_features = out_f;
        has_bias = with_bias;
        int row_bytes = ((in_f + 3) / 4);
        w_packed.allocate(static_cast<size_t>(out_f) * static_cast<size_t>(row_bytes));
        row_scales.allocate(out_f);
        std::fill(row_scales.data, row_scales.data + out_f, 1.0f);
        if (has_bias) {
            bias.allocate(out_f);
        } else {
            bias.free();
        }
    }
};

// ---------------------------------------------------------------------------
// 5. Native NextVerse QCC & QSVM Algorithm Ports
// ---------------------------------------------------------------------------
class NextVerseEngine {
public:
    static float calculate_jqld(float base_clock_ghz, int n_grover, int n_rowen, int n_custom, float delta_q) {
        float sum_exp = (n_grover * 0.6f * 0.4f) + (n_rowen * 0.4f * 0.3f) + (n_custom * 0.7f * 0.5f);
        float eff_exp = sum_exp / (1.0f + delta_q);
        float speedup = std::pow(2.0f, eff_exp);
        return base_clock_ghz * speedup;
    }

    static float calculate_lvvm(float jqld_q, float r_vm, float psi_vm, float mu_vm, float tau_vm) {
        float numerator = r_vm + psi_vm * (1.0f - mu_vm);
        float denominator = 1.0f + tau_vm;
        return jqld_q * (numerator / denominator);
    }
};

// ---------------------------------------------------------------------------
// 6. Custom Quantum Cognitive Formulas (Native C++ Ports)
// ---------------------------------------------------------------------------
class QuantumCognitiveEngine {
public:
    static float compute_aqcs(const float* weights, const float* node_matrix, int num_nodes, int dim) {
#if QUILLAN_HAS_AVX2
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float tail_sum = 0.0f;
        for (int i = 0; i < num_nodes; ++i) {
            __m256 w = _mm256_set1_ps(weights[i]);
            const float* row = node_matrix + (i * dim);
            int d = 0;
            for (; d + 15 < dim; d += 16) {
                __m256 r0 = _mm256_loadu_ps(row + d);
                __m256 r1 = _mm256_loadu_ps(row + d + 8);
                acc0 = _mm256_fmadd_ps(w, r0, acc0);
                acc1 = _mm256_fmadd_ps(w, r1, acc1);
            }
            for (; d < dim; ++d) {
                tail_sum += weights[i] * row[d];
            }
        }
        __m256 combined = _mm256_add_ps(acc0, acc1);
        alignas(32) float buf[8];
        _mm256_storeu_ps(buf, combined);
        return tail_sum + buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
#else
        float sum = 0.0f;
        for (int i = 0; i < num_nodes; ++i) {
            for (int d = 0; d < dim; ++d) sum += weights[i] * node_matrix[i * dim + d];
        }
        return sum;
#endif
    }

    static float compute_qhis(const float* h_prev, const float* h_curr, int dim) {
        float dot = 0.0f, norm_p = 0.0f, norm_c = 0.0f;
        for (int i = 0; i < dim; ++i) {
            dot += h_prev[i] * h_curr[i];
            norm_p += h_prev[i] * h_prev[i];
            norm_c += h_curr[i] * h_curr[i];
        }
        return dot / (std::sqrt(norm_p * norm_c) + 1e-12f);
    }

    static float compute_dqro(int num_active_experts, int total_experts, float ffn_dim_scale) {
        return static_cast<float>(num_active_experts) * ffn_dim_scale / static_cast<float>(total_experts);
    }

    static float compute_qics(const float* eigenvals, int n) {
        float entropy = 0.0f;
        for (int i = 0; i < n; ++i) {
            float p = std::max(eigenvals[i], 1e-12f);
            entropy -= p * std::log2(p);
        }
        return entropy;
    }

    static void compute_jqld_dissipation(float* rho, int dim, float gamma, float dt) {
        for (int i = 0; i < dim * dim; ++i) {
            rho[i] = rho[i] * std::exp(-gamma * dt);
        }
    }
};

// ---------------------------------------------------------------------------
// 7. AVX2 Vector & I2_S BitNet Ternary Kernels
// ---------------------------------------------------------------------------
class VectorKernels {
public:
    static void rmsnorm(const float* x, const float* weight, float* out, int dim, float eps = 1e-6f) {
#if QUILLAN_HAS_AVX2
        __m256 sum_sq = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < dim; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            sum_sq = _mm256_fmadd_ps(v, v, sum_sq);
        }
        alignas(32) float buf[8];
        _mm256_storeu_ps(buf, sum_sq);
        float s = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
        for (; i < dim; ++i) s += x[i] * x[i];
        float inv_std = 1.0f / std::sqrt(s / static_cast<float>(dim) + eps);
        __m256 r_std = _mm256_set1_ps(inv_std);
        i = 0;
        for (; i + 7 < dim; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            __m256 w = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(v, r_std), w));
        }
        for (; i < dim; ++i) out[i] = x[i] * inv_std * weight[i];
#else
        float sum_sq = 0.0f;
        for (int i = 0; i < dim; ++i) sum_sq += x[i] * x[i];
        float inv_std = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_std * weight[i];
#endif
    }

    // Per-token symmetric INT8 activation quantization [-127, 127]
    static float quantize_act_int8(const float* x, int8_t* x_q, int len) {
        float amax = 1e-8f;
#if QUILLAN_HAS_AVX2
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < len; i += 8) {
            __m256 v = _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask);
            vmax = _mm256_max_ps(vmax, v);
        }
        alignas(32) float mbuf[8];
        _mm256_storeu_ps(mbuf, vmax);
        for (int k = 0; k < 8; ++k) amax = std::max(amax, mbuf[k]);
        for (; i < len; ++i) amax = std::max(amax, std::fabs(x[i]));
#else
        for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(x[i]));
#endif
        float inv_scale = 127.0f / amax;
        for (int i = 0; i < len; ++i) {
            int q = static_cast<int>(std::nearbyintf(x[i] * inv_scale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            x_q[i] = static_cast<int8_t>(q);
        }
        return amax / 127.0f;
    }

    // AVX2 I2_S BitNet GEMV (from F:\02_QUILLAN\kernels\quillan_avx2_ternary.cpp)
    // Weights packed 4/byte as unsigned u2 = w + 1 in {0, 1, 2} with 128-col 32-byte interleaved stride.
    // Identity: sum_j (w_j + 1) * x_j - sum_j x_j == sum_j w_j * x_j
    static void bitnet_gemv_i2s(
        const TernaryWeightMatrix& w,
        const int8_t* x_quant,
        float x_scale,
        float* out
    ) {
        const int in_dim = w.in_features;
        const int out_dim = w.out_features;
        const int row_bytes = (in_dim + 3) / 4;

        int32_t x_sum = 0;
        for (int j = 0; j < in_dim; ++j) {
            x_sum += static_cast<int32_t>(x_quant[j]);
        }

#if QUILLAN_HAS_AVX2
        const __m256i mask_2bit = _mm256_set1_epi8(0x03);
        const __m256i ones_16   = _mm256_set1_epi16(1);
#endif

        #pragma omp parallel for schedule(static) if(out_dim >= 256)
        for (int row = 0; row < out_dim; ++row) {
            const uint8_t* w_row = w.w_packed.data + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);
            int32_t dot_offset = 0;
            int j = 0;

#if QUILLAN_HAS_AVX2
            __m256i acc_i32 = _mm256_setzero_si256();
            for (; j + 127 < in_dim; j += 128) {
                __m256i w_bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + (j >> 2)));
                __m256i w0 = _mm256_and_si256(w_bytes, mask_2bit);
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 2), mask_2bit);
                __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 4), mask_2bit);
                __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 6), mask_2bit);

                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_quant + j));
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_quant + j + 32));
                __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_quant + j + 64));
                __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_quant + j + 96));

                __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(w0, x0), _mm256_maddubs_epi16(w1, x1));
                __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(w2, x2), _mm256_maddubs_epi16(w3, x3));
                __m256i p_all = _mm256_add_epi16(p01, p23);
                acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p_all, ones_16));
            }
            __m128i lo = _mm256_castsi256_si128(acc_i32);
            __m128i hi = _mm256_extracti128_si256(acc_i32, 1);
            __m128i sum128 = _mm_add_epi32(lo, hi);
            sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
            sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
            dot_offset = _mm_cvtsi128_si32(sum128);
#endif
            for (; j < in_dim; ++j) {
                uint8_t byte_val = w_row[j >> 2];
                int32_t wu2 = static_cast<int32_t>((byte_val >> ((j & 3) * 2)) & 0x03);
                dot_offset += wu2 * static_cast<int32_t>(x_quant[j]);
            }

            int32_t true_dot = dot_offset - x_sum;
            float y = static_cast<float>(true_dot) * w.row_scales[row] * x_scale;
            if (w.has_bias) y += w.bias[row];
            out[row] = y;
        }
    }

    static void bitnet_linear(
        const float* x,
        const TernaryWeightMatrix& w,
        float* out,
        int8_t* x_q_scratch
    ) {
        float x_scale = quantize_act_int8(x, x_q_scratch, w.in_features);
        bitnet_gemv_i2s(w, x_q_scratch, x_scale, out);
    }

    // Half-split RoPE matching quillan_v5_4_oni RotaryEmbedding (style="half"):
    // pairs index d in [0, half) with index d + half.
    static void apply_rope_half(float* vec, int n_heads, int head_dim, int pos, float rope_theta) {
        const int half = head_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            float* vh = vec + h * head_dim;
            for (int d = 0; d < half; ++d) {
                float exponent = (2.0f * static_cast<float>(d)) / static_cast<float>(head_dim);
                float inv_freq = 1.0f / std::pow(rope_theta, exponent);
                float angle = static_cast<float>(pos) * inv_freq;
                float c = std::cos(angle);
                float s = std::sin(angle);
                float x1 = vh[d];
                float x2 = vh[d + half];
                vh[d]        = x1 * c - x2 * s;
                vh[d + half] = x2 * c + x1 * s;
            }
        }
    }

    static void softmax(float* x, int size) {
        float max_val = -1e30f;
        for (int i = 0; i < size; ++i) max_val = std::max(max_val, x[i]);
        float sum_exp = 0.0f;
        for (int i = 0; i < size; ++i) {
            x[i] = std::exp(x[i] - max_val);
            sum_exp += x[i];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-12f);
        for (int i = 0; i < size; ++i) x[i] *= inv_sum;
    }

    static void swiglu_mul(const float* gate, const float* act, float* out, int size) {
        for (int i = 0; i < size; ++i) {
            float g = gate[i];
            float sig = 1.0f / (1.0f + std::exp(-g));
            out[i] = (g * sig) * act[i];
        }
    }
};

// ---------------------------------------------------------------------------
// 8. ONI Transformer Layer Data Structures
// ---------------------------------------------------------------------------
struct TransformerLayer {
    AlignedBuffer<float> norm1_weight;
    AlignedBuffer<float> norm2_weight;

    TernaryWeightMatrix c_attn;   // hidden_dim -> (n_heads + 2 * n_kv_heads) * head_dim
    TernaryWeightMatrix c_proj;   // n_heads * head_dim -> hidden_dim
    TernaryWeightMatrix mlp_fc;   // hidden_dim -> 2 * ffn_dim (gate + act)
    TernaryWeightMatrix mlp_proj; // ffn_dim -> hidden_dim

    void init(int hidden_dim, int ffn_dim, int n_heads, int n_kv_heads, int head_dim, bool attn_bias) {
        norm1_weight.allocate(hidden_dim);
        norm2_weight.allocate(hidden_dim);
        std::fill(norm1_weight.data, norm1_weight.data + hidden_dim, 1.0f);
        std::fill(norm2_weight.data, norm2_weight.data + hidden_dim, 1.0f);

        int qkv_out = (n_heads + 2 * n_kv_heads) * head_dim;
        c_attn.init(hidden_dim, qkv_out, attn_bias);
        c_proj.init(n_heads * head_dim, hidden_dim, attn_bias);
        mlp_fc.init(hidden_dim, 2 * ffn_dim, false);
        mlp_proj.init(ffn_dim, hidden_dim, false);
    }
};

// ---------------------------------------------------------------------------
// 9. Contiguous GQA KV-Cache
// ---------------------------------------------------------------------------
struct KVCache {
    int n_layers    = 0;
    int max_seq_len = 0;
    int kv_dim      = 0;
    int current_pos = 0;

    AlignedBuffer<float> k_cache;
    AlignedBuffer<float> v_cache;

    void init(int layers, int seq_len, int kv_d) {
        n_layers = layers;
        max_seq_len = seq_len;
        kv_dim = kv_d;
        current_pos = 0;
        k_cache.allocate(static_cast<size_t>(layers) * seq_len * kv_d);
        v_cache.allocate(static_cast<size_t>(layers) * seq_len * kv_d);
    }

    float* get_k(int layer, int pos) {
        return k_cache.data + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }

    float* get_v(int layer, int pos) {
        return v_cache.data + (static_cast<size_t>(layer) * max_seq_len + pos) * kv_dim;
    }

    void reset() { current_pos = 0; }
};

// ---------------------------------------------------------------------------
// 10. Complete Quillan.cpp v2 Engine
// ---------------------------------------------------------------------------
class QuillanEngine {
public:
    ModelConfig cfg;
    AlignedBuffer<float> token_embeddings; // vocab_size * hidden_dim (also used for tied lm_head)
    AlignedBuffer<float> final_norm;       // hidden_dim
    std::vector<TransformerLayer> layers;
    KVCache kv_cache;

    // Reusable per-token scratchpads
    AlignedBuffer<float>  x_buf;
    AlignedBuffer<float>  norm_buf;
    AlignedBuffer<float>  qkv_buf;
    AlignedBuffer<float>  attn_out;
    AlignedBuffer<float>  proj_out;
    AlignedBuffer<float>  fc_buf;
    AlignedBuffer<float>  swiglu_buf;
    AlignedBuffer<float>  logits;
    AlignedBuffer<int8_t> act_q_scratch;

    LeeMach6Governor governor;

    QuillanEngine() = default;

    void initialize(const ModelConfig& config, bool attn_bias = false) {
        cfg = config;
        token_embeddings.allocate(static_cast<size_t>(cfg.vocab_size) * cfg.hidden_dim);
        final_norm.allocate(cfg.hidden_dim);
        std::fill(final_norm.data, final_norm.data + cfg.hidden_dim, 1.0f);

        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            layers[l].init(cfg.hidden_dim, cfg.ffn_dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, attn_bias);
        }

        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        kv_cache.init(cfg.n_layers, cfg.max_seq_len, kv_dim);

        x_buf.allocate(cfg.hidden_dim);
        norm_buf.allocate(cfg.hidden_dim);
        qkv_buf.allocate((cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim);
        attn_out.allocate(cfg.n_heads * cfg.head_dim);
        proj_out.allocate(cfg.hidden_dim);
        fc_buf.allocate(2 * cfg.ffn_dim);
        swiglu_buf.allocate(cfg.ffn_dim);
        logits.allocate(cfg.vocab_size);
        act_q_scratch.allocate(std::max(cfg.hidden_dim, cfg.ffn_dim));

        HardwareGovernor::applyHighPerformanceProfile();
    }

    static void read_ternary_matrix(std::ifstream& in, TernaryWeightMatrix& mat) {
        uint8_t flags = 0;
        in.read(reinterpret_cast<char*>(&flags), sizeof(flags));
        bool with_bias = (flags & 1U) != 0;
        int32_t in_f = 0, out_f = 0;
        in.read(reinterpret_cast<char*>(&in_f), sizeof(in_f));
        in.read(reinterpret_cast<char*>(&out_f), sizeof(out_f));
        mat.init(in_f, out_f, with_bias);
        in.read(reinterpret_cast<char*>(mat.row_scales.data), static_cast<std::streamsize>(out_f) * sizeof(float));
        in.read(reinterpret_cast<char*>(mat.w_packed.data), static_cast<std::streamsize>(mat.w_packed.count));
        if (with_bias) {
            in.read(reinterpret_cast<char*>(mat.bias.data), static_cast<std::streamsize>(out_f) * sizeof(float));
        }
    }

    void load_qlon(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open QLON model: " + path);

        QlonHeaderV2 hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in || hdr.magic != QLON_MAGIC || hdr.version != QLON_VERSION) {
            throw std::runtime_error("Invalid QLON v2 header in: " + path);
        }

        ModelConfig loaded_cfg;
        loaded_cfg.vocab_size  = static_cast<int>(hdr.vocab_size);
        loaded_cfg.hidden_dim  = static_cast<int>(hdr.hidden_dim);
        loaded_cfg.ffn_dim     = static_cast<int>(hdr.ffn_dim);
        loaded_cfg.n_layers    = static_cast<int>(hdr.n_layers);
        loaded_cfg.n_heads     = static_cast<int>(hdr.n_heads);
        loaded_cfg.n_kv_heads  = static_cast<int>(hdr.n_kv_heads);
        loaded_cfg.head_dim    = static_cast<int>(hdr.head_dim);
        loaded_cfg.max_seq_len = static_cast<int>(hdr.max_seq_len);
        loaded_cfg.rope_theta  = hdr.rope_theta;
        loaded_cfg.eps         = hdr.eps;
        initialize(loaded_cfg, false);

        // Embeddings stored as uint16 IEEE FP16 to keep QLON compact on disk
        size_t emb_elems = static_cast<size_t>(cfg.vocab_size) * cfg.hidden_dim;
        std::vector<uint16_t> wte_f16(emb_elems);
        in.read(reinterpret_cast<char*>(wte_f16.data()), static_cast<std::streamsize>(emb_elems * sizeof(uint16_t)));
        for (size_t i = 0; i < emb_elems; ++i) {
            token_embeddings[i] = fp16_to_fp32(wte_f16[i]);
        }

        in.read(reinterpret_cast<char*>(final_norm.data), static_cast<std::streamsize>(cfg.hidden_dim) * sizeof(float));

        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& layer = layers[l];
            in.read(reinterpret_cast<char*>(layer.norm1_weight.data), static_cast<std::streamsize>(cfg.hidden_dim) * sizeof(float));
            in.read(reinterpret_cast<char*>(layer.norm2_weight.data), static_cast<std::streamsize>(cfg.hidden_dim) * sizeof(float));
            read_ternary_matrix(in, layer.c_attn);
            read_ternary_matrix(in, layer.c_proj);
            read_ternary_matrix(in, layer.mlp_fc);
            read_ternary_matrix(in, layer.mlp_proj);
        }
        if (!in) throw std::runtime_error("Truncated QLON v2 file while reading layers: " + path);
    }

    int forward_token(int token_id, float temperature = 0.0f, int top_k = 40) {
        auto t0 = std::chrono::high_resolution_clock::now();
        int safe_id = std::clamp(token_id, 0, cfg.vocab_size - 1);

        const float* emb = token_embeddings.data + static_cast<size_t>(safe_id) * cfg.hidden_dim;
        std::memcpy(x_buf.data, emb, cfg.hidden_dim * sizeof(float));

        const int pos = kv_cache.current_pos;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int group_size = std::max(1, cfg.n_heads / cfg.n_kv_heads);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& layer = layers[l];

            // 1. Pre-norm + QKV I2_S projection
            VectorKernels::rmsnorm(x_buf.data, layer.norm1_weight.data, norm_buf.data, cfg.hidden_dim, cfg.eps);
            VectorKernels::bitnet_linear(norm_buf.data, layer.c_attn, qkv_buf.data, act_q_scratch.data);

            float* q = qkv_buf.data;
            float* k = qkv_buf.data + q_dim;
            float* v = qkv_buf.data + q_dim + kv_dim;

            VectorKernels::apply_rope_half(q, cfg.n_heads, cfg.head_dim, pos, cfg.rope_theta);
            VectorKernels::apply_rope_half(k, cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta);

            std::memcpy(kv_cache.get_k(l, pos), k, kv_dim * sizeof(float));
            std::memcpy(kv_cache.get_v(l, pos), v, kv_dim * sizeof(float));

            // 2. Grouped-Query Attention (GQA)
            std::memset(attn_out.data, 0, q_dim * sizeof(float));
            std::vector<float> scores(pos + 1);
            for (int h = 0; h < cfg.n_heads; ++h) {
                int kv_h = h / group_size;
                const float* q_head = q + h * cfg.head_dim;
                float* out_head = attn_out.data + h * cfg.head_dim;
                for (int p = 0; p <= pos; ++p) {
                    const float* k_past = kv_cache.get_k(l, p) + kv_h * cfg.head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < cfg.head_dim; ++d) dot += q_head[d] * k_past[d];
                    scores[p] = dot * attn_scale;
                }
                VectorKernels::softmax(scores.data(), pos + 1);
                for (int p = 0; p <= pos; ++p) {
                    const float* v_past = kv_cache.get_v(l, p) + kv_h * cfg.head_dim;
                    float w = scores[p];
                    for (int d = 0; d < cfg.head_dim; ++d) out_head[d] += w * v_past[d];
                }
            }

            VectorKernels::bitnet_linear(attn_out.data, layer.c_proj, proj_out.data, act_q_scratch.data);
            for (int i = 0; i < cfg.hidden_dim; ++i) x_buf[i] += proj_out[i];

            // 3. Pre-norm + SwiGLU FFN I2_S
            VectorKernels::rmsnorm(x_buf.data, layer.norm2_weight.data, norm_buf.data, cfg.hidden_dim, cfg.eps);
            VectorKernels::bitnet_linear(norm_buf.data, layer.mlp_fc, fc_buf.data, act_q_scratch.data);
            VectorKernels::swiglu_mul(fc_buf.data, fc_buf.data + cfg.ffn_dim, swiglu_buf.data, cfg.ffn_dim);
            VectorKernels::bitnet_linear(swiglu_buf.data, layer.mlp_proj, proj_out.data, act_q_scratch.data);
            for (int i = 0; i < cfg.hidden_dim; ++i) x_buf[i] += proj_out[i];
        }

        // 4. Final Norm & AVX2/OpenMP tied LM-head projection
        VectorKernels::rmsnorm(x_buf.data, final_norm.data, norm_buf.data, cfg.hidden_dim, cfg.eps);

        const int v_count = cfg.vocab_size;
        const int h_dim = cfg.hidden_dim;
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < v_count; ++v) {
            const float* col = token_embeddings.data + static_cast<size_t>(v) * h_dim;
#if QUILLAN_HAS_AVX2
            __m256 acc = _mm256_setzero_ps();
            int d = 0;
            for (; d + 7 < h_dim; d += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(norm_buf.data + d), _mm256_loadu_ps(col + d), acc);
            }
            alignas(32) float buf[8];
            _mm256_storeu_ps(buf, acc);
            float dot = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
            for (; d < h_dim; ++d) dot += norm_buf[d] * col[d];
            logits[v] = dot;
#else
            float dot = 0.0f;
            for (int d = 0; d < h_dim; ++d) dot += norm_buf[d] * col[d];
            logits[v] = dot;
#endif
        }

        int next_token = 0;
        if (temperature <= 0.001f || top_k <= 1) {
            float best = logits[0];
            for (int v = 1; v < cfg.vocab_size; ++v) {
                if (logits[v] > best) {
                    best = logits[v];
                    next_token = v;
                }
            }
        } else {
            for (int v = 0; v < cfg.vocab_size; ++v) logits[v] /= temperature;
            int k = std::min(top_k, cfg.vocab_size);
            std::vector<std::pair<float, int>> top_candidates(cfg.vocab_size);
            for (int v = 0; v < cfg.vocab_size; ++v) top_candidates[v] = {logits[v], v};
            std::partial_sort(
                top_candidates.begin(),
                top_candidates.begin() + k,
                top_candidates.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; }
            );
            std::vector<float> top_probs(k);
            for (int i = 0; i < k; ++i) top_probs[i] = top_candidates[i].first;
            VectorKernels::softmax(top_probs.data(), k);
            static std::mt19937 gen(1337);
            std::discrete_distribution<> dist(top_probs.begin(), top_probs.end());
            next_token = top_candidates[dist(gen)].second;
        }

        kv_cache.current_pos = (kv_cache.current_pos + 1) % cfg.max_seq_len;
        auto t1 = std::chrono::high_resolution_clock::now();
        governor.regulate(std::chrono::duration<float, std::milli>(t1 - t0).count());
        return next_token;
    }
};

} // namespace quillan
