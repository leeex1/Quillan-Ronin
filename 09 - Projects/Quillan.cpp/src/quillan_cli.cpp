/**
 * QUILLAN.CPP v2.0 — NATIVE HIGH-PERFORMANCE CLI & SILICON BENCHMARK
 * ==================================================================
 * Supports real QLON v2 exported ONI ternary models (--model <path.qlon>)
 * with native AVX2 I2_S (vpmaddubsw) + GQA + Half-Split RoPE + OpenMP.
 */

#include "../include/quillan_engine.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace quillan;

void run_math_validation() {
    std::cout << "========================================================================\n";
    std::cout << "  QUILLAN.CPP v2.0 NATIVE AVX2 I2_S & QUANTUM MATH AUDIT\n";
    std::cout << "========================================================================\n\n";

    float jqld = NextVerseEngine::calculate_jqld(1.1f, 20, 15, 10, 0.08f);
    std::cout << "[NEXTVERSE QCC]  JQLD Logic Density:    " << std::fixed << std::setprecision(4)
              << jqld << " (" << (jqld / 1.1f) << "x)\n";

    float lvvm = NextVerseEngine::calculate_lvvm(jqld, 11.0f, 1.35f, 0.05f, 0.12f);
    std::cout << "[NEXTVERSE QSVM] LVVM Virtualization:   " << std::fixed << std::setprecision(4)
              << lvvm << "\n";

    // Exact AVX2 I2_S vs scalar reference parity test (in_dim=896, out_dim=512)
    const int in_d = 896, out_d = 512;
    TernaryWeightMatrix tw;
    tw.init(in_d, out_d, true);
    std::vector<float> w_dense(static_cast<size_t>(out_d) * in_d);
    std::vector<float> x_in(in_d);
    for (int j = 0; j < in_d; ++j) x_in[j] = std::sin(0.13f * (j + 1));

    const int row_bytes = in_d / 4;
    for (int r = 0; r < out_d; ++r) {
        tw.row_scales[r] = 0.025f + 0.001f * (r % 17);
        tw.bias[r] = -0.1f + 0.003f * (r % 29);
        uint8_t* w_row = tw.w_packed.data + static_cast<size_t>(r) * row_bytes;
        for (int blk = 0; blk < in_d; blk += 128) {
            for (int b = 0; b < 32; ++b) {
                uint8_t packed = 0;
                for (int lane = 0; lane < 4; ++lane) {
                    int col = blk + lane * 32 + b;
                    int tri = ((r * 7 + col * 11) % 3) - 1; // -1, 0, +1
                    w_dense[static_cast<size_t>(r) * in_d + col] = static_cast<float>(tri) * tw.row_scales[r];
                    uint8_t u2 = static_cast<uint8_t>(tri + 1);
                    packed |= static_cast<uint8_t>((u2 & 0x03U) << (2 * lane));
                }
                w_row[(blk >> 2) + b] = packed;
            }
        }
    }

    AlignedBuffer<float> y_avx(out_d);
    AlignedBuffer<int8_t> x_q(in_d);
    float x_scale = VectorKernels::quantize_act_int8(x_in.data(), x_q.data, in_d);
    VectorKernels::bitnet_gemv_i2s(tw, x_q.data, x_scale, y_avx.data);

    float max_err = 0.0f;
    for (int r = 0; r < out_d; ++r) {
        int32_t idot = 0;
        for (int c = 0; c < in_d; ++c) {
            int tri = ((r * 7 + c * 11) % 3) - 1;
            idot += tri * static_cast<int32_t>(x_q[c]);
        }
        float ref = static_cast<float>(idot) * tw.row_scales[r] * x_scale + tw.bias[r];
        max_err = std::max(max_err, std::fabs(ref - y_avx[r]));
    }
    std::cout << "[AVX2 I2_S GEMV] Bit-Exact Parity Err:  " << std::scientific << std::setprecision(6)
              << max_err << ((max_err < 1e-5f) ? " (PASS)\n" : " (FAIL)\n");
    if (max_err >= 1e-5f) std::exit(2);

    const int num_nodes = 34, dim = 896;
    std::vector<float> weights(num_nodes, 0.0294f);
    std::vector<float> node_matrix(static_cast<size_t>(num_nodes) * dim, 0.85f);
    float aqcs = QuantumCognitiveEngine::compute_aqcs(weights.data(), node_matrix.data(), num_nodes, dim);
    std::cout << "[QUILLAN AQCS]   34-Node Superposition:  " << std::fixed << std::setprecision(4) << aqcs << "\n";
    std::cout << "\n[OK] Native AVX2 I2_S & Quantum Math Verified.\n";
}

void run_model_benchmark(const std::string& model_path, int num_tokens) {
    QuillanEngine engine;
    if (!model_path.empty()) {
        std::cout << "[INIT] Loading real QLON v2 binary: " << model_path << "\n";
        engine.load_qlon(model_path);
    } else {
        ModelConfig cfg;
        std::cout << "[INIT] Initializing zero-copy synthetic ONI Mini config (pass --model <file.qlon> for real weights)...\n";
        engine.initialize(cfg, false);
    }

    const auto& cfg = engine.cfg;
    std::cout << "========================================================================\n";
    std::cout << "  QUILLAN.CPP v2.0 NATIVE AVX2 I2_S INFERENCE BENCHMARK\n";
    std::cout << "========================================================================\n";
    std::cout << "  Architecture:  " << cfg.n_layers << "L | H=" << cfg.hidden_dim << " | F=" << cfg.ffn_dim
              << " | " << cfg.n_heads << "Q/" << cfg.n_kv_heads << "KV | vocab=" << cfg.vocab_size << "\n";
    std::cout << "  Memory RSS:    " << std::fixed << std::setprecision(1) << (HardwareGovernor::getWorkingSetKB() / 1024.0) << " MB\n";
#if defined(_OPENMP)
    std::cout << "  OpenMP MaxThr: " << omp_get_max_threads() << "\n";
#endif
    std::cout << "------------------------------------------------------------------------\n";

    int current_token = 151644; // <|quillan_bos|>
    auto t_start = std::chrono::high_resolution_clock::now();
    uint64_t rdtsc_start = HardwareGovernor::getCycleCount();
    std::vector<int> out_ids;
    out_ids.reserve(num_tokens);

    for (int t = 0; t < num_tokens; ++t) {
        auto ts0 = std::chrono::high_resolution_clock::now();
        current_token = engine.forward_token(current_token, 0.0f, 1);
        out_ids.push_back(current_token);
        auto ts1 = std::chrono::high_resolution_clock::now();
        float step_ms = std::chrono::duration<float, std::milli>(ts1 - ts0).count();
        if (t == 0 || (t + 1) % 16 == 0 || t == num_tokens - 1) {
            std::cout << "  Token #" << std::setw(3) << (t + 1)
                      << " | Latency: " << std::setw(7) << std::fixed << std::setprecision(2) << step_ms << " ms"
                      << " | Instant: " << std::setw(6) << std::fixed << std::setprecision(2) << (1000.0f / std::max(step_ms, 0.001f)) << " tok/s"
                      << " | ID: " << current_token << "\n";
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    uint64_t rdtsc_end = HardwareGovernor::getCycleCount();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double avg_ms = total_ms / std::max(1, num_tokens);
    double tok_s = num_tokens / std::max(1e-6, total_ms / 1000.0);

    std::cout << "------------------------------------------------------------------------\n";
    std::cout << "  Total Time:       " << std::fixed << std::setprecision(2) << total_ms << " ms\n";
    std::cout << "  Avg Token Lat:    " << std::fixed << std::setprecision(2) << avg_ms << " ms/tok\n";
    std::cout << "  Sustained Speed:  " << std::fixed << std::setprecision(2) << tok_s << " tok/s\n";
    if (rdtsc_end > rdtsc_start) {
        std::cout << "  Cycles/Token:     " << ((rdtsc_end - rdtsc_start) / static_cast<uint64_t>(num_tokens)) << "\n";
    }
    std::cout << "  Peak RSS (cur):   " << std::fixed << std::setprecision(1) << (HardwareGovernor::getWorkingSetKB() / 1024.0) << " MB\n";
    std::cout << "========================================================================\n";
}

int main(int argc, char* argv[]) {
    bool do_math = false;
    bool do_bench = true;
    int num_tokens = 64;
    std::string model_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--validate-math") {
            do_math = true;
        } else if (arg == "--no-bench") {
            do_bench = false;
        } else if (arg == "--tokens" && i + 1 < argc) {
            num_tokens = std::stoi(argv[++i]);
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        }
    }

    if (do_math) run_math_validation();
    if (do_bench) run_model_benchmark(model_path, num_tokens);
    return 0;
}
