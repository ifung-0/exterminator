// train_nnue_v11.cpp - Fast C++20 AdamW Trainer for Exterminator v1.1 (768 -> 128x2 -> 1 SCReLU)
// Supports both Pure Stockfish-Distilled NNUE (--pure) and Residual Stockfish-Distilled NNUE (--res)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using U64 = uint64_t;
using U16 = uint16_t;
using U8 = uint8_t;

struct TrainSample {
    U8 side;
    U8 result;
    int16_t base_eval;
    int16_t search_eval; // Stockfish 15.1 White-POV centipawns
    U8 n_pieces;
    U8 pad;
    U16 pcs[32];
};

constexpr int IN_DIM = 768;
constexpr int HID = 128;
constexpr float SCALE = 400.0f;
constexpr int QA = 255;
constexpr int QB = 64;

inline float sigmoid(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "Usage: train_nnue_v11 <--pure|--res> <out_header.h> <data1.bin> [data2.bin ...]\n";
        return 1;
    }
    bool is_pure = (std::string(argv[1]) == "--pure");
    std::string out_header = argv[2];
    std::vector<TrainSample> data;
    for (int i = 3; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        if (!f) { std::cerr << "Cannot open " << argv[i] << "\n"; continue; }
        f.seekg(0, std::ios::end);
        size_t sz = f.tellg();
        f.seekg(0, std::ios::beg);
        size_t n = sz / sizeof(TrainSample);
        size_t old = data.size();
        data.resize(old + n);
        f.read(reinterpret_cast<char*>(data.data() + old), n * sizeof(TrainSample));
    }
    std::cout << "Mode: " << (is_pure ? "PURE NNUE (768->128x2->1)" : "RESIDUAL NNUE (768->128x2->1)")
              << " | Loaded " << data.size() << " Stockfish 15.1 labeled positions.\n";
    if (data.size() < 1000) return 1;

    std::mt19937 rng(2026);
    std::shuffle(data.begin(), data.end(), rng);
    size_t val_n = data.size() / 10;
    size_t train_n = data.size() - val_n;

    std::vector<float> W1(IN_DIM * HID, 0.0f), B1(HID, 0.0f);
    std::vector<float> W2(2 * HID, 0.0f);
    float B2 = 0.0f;

    std::normal_distribution<float> nd1(0.0f, 0.07f);
    std::normal_distribution<float> nd2(0.0f, is_pure ? 0.04f : 0.008f);
    for (auto &v : W1) v = nd1(rng);
    for (auto &v : W2) v = nd2(rng);

    std::vector<float> mW1(IN_DIM * HID, 0.0f), vW1(IN_DIM * HID, 0.0f);
    std::vector<float> mB1(HID, 0.0f), vB1(HID, 0.0f);
    std::vector<float> mW2(2 * HID, 0.0f), vW2(2 * HID, 0.0f);
    float mB2 = 0.0f, vB2 = 0.0f;

    std::vector<float> gW1(IN_DIM * HID, 0.0f), gB1(HID, 0.0f), gW2(2 * HID, 0.0f);
    std::vector<int> touched;
    std::vector<uint8_t> is_touched(IN_DIM, 0);

    auto eval_loss = [&](size_t start, size_t end, double &base_mse_out, double &mae_cp_out) {
        double mse = 0.0, bmse = 0.0, mae_cp = 0.0;
        float acc_w[HID], acc_b[HID];
        for (size_t i = start; i < end; ++i) {
            const auto &s = data[i];
            std::copy(B1.begin(), B1.end(), acc_w);
            std::copy(B1.begin(), B1.end(), acc_b);
            for (int k = 0; k < s.n_pieces; ++k) {
                int p = s.pcs[k] >> 6;
                int sq = s.pcs[k] & 63;
                int fw = p * 64 + sq;
                int fp = (p < 6) ? (p + 6) : (p - 6);
                int fb = fp * 64 + (sq ^ 56);
                const float *rw = &W1[fw * HID];
                const float *rb = &W1[fb * HID];
                for (int h = 0; h < HID; ++h) { acc_w[h] += rw[h]; acc_b[h] += rb[h]; }
            }
            const float *us = (s.side == 0) ? acc_w : acc_b;
            const float *th = (s.side == 0) ? acc_b : acc_w;
            float out = B2;
            for (int h = 0; h < HID; ++h) {
                float u = std::clamp(us[h], 0.0f, 1.0f);
                float t = std::clamp(th[h], 0.0f, 1.0f);
                out += (u * u) * W2[h] + (t * t) * W2[HID + h];
            }
            float nn_cp = out * SCALE;
            float tot_w = is_pure ? (s.side == 0 ? nn_cp : -nn_cp)
                                  : (static_cast<float>(s.base_eval) + (s.side == 0 ? nn_cp : -nn_cp));
            float pred = sigmoid(tot_w / SCALE);
            float bpred = sigmoid(static_cast<float>(s.base_eval) / SCALE);
            float targ = sigmoid(static_cast<float>(s.search_eval) / SCALE);
            double d = pred - targ;
            double bd = bpred - targ;
            mse += d * d;
            bmse += bd * bd;
            mae_cp += std::abs(tot_w - static_cast<float>(s.search_eval));
        }
        double inv = 1.0 / (end - start);
        base_mse_out = bmse * inv;
        mae_cp_out = mae_cp * inv;
        return mse * inv;
    };

    double base_val_mse = 0.0, init_mae = 0.0;
    double init_val_mse = eval_loss(train_n, data.size(), base_val_mse, init_mae);
    std::cout << std::fixed << std::setprecision(6)
              << "Classical vs SF15.1 Val MSE: " << base_val_mse
              << " | Init NNUE Val MSE: " << init_val_mse
              << " (MAE: " << std::setprecision(1) << init_mae << " cp)\n";

    constexpr int EPOCHS = 24;
    constexpr int BATCH = 256;
    const float LR0 = is_pure ? 0.005f : 0.0035f;
    constexpr float WD = 1.5e-4f;
    constexpr float BETA1 = 0.9f, BETA2 = 0.999f, EPS = 1e-8f;
    int step = 0;

    std::vector<size_t> order(train_n);
    for (size_t i = 0; i < train_n; ++i) order[i] = i;

    float acc_w[HID], acc_b[HID], d_us[HID], d_th[HID];
    double best_mse = 1e9;
    std::vector<float> bestW1 = W1, bestB1 = B1, bestW2 = W2;
    float bestB2 = B2;

    for (int ep = 1; ep <= EPOCHS; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        float lr = LR0 * (0.5f * (1.0f + std::cos(3.14159265f * (ep - 1) / EPOCHS)));
        lr = std::max(lr, 0.0002f);

        for (size_t bi = 0; bi < train_n; bi += BATCH) {
            size_t bend = std::min(bi + BATCH, train_n);
            float inv_b = 1.0f / static_cast<float>(bend - bi);
            touched.clear();
            std::fill(gB1.begin(), gB1.end(), 0.0f);
            std::fill(gW2.begin(), gW2.end(), 0.0f);
            float gB2 = 0.0f;

            for (size_t idx = bi; idx < bend; ++idx) {
                const auto &s = data[order[idx]];
                std::copy(B1.begin(), B1.end(), acc_w);
                std::copy(B1.begin(), B1.end(), acc_b);
                int fws[32], fbs[32];
                for (int k = 0; k < s.n_pieces; ++k) {
                    int p = s.pcs[k] >> 6;
                    int sq = s.pcs[k] & 63;
                    int fw = p * 64 + sq;
                    int fp = (p < 6) ? (p + 6) : (p - 6);
                    int fb = fp * 64 + (sq ^ 56);
                    fws[k] = fw; fbs[k] = fb;
                    const float *rw = &W1[fw * HID];
                    const float *rb = &W1[fb * HID];
                    for (int h = 0; h < HID; ++h) { acc_w[h] += rw[h]; acc_b[h] += rb[h]; }
                }
                const float *us = (s.side == 0) ? acc_w : acc_b;
                const float *th = (s.side == 0) ? acc_b : acc_w;
                float out = B2;
                for (int h = 0; h < HID; ++h) {
                    float u = std::clamp(us[h], 0.0f, 1.0f);
                    float t = std::clamp(th[h], 0.0f, 1.0f);
                    out += (u * u) * W2[h] + (t * t) * W2[HID + h];
                }
                float nn_cp = out * SCALE;
                float sign = (s.side == 0) ? 1.0f : -1.0f;
                float tot_w = is_pure ? (sign * nn_cp)
                                      : (static_cast<float>(s.base_eval) + sign * nn_cp);
                float pred = sigmoid(tot_w / SCALE);
                float targ = sigmoid(static_cast<float>(s.search_eval) / SCALE);

                float d_out = 2.0f * (pred - targ) * pred * (1.0f - pred) * sign * inv_b;
                gB2 += d_out;
                for (int h = 0; h < HID; ++h) {
                    float u = std::clamp(us[h], 0.0f, 1.0f);
                    float t = std::clamp(th[h], 0.0f, 1.0f);
                    gW2[h] += d_out * (u * u);
                    gW2[HID + h] += d_out * (t * t);
                    d_us[h] = (us[h] > 0.0f && us[h] < 1.0f) ? (d_out * W2[h] * 2.0f * u) : 0.0f;
                    d_th[h] = (th[h] > 0.0f && th[h] < 1.0f) ? (d_out * W2[HID + h] * 2.0f * t) : 0.0f;
                }
                const float *dw = (s.side == 0) ? d_us : d_th;
                const float *db = (s.side == 0) ? d_th : d_us;
                for (int h = 0; h < HID; ++h) gB1[h] += dw[h] + db[h];
                for (int k = 0; k < s.n_pieces; ++k) {
                    int fw = fws[k], fb = fbs[k];
                    if (!is_touched[fw]) { is_touched[fw] = 1; touched.push_back(fw); }
                    if (!is_touched[fb]) { is_touched[fb] = 1; touched.push_back(fb); }
                    float *gw = &gW1[fw * HID];
                    float *gb = &gW1[fb * HID];
                    for (int h = 0; h < HID; ++h) { gw[h] += dw[h]; gb[h] += db[h]; }
                }
            }

            ++step;
            float bc1 = 1.0f - std::pow(BETA1, step);
            float bc2 = 1.0f - std::pow(BETA2, step);
            auto adam = [&](float &p, float &m, float &v, float g, float wd) {
                g += wd * p;
                m = BETA1 * m + (1.0f - BETA1) * g;
                v = BETA2 * v + (1.0f - BETA2) * g * g;
                float mh = m / bc1, vh = v / bc2;
                p -= lr * mh / (std::sqrt(vh) + EPS);
            };
            adam(B2, mB2, vB2, gB2, 0.0f);
            for (int h = 0; h < 2 * HID; ++h) {
                adam(W2[h], mW2[h], vW2[h], gW2[h], WD);
                W2[h] = std::clamp(W2[h], -1.95f, 1.95f);
            }
            for (int h = 0; h < HID; ++h) adam(B1[h], mB1[h], vB1[h], gB1[h], 0.0f);
            for (int f : touched) {
                is_touched[f] = 0;
                float *pw = &W1[f * HID], *pm = &mW1[f * HID], *pv = &vW1[f * HID], *pg = &gW1[f * HID];
                for (int h = 0; h < HID; ++h) {
                    adam(pw[h], pm[h], pv[h], pg[h], WD);
                    pw[h] = std::clamp(pw[h], -1.95f, 1.95f);
                    pg[h] = 0.0f;
                }
            }
        }

        double b_mse = 0.0, v_mae = 0.0;
        double v_mse = eval_loss(train_n, data.size(), b_mse, v_mae);
        if (v_mse < best_mse) {
            best_mse = v_mse;
            bestW1 = W1; bestB1 = B1; bestW2 = W2; bestB2 = B2;
        }
        if (ep == 1 || ep % 4 == 0 || ep == EPOCHS) {
            std::cout << "Epoch " << std::setw(2) << ep << "/" << EPOCHS
                      << " | Val MSE: " << std::setprecision(6) << v_mse
                      << " (vs Classical: " << b_mse
                      << ", MAE: " << std::setprecision(1) << v_mae << " cp)\n";
        }
    }

    // Export best checkpoint quantized int16 header
    std::ofstream oh(out_header);
    oh << "// Auto-generated Quantized AVX-512 NNUE Weights (768 -> " << HID << "x2 -> 1, SCReLU)\n";
    oh << "// Mode: " << (is_pure ? "PURE Stockfish-Distilled NNUE" : "RESIDUAL Stockfish-Distilled NNUE") << "\n";
    oh << "#pragma once\n#include <cstdint>\n\n";
    oh << "constexpr int NNUE_HID = " << HID << ";\n";
    oh << "constexpr int NNUE_QA = " << QA << ";\n";
    oh << "constexpr int NNUE_QB = " << QB << ";\n";
    oh << "constexpr int NNUE_SCALE = " << static_cast<int>(SCALE) << ";\n\n";

    auto q16 = [](float v, int q) -> int16_t {
        int iv = static_cast<int>(std::llround(v * q));
        return static_cast<int16_t>(std::clamp(iv, -32000, 32000));
    };
    auto q32 = [](float v, int q) -> int32_t {
        return static_cast<int32_t>(std::llround(v * q));
    };

    oh << "alignas(64) constexpr int16_t RES_B1[NNUE_HID] = {";
    for (int h = 0; h < HID; ++h) oh << (h ? "," : "") << q16(bestB1[h], QA);
    oh << "};\n\n";

    oh << "alignas(64) constexpr int16_t RES_W2[2 * NNUE_HID] = {";
    for (int h = 0; h < 2 * HID; ++h) oh << (h ? "," : "") << q16(bestW2[h], QB);
    oh << "};\n\n";

    oh << "constexpr int32_t RES_B2 = " << q32(bestB2, QA * QB) << ";\n\n";

    oh << "alignas(64) constexpr int16_t RES_W1[768][NNUE_HID] = {\n";
    for (int f = 0; f < IN_DIM; ++f) {
        oh << "{";
        for (int h = 0; h < HID; ++h) oh << (h ? "," : "") << q16(bestW1[f * HID + h], QA);
        oh << "}" << (f + 1 < IN_DIM ? ",\n" : "\n");
    }
    oh << "};\n";
    oh.close();
    std::cout << "Best Val MSE: " << std::setprecision(6) << best_mse << " | Exported to " << out_header << "\n";
    return 0;
}
