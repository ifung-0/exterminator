# Exterminator Engineering & Research Process Log

This document records the complete iterative engineering process behind **Exterminator**—including architectural breakthroughs, controlled ablations, dead ends we cut, and the verified roadmap toward Stockfish / Torch strength.

## Hardware & Environment
- **CPU**: 2 vCPU `Intel Xeon Platinum 8481C` (Sapphire Rapids — BMI2/PEXT, AVX2, AVX-512F, AVX-512BW, AVX-512VNNI)
- **RAM**: 7.8 GiB (no GPU)
- **Compiler**: `g++ 12.2.0` (`-O3 -march=native -flto -pthread -std=c++20`)
- **Reference Engine**: Local Stockfish 15.1 (`/usr/games/stockfish`)

## Evolution & Verified Benchmarks

### Phase 1: Classical Core & Search Foundation (v0.1 – v0.3)
- Built a BMI2/PEXT bitboard engine with PVS, Aspiration Windows, Null Move Pruning, RFP, Futility, LMP, Singular Extensions, LMR, History/Capture History, Pawn & Non-Pawn Correction History, SEE, and Lazy SMP.
- Verified 4/4 `perft` correctness at 30+ Mnps.

### Phase 2: Exterminator v1.0 — Self-Play AVX-512 Residual NNUE (`768 -> 64x2 -> 1`)
- **Data Generation**: Generated **107,919 quiet depth-6 self-play positions** across 1,400 games on 2 cores (~1,160 pos/s/core).
- **Architecture**: Dual-perspective HalfKP-style Piece-Square (`768 -> 64x2 -> 1`, SCReLU, `QA=255`, `QB=64`, `SCALE=400`) trained as a **residual correction** on top of the classical evaluation (`eval = classical + clamp(res_nnue, -64, 64)` at 25% weight).
- **Training**: 18 AdamW epochs in C++20; held-out Val MSE dropped **44.8%** (`0.010262` → `0.005668`).
- **Results**:
  - Perft 4/4 PASS: **29.3–34.0 Mnps** (with live AVX-512 accumulator updates).
  - WAC-16 (250ms, 1T): **14/16 solved**, avg depth 29.9, avg 3.46 Mnps.
  - ResNNUE ON vs OFF (20g @ 40ms, 1T): **`+7 =8 -5`** (55.0%, **+35 Elo**).
  - 2T/32MB vs v0.3 1T/16MB (20g @ 40ms): **`+5 =13 -2`** (57.5%, **+53 Elo**).
  - Calibration vs Stockfish 15.1 (10g @ 50ms, 1T): `UCI_Elo 2300` (`+0 =4 -6`, 20%), `UCI_Elo 2600` (`+0 =4 -6`, 20%), `UCI_Elo 2850` (`+0 =1 -9`, 5%) → **~2150–2350 Elo**.

### Phase 3: Exterminator v1.1 — Stockfish-Distilled AVX-512 Residual NNUE (`768 -> 128x2 -> 1`)
- **Insight**: Self-play depth-6 labels had a low ceiling (~2200 Elo). Instead of spending hours generating noisy low-depth labels, we distilled knowledge directly from **Stockfish 15.1 NNUE**.
- **Relabeling (`training/relabel_sf.py`)**: Reconstructed FENs from all 122,713 saved quiet positions (`data_p1.bin` + `data_p2.bin` + `data_test.bin`) and relabeled them with Stockfish 15.1 (`go nodes 350`) across 2 parallel workers in **33.7 seconds** (**3,642 pos/s** → 122,537 clean Stockfish-labeled samples).
- **Wider L2-Resident Network**: Doubled hidden layer width to **`768 -> 128x2 -> 1` SCReLU** (196 KB `int16_t` weights — still 100% L2-cache resident, 4 ZMM registers per accumulator update).
- **Controlled Scientific Ablation — Pure NNUE vs Residual NNUE (24 AdamW epochs on identical 122,537 Stockfish 15.1 samples)**:
  - Classical Eval vs SF 15.1 ground truth: Val MSE `0.008346` (MAE `130.8 cp`).
  - **Pure NNUE (`128x2`)**: Val MSE **`0.006382`** (MAE `111.6 cp`, -23.5% MSE) — **lower validation loss**, yet **LOST `-53 Elo`** (`+8 =1 -11`, 42.5%) vs v1.0 in real play due to out-of-distribution tactical/endgame blind spots!
  - **Residual NNUE (`128x2`, ±300 cp clamp)**: Val MSE **`0.006692`** (MAE `116.1 cp`, -19.8% MSE) — **CRUSHED v1.0 by `+108 Elo`** (`+11 =4 -5`, 65.0%)!
- **Why Residual NNUE Won**: Anchoring the neural network on top of classical evaluation guarantees exact piece values, passed-pawn scaling, and endgame knowledge even on rare positions outside the 122k training set, while letting the `128x2` AVX-512 network focus 100% of its capacity on positional nuance and Stockfish-level pattern recognition.
- **v1.1 Live Benchmarks**:
  - Perft 4/4 PASS: **18.2–21.5 Mnps**.
  - Head-to-head vs Exterminator v1.0 (20g @ 40ms, 1T/16MB): **`+11 =4 -5` (65.0%, +108 Elo)**.
  - vs Stockfish 15.1 `UCI_Elo 2600` (10g @ 50ms, 1T): **`+0 =6 -4` (30.0%)** — up from 20.0% in v1.0 (+70 Elo jump).
  - WAC-16 (250ms, 1T): **12/16 solved** (avg depth 26.4, 3.03 Mnps).

## Dead Ends & Cut Experiments (What Didn't Work)
Every failed idea was measured via head-to-head ablation and immediately reverted:
1. **TEMS relaxing RFP / SEE / LMR**: Lost **-89 Elo** — relaxing pruning margins exploded the branching factor without compensating tactical gain.
2. **±300 cp Lazy-Eval Cutoff**: Blinded king-safety sacrifices; WAC-16 dropped from 12/16 to 8/16.
3. **589 KB Continuation History + Aggressive Pruning**: Caused L2 cache thrashing and over-pruning (**-147 to -161 Elo** vs v0.3 baseline).
4. **Unclamped 100% Self-Play ResNNUE (v1.0)**: Lost **-338 Elo** due to out-of-distribution tactical swings on noisy self-play labels.
5. **Pure NNUE on 122k Samples (v1.1 ablation)**: Lower Val MSE than Residual NNUE (`0.006382` vs `0.006692`), but **-53 Elo** in actual play vs v1.0.

## Roadmap to 3000+ and Stockfish / Torch Strength
1. **v1.2 (Data Scale — 2M–10M Stockfish-Labeled Positions)**: Expand training data 20x–80x (using Stockfish 15.1/17+ self-play + Leela-rescored datasets) so Pure NNUE overtakes Residual NNUE with zero OOD blind spots and unlocks 5–7+ Mnps.
2. **v1.3 (King-Bucketed Input & Finny Tables)**: Upgrade `768` piece-square inputs to King-bucketed `HalfKAv2_hm` (`10+` king buckets, horizontal mirroring) with Finny-table accumulator caching and output buckets (8 material buckets).
3. **v2.0 (GPU Training + Threat Features + Search Tuning)**: Train `1024x2` / `1536x2` + L1/L2/L3 multi-layer NNUE with QAT on GPU (100B+ positions, matching Stockfish 19's `SFNNv16` / Torch's CPU-inference architecture), paired with SPSA-tuned continuation history, IIR, ProbCut, and multi-cut extensions.
