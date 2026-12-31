# Exterminator Chess Engine

A high-speed, standalone C++20 UCI chess engine featuring **AVX-512 Dual-Perspective Stockfish-Distilled Residual NNUE**, BMI2/PEXT bitboards, Lazy SMP multi-threading, and modern alpha-beta pruning.

## Highlights (v1.1)

- **AVX-512 Stockfish-Distilled Residual NNUE (`768 -> 128x2 -> 1`, SCReLU)**: Quantized `int16_t` weights (`QA=255`, `QB=64`, `SCALE=400`) distilled from 122,537 quiet self-play positions relabeled with Stockfish 15.1 NNUE (`350` nodes/pos). Fits 100% inside L2 cache (~196 KB) and updates incrementally in 4 ZMM registers per move.
- **Search Architecture**: PVS, Aspiration Windows, Null Move Pruning, Reverse Futility Pruning, Futility Pruning, Late Move Pruning, Singular Extensions, Check Extensions, LMR, History / Capture History, Pawn & Non-Pawn Correction History, SEE, and Lazy SMP (`Threads` + `Hash` UCI options).
- **Single-File Build**: Zero external dependencies—weights are embedded directly inside `src/exterminator_v1.1.cpp`.

## Verified Benchmarks

Tested on 2 vCPU `Intel Xeon Platinum 8481C` (Sapphire Rapids, AVX-512BW + BMI2/PEXT), `g++ 12.2.0 -O3 -march=native -flto -pthread -std=c++20`:

| Match / Suite | Result | Notes |
| --- | --- | --- |
| **Perft (4/4 positions)** | **PASS (100%)** | 18.2–21.5 Mnps with live `128x2` AVX-512 accumulator updates |
| **v1.1 vs v1.0** (20g @ 40ms, 1T/16MB) | **+11 =4 -5 (65.0%)** | **+108 Elo** over Exterminator v1.0 |
| **v1.1-Pure vs v1.0** (ablation, 20g @ 40ms) | +8 =1 -11 (42.5%) | -53 Elo (proved Residual NNUE dominates Pure NNUE at ~122k samples) |
| **v1.1 vs Stockfish 15.1 `UCI_Elo 2600`** (10g @ 50ms, 1T) | **+0 =6 -4 (30.0%)** | Up from `+0 =4 -6` (20.0%) in v1.0 (+70 Elo jump vs SF 2600) |
| **v1.1 vs Stockfish 15.1 `UCI_Elo 2300`** (10g @ 50ms, 1T) | +0 =3 -7 (15.0%) | High-variance 10-game short-TC calibration |
| **WAC-16 Tactical Suite** (250ms, 1T) | **12/16 solved** | Avg depth 26.4, avg 3.03 Mnps |

## Build & Run

```bash
make
./exterminator
```

Or compile directly:

```bash
g++ -O3 -march=native -flto -pthread -std=c++20 src/exterminator_v1.1.cpp -o exterminator
```

Run built-in perft verification:

```bash
./exterminator perft_test
```

## UCI Options

- `Hash` (1–1024 MB, default `16`)
- `Threads` (1–64, default `1`)
- `UseResNNUE` (`true`/`false`, default `true`)
- `ResNNUEWeight` (`0`–`100`, default `100`)

## Repository Layout

- `src/exterminator_v1.1.cpp` — Current standalone v1.1 engine (Stockfish-distilled `768 -> 128x2 -> 1` AVX-512 Residual NNUE)
- `src/exterminator_v1.0.cpp` — Previous standalone v1.0 engine (self-play `768 -> 64x2 -> 1` AVX-512 Residual NNUE)
- `training/relabel_sf.py` — Multi-process Stockfish 15.1 dataset relabeler (~3,640 pos/s on 2 cores)
- `training/train_nnue_v11.cpp` — C++20 AdamW trainer supporting `--pure` and `--res` SCReLU NNUE modes
- `PROCESS.md` — Complete research log, ablation results, dead ends, and roadmap toward 3650+ Elo
