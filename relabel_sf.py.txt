#!/usr/bin/env python3
"""
Relabel Exterminator TrainSample binary datasets using Stockfish 15.1 NNUE search/eval.
Writes a new binary dataset with identical 72-byte TrainSample layout where search_eval
holds the Stockfish 15.1 White-POV centipawn evaluation.
"""
import multiprocessing as mp
import os
import re
import struct
import subprocess
import sys
import time

SAMPLE_FMT = "<BBhhBB32H"
SAMPLE_SIZE = struct.calcsize(SAMPLE_FMT)
assert SAMPLE_SIZE == 72

PIECE_CHARS = "PNBRQKpnbrqk"
SCORE_RE = re.compile(r"score (cp|mate) (-?\d+)")


def sample_to_fen(side: int, n_pieces: int, pcs) -> str:
    board = [None] * 64
    for i in range(n_pieces):
        v = pcs[i]
        pc = v >> 6
        sq = v & 63
        if 0 <= pc < 12 and 0 <= sq < 64:
            board[sq] = PIECE_CHARS[pc]
    rows = []
    for r in range(7, -1, -1):
        empty = 0
        row = []
        base = r * 8
        for f in range(8):
            c = board[base + f]
            if c is None:
                empty += 1
            else:
                if empty:
                    row.append(str(empty))
                    empty = 0
                row.append(c)
        if empty:
            row.append(str(empty))
        rows.append("".join(row))
    stm = "w" if side == 0 else "b"
    return "/".join(rows) + f" {stm} - - 0 1"


def worker(args):
    worker_id, raw_chunk, nodes = args
    proc = subprocess.Popen(
        ["/usr/games/stockfish"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    proc.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 32\nisready\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line or line.strip() == "readyok":
            break

    n = len(raw_chunk) // SAMPLE_SIZE
    out = bytearray()
    kept = 0
    skipped = 0
    t0 = time.time()

    # Batch commands in small pipelines to minimize IPC overhead while staying synchronized
    BATCH = 64
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        metas = []
        cmds = []
        for idx in range(start, end):
            off = idx * SAMPLE_SIZE
            unpacked = struct.unpack_from(SAMPLE_FMT, raw_chunk, off)
            side, result, base_eval, old_eval, n_pieces, pad = unpacked[:6]
            pcs = unpacked[6:]
            fen = sample_to_fen(side, n_pieces, pcs)
            metas.append((side, result, base_eval, n_pieces, pad, pcs))
            cmds.append(f"position fen {fen}\ngo nodes {nodes}\n")
        proc.stdin.write("".join(cmds))
        proc.stdin.flush()

        for side, result, base_eval, n_pieces, pad, pcs in metas:
            last_score = None
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                if line.startswith("info "):
                    m = SCORE_RE.search(line)
                    if m:
                        kind, val = m.group(1), int(m.group(2))
                        if kind == "cp":
                            last_score = val
                        else:
                            last_score = 3000 if val > 0 else -3000
                elif line.startswith("bestmove"):
                    break
            if last_score is None:
                skipped += 1
                continue
            # Stockfish reports score from side-to-move POV; convert to White POV
            wpov = last_score if side == 0 else -last_score
            # Filter out extreme mate/decided tactical outliers (> 2500 cp)
            if abs(wpov) > 2500:
                skipped += 1
                continue
            wpov = max(-2500, min(2500, wpov))
            out.extend(struct.pack(SAMPLE_FMT, side, result, base_eval, wpov, n_pieces, pad, *pcs))
            kept += 1

        if worker_id == 0 and ((end % 8192) < BATCH or end == n):
            dt = time.time() - t0
            rate = end / max(dt, 1e-6)
            print(f"[w0] {end}/{n} ({100.0*end/n:.1f}%) | {rate:.0f} pos/s | kept={kept} skip={skipped}", flush=True)

    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait()
    return bytes(out), kept, skipped


def main():
    in_files = sys.argv[1:-2]
    out_file = sys.argv[-2]
    nodes = int(sys.argv[-1])

    all_raw = bytearray()
    for f in in_files:
        if os.path.exists(f):
            with open(f, "rb") as fp:
                data = fp.read()
            all_raw.extend(data)
            print(f"Loaded {f}: {len(data)//SAMPLE_SIZE} samples")

    total = len(all_raw) // SAMPLE_SIZE
    print(f"Total input samples: {total} | Relabeling with Stockfish 15.1 @ {nodes} nodes across 2 workers...")
    t0 = time.time()

    mid = (total // 2) * SAMPLE_SIZE
    chunks = [
        (0, bytes(all_raw[:mid]), nodes),
        (1, bytes(all_raw[mid:]), nodes),
    ]
    with mp.Pool(2) as pool:
        results = pool.map(worker, chunks)

    total_kept = sum(r[1] for r in results)
    total_skip = sum(r[2] for r in results)
    with open(out_file, "wb") as fp:
        for buf, _, _ in results:
            fp.write(buf)

    dt = time.time() - t0
    print(f"Done in {dt:.1f}s ({total/dt:.0f} pos/s): wrote {total_kept} samples to {out_file} (skipped {total_skip})")


if __name__ == "__main__":
    main()
