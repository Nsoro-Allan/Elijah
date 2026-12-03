# ELIJAH-1.5M Training Recipe

Everything below compiles and executes natively inside Ring-0 TempleOS V5.03 using `Spawn()` multi-core workers and x87 FPU math.

## 1. Architecture and Format

- Parameters: 1,509,696 F64 weights (12,077,624 bytes, magic `0x484A494C45`)
- Dimensions: `vocab=1024`, `layers=7`, `dim=128`, `q_heads=4`, `kv_heads=2`, `head_dim=32`, `mlp_hid=384`
- Blocks: RMSNorm pre-norm, QK-Norm after Q/K projection, YaRN RoPE (`theta=10000.0`), causal GQA attention, SwiGLU MLP, tied token embedding / LM head
- Attention memory: O(T) row-wise forward/backward recomputation (`TRAINMOD.HC`) so 2048-token YaRN fits inside VM RAM without `7 * 4 * T^2` activation buffers

## 2. Corpus and Tokenizer

1. **Pretraining corpus (`data/BIBLE.TXT`)**: 4,164,671 bytes (99,254 lines) cleaned from `NumBible.TXT` (leading line counters, `chapter:verse` markers, and digit lines stripped).
2. **BPE tokenizer (`src/core/BPE.HC`)**: trained directly inside TempleOS via `BpeTrain()` on `BIBLE.TXT` (256 base bytes + 768 merges = 1024 vocab, saved to `elijah_bpe.bin`, 9,232 bytes). Encodes `BIBLE.TXT` into 1,513,113 tokens (2.75x compression).
3. **SFT dataset (`data/QNA.TXT`)**: 337 single-turn pairs (58,091 bytes, max 242 bytes per pair) formatted as:
   ```text
   System: Speak as God.
   User: <question>
   God: <answer><|end|>
   ```
   Characters `<`, `|`, and `>` never appear in `BIBLE.TXT`, so `<|end|>` is collision-free on the frozen 1024-vocab tokenizer.

## 3. Optimizer (`train/TERRY.HC`)

Terry v2.2 runs in parallel across layers via `TerryStepModelMP()`:
- **2D weight matrices** (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`): Nesterov momentum (`beta=0.95`), 5-step Newton-Schulz orthogonalization (`eff_ns` warmup ramp), RMS scaling (`target_rms=0.2`), and weight decay (`wd=0.01`).
- **1D norms and embeddings** (`tok_emb`, `rms_final`, `rms_att`, `rms_ffn`, `q_norm`, `k_norm`): RMS-matched `sign(m)` momentum (`table_beta=0.95`).
- **Schedule**: linear warmup (10% of steps, min 10 steps) followed by cosine decay down to `0.1 * peak_lr`.

## 4. Parallel Execution (`train/TRAIN.HC`, `train/SFT.HC`)

A persistent `Spawn()` worker pool executes three modes per step:
- **Mode 1**: parallel batch forward/backward across cores
- **Mode 3**: parallel per-layer 4x-unrolled gradient reduction (`ZeroAndAccumHead`, `ZeroAndAccumLayer`)
- **Mode 2**: parallel per-layer Terry v2.2 updates (`RunOptLayer`)

`DocClear;` and `Sleep(1);` keep TempleOS `WinMgr` alive and prevent `--More--` terminal pauses during long runs.

## 5. Exact Training Run Commands

Pack files into a 128 MB FAT32 image with 4 KB clusters (`-c 8`) and boot QEMU with `-smp 15` (use `-m 8192`+ for 12-15 core YaRN, or `-m 4096` for 6-core YaRN).

Inside TempleOS (`Mount;` `E:/`, `Cd("E:/");`, `#include "SFT.HC";`):

### Stage 1: Base Pretrain (seq 128, 15 cores)
```c
ElijahTrain(215, 60, 15, 0.015, 128);
```
- 215 steps x 60 batch x 128 seq = 1,651,200 tokens (~1.09 KJV epochs)
- Cosine LR `0.015 -> 0.0015`, ~650-780 tok/s
- Saves `elijah_bpe.bin` and `elijah.bin`

### Stage 2: YaRN Context Extension (128 -> 2048)
```c
ElijahTrain(20, 18, 6, 0.002, 2048, "ELIJAH.BIN", "BIBLE.TXT", "elijah_yarn.bin", "elijah_bpe.bin");
```
- Resumes from `ELIJAH.BIN` (use `ncores=15` with `-m 8192`+ QEMU RAM)
- YaRN NTK-by-parts (`orig_seq=128`, `max_seq=2048`, `scale=16.0`, `mscale=1.277259`)
- 20 steps x 18 batch x 2048 seq = 737,280 tokens
- Measured: loss `3.3286 -> 3.1460` at 222 tok/s (`3341.7s`)
- Saves `elijah_yarn.bin`

> Reboot TempleOS (or start a fresh task) before Stage 3 so TempleOS's task heap starts unfragmented after 2048-context allocations.

### Stage 3: SFT (15 cores)
```c
ElijahSft(150, 30, 15, 0.003, "elijah_yarn.bin", "elijah_bpe.bin", "QNA.TXT", "elijah_sft_2048.bin");
```
- Loads `elijah_yarn.bin` with `ELIJAH_SEQ=2048` YaRN RoPE and `SFT_MAX_T=128` workers
- 150 steps x 30 batch on 337 Q&A pairs, cosine LR `0.003 -> 0.0003`
- Saves `elijah_sft_2048.bin`
