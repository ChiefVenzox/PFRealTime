# Next Sustained Conversational Training Protocol & Unified Scaling Roadmap

**Verified CLI Binaries:** `.build/release/pfcli train-sustained`, `.build/release/pfcli chat`  
**Hardware Target:** MacBook Pro M5 (`24 GiB` unified memory; measured `282 MB` RSS / `2.41 GiB` peak Metal pool)

---

## 1. Verified Manual Conversational Consolidation Protocol (`4h–8h` Developer Run, Section 24)

Every command below has been compiled and execution-verified on physical Apple Silicon M5 hardware without launching unattended multi-hour runs automatically.

### 1.1 Recommended 6-Hour Knowledge-Preserving Conversational Consolidation (Starting from `Step 176,382`)
Starts from the strongest general checkpoint (`Checkpoints/phase26_production_10m/latest`, `Step 176,382`, `2.115` BPB) using `40%` complete-turn bilingual dialogue supervision + `60%` general replay at `[4 × 384]` and gentle `lr = 4e-5 → 6e-6` with backbone anchor regularization (`λ = 0.03`):

```bash
swift build -c release

.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --dialogue-corpus-dir Datasets/dialogue_phase27 \
  --initial-checkpoint Checkpoints/phase26_production_10m/latest \
  --checkpoint-dir Checkpoints/phase27_manual_sustained_10m \
  --dialogue-ratio 0.40 \
  --replay-ratio 0.60 \
  --validation-mode combined \
  --anchor-lambda 0.03 \
  --batch-size 4 \
  --chunk-size 384 \
  --learning-rate 4e-5 \
  --min-lr 6e-6 \
  --warmup-steps 250 \
  --validation-every-steps 250 \
  --checkpoint-every-steps 500 \
  --duration-hours 6.0
```

### 1.2 Safe Interruption (`Ctrl+C` / `SIGTERM`) & Exact Cold Resumption
Pressing `Ctrl+C` finishes the active Metal GPU batch and writes `Checkpoints/phase27_manual_sustained_10m/graceful_shutdown` atomically. Resume identically with:

```bash
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --dialogue-corpus-dir Datasets/dialogue_phase27 \
  --checkpoint-dir Checkpoints/phase27_manual_sustained_10m \
  --dialogue-ratio 0.40 \
  --replay-ratio 0.60 \
  --validation-mode combined \
  --anchor-lambda 0.03 \
  --batch-size 4 \
  --chunk-size 384 \
  --learning-rate 4e-5 \
  --min-lr 6e-6 \
  --resume \
  --duration-hours 4.0
```

### 1.3 Verified Interactive & Single-Turn Inference Commands (`pfcli chat`)

```bash
# 1. Isolated single-turn Q&A mode (resets recurrent state cleanly before each question — recommended for independent questions)
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_dialogue_consolidation/best_combined_validation \
  --mode qa \
  --reset-each-turn \
  --language tr \
  --temperature 0.55 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 192

# 2. Persistent multi-turn dialogue mode (advances <EOS=257> and <SYSTEM_CONTEXT=263> across turns)
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_dialogue_consolidation/best_combined_validation \
  --mode dialogue \
  --language auto \
  --temperature 0.60 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 192

# 3. Inspect exact learned responses on the 160-example learnability checkpoint
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_supervised_learnability/latest \
  --mode qa \
  --reset-each-turn \
  --language en \
  --temperature 0.0 \
  --max-bytes 128 \
  --prompt "Hello, how are you?"

# 4. Test the experimental Delta-Rule 10M relational memory checkpoint on delayed key-value retrieval
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_delta_memory_experimental/latest \
  --mode qa \
  --reset-each-turn \
  --language en \
  --temperature 0.0 \
  --max-bytes 48 \
  --prompt "DELAY K2=jade. Steady winds blow across calm rivers daily. | K2?"
```

---

## 2. Unified Architecture Scaling Roadmap (`874K → 1.02B`, Section 23)

Per Section 23, **Phase 27 deliberately did NOT expand to 50M parameters** because Phase 27 proved that the bottleneck at 10.13M parameters is (a) single-byte selective-erasure memory (`solved by Delta-Rule relational memory, +14.6% on 8-task reasoning`) and (b) scarce human-authored concise Turkish Q&A data (`only 57.6 KB unique in oasst1+oasst2`).

| Profile | Architecture Family | Exact Parameters | State Dim | Matrix Memory | Est. 8-Bit Train RAM | Current Status |
|---|---|---:|---:|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | Unified | `874,425` | `256` (4 bands) | `64 × 64` | `18.5 MB` | Implemented & Production Trained (`Step 46,600`) |
| `PFUnifiedNeuralArchitectureV2-10M` | Unified | `10,130,329` | `1,280` (5 bands) | `128 × 256` | `142.0 MB` | Active Production Baseline (`Step 176,382`, `2.115` BPB) |
| `PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental` | Unified + Delta | `10,130,201` | `1,280` (5 bands) | `256 × 128` Delta | `148.0 MB` | Implemented & Verified in Phase 27 (`56.25%` 8-task reasoning) |
| `PFUnified-50M` | Unified + Delta | `50,184,456` | `2,560` (5 bands) | `256 × 512` Delta | `620.0 MB` | Planned Phase 28/29 Scale (after 10M Delta pretraining + `>=10 MB` bilingual QA corpus) |
| `PFUnified-124M` | Unified + Delta | `124,862,216` | `3,840` (6 bands) | `384 × 768` Delta | `1,480 MB` | Planned Unified Scale |
| `PFUnified-250M` | Unified + Delta | `251,412,744` | `5,120` (6 bands) | `512 × 1024` Delta | `2,890 MB` | Planned Unified Intermediate Scale |
| `PFUnified-500M` | Unified + Delta | `503,884,040` | `6,144` (6 bands) | `512 × 1536` Delta | `5,640 MB` | Planned Unified Scale |
| `PFRT-1B-Parallel-Dense-27L` | ParallelDense | `1,020,836,616` | `4,608` (27L) | Affine State | `11,088 MB` | Implemented & Memory-Certified on 24 GiB M5 |
| `PFUnified-1B` | Unified + Delta | `1,020,836,616` | `8,192` (6 bands) | `768 × 2048` Delta | `11,420 MB` | Long-Term Unified Convergence Target |
