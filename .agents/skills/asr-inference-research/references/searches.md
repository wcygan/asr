# Inference research sources and search history

These were the discovery queries behind [epic #1](https://github.com/wcygan/asr/issues/1).
Use them as starting points. Narrow the next search to the unresolved mechanism,
matrix shape, SDK version or observed failure. Check upstream code and benchmark
methodology directly. Keep private corpus details out of queries.

## What each experiment borrows

| Experiment | Starting evidence | Question to revisit |
|---|---|---|
| [#2 Share decoder normalization](https://github.com/wcygan/asr/issues/2) | [MLX RMSNorm](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/rms_norm.metal) separates the reduction. Our vector path repeats it per output tile. | Does one extra dispatch pay for itself at the vocabulary head and at narrow active widths? Preserve the eight partial sums and BF16 cast. |
| [#3 Batch prompts](https://github.com/wcygan/asr/issues/3) | [BaseRT](https://arxiv.org/abs/2607.19438) separates compute-heavy prefill from memory-heavy generation on M5 Pro. Our prompt has six tokens. | Can five or eight clips share matrix tiles while keeping positions, masks and KV state independent? Measure last-row-only logits separately. |
| [#4 Tune projections](https://github.com/wcygan/asr/issues/4) | [M5 Max benchmark](https://gist.github.com/wanderingmeow/6562adbbecf6426ebfce8ab05a83b05f) tests square products. [Cider](https://github.com/Mininglamp-AI/cider/blob/main/tutorial/how_to_write_efficient_int_gemm_m5_en.md) isolates blocking and staging on M5 Pro. | Replay real packed frame counts and rectangular matrices. Investigate earlier incorrect large tiles before comparing speed. |
| [#5 Fuse SwiGLU](https://github.com/wcygan/asr/issues/5) | [CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/README.md) pairs interleaved gate and up columns in its output calculation. | Can Metal keep paired values in registers without losing intermediate BF16 rounding or changing the whole-row quantization scale? |
| [#6 Refill slots](https://github.com/wcygan/asr/issues/6) | [cohere-asr.c](https://github.com/antirez/cohere-asr.c) replaces finished chunks on CUDA. [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/cohere-v2.md) documents batching and long-input validation. | Does refill save time when encoding competes for the same GPU? A wider fixed batch previously gave diminishing returns. |
| [#7 Keep attention intermediates in registers](https://github.com/wcygan/asr/issues/7) | [WWDC26](https://developer.apple.com/videos/play/wwdc2026/330/) explains row reductions and cooperative tensor compatibility. Compare the [MPP guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf). | Check deployed OS and SDK support. Retain the macOS 26 staging path. Check softmax reduction order and tail masking. |
| [#8 Draft from token maps](https://github.com/wcygan/asr/issues/8) | [Model-free ASR drafting](https://arxiv.org/abs/2507.21522) studies repetitive language. | Estimate held-out acceptance before coding. Verify exact greedy IDs with the target. The previous matrix decoder changed 18 of 336 segments. |

## Queries used

### Speech engines and batching

- `Cohere Transcribe 2 Metal M5 GPU NAX batch FastConformer optimization github`
- `Cohere transcribe 2B on M5 Max benchmark MLX Swift GPU inference optimized 2.0 FastConformer Apple single prompt batch throughput fastest Github NAX 2B Mac`
- `site:github.com/gpustack/genie "Cohere" "encoder" asr metal optimization macaron fused batching NAX kernel`
- `site:arxiv.org ASR speech recognition batch speculative decoding whisper long-form GPU greedy exact decoding throughput`

For external comparisons, [Genie](https://github.com/gpustack/genie/blob/main/docs/bench.md)
includes short requests, 65-second inputs and concurrency tests. [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal)
targets Nano. Compare precision, clip length, decoding rules, batch size,
alignment, hardware, warmup and timing boundaries before interpreting ratios.

### M5 hardware and Metal

- `M5 Max Apple GPU NAX int8 GEMM microbenchmark Metal matmul performance throughput github tiles`
- `Apple M5 Max INT8 40 TOPS measured matmul microbenchmarks MPP NAX GPU int8 int32 M5 Max Metal arxiv github performance GEMM`
- `site:arxiv.org Apple M5 Metal GPU accelerator matrix performance INT8 NAX GEMM FlashAttention Apple Silicon 2026`
- `site:developer.apple.com simdgroups tuning int8 Metal 4 tensor operations optimization cooperative tensor slicing M5`

### Fusion and reductions

- `SwiGLU interleaved gate up projection fuse GEMM epilogue preserve activation SwiGLU repository CUTLASS paper implementation fused interleaved SwiGLU`
- `site:arxiv.org Metal Apple Silicon inference RMSNorm GEMV precomputation repeated RMSNorm redundant threadblocks activation reuse split normalization GEMV kernel Apple MLX decoder`

When a search changes a decision, record the source revision or paper version,
query, relevant measurement and applicability caveat with the experiment.
A rejected idea is worth reopening when the code, toolchain, workload or
evidence addresses the reason it lost.
