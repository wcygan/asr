# asr

Transcribe a collection of local recordings in one process on an Apple M5 Max.
The CLI loads Cohere Transcribe 2 (2B) once, streams the first audio track of
each file, and writes timestamped English segments as JSON Lines in input order.
Pass the whole collection to one invocation so clips from different files can
share a GPU batch. Inputs stay untouched. No network, temporary WAVs, model
server or Python interpreter is needed during transcription.

**M5 Max benchmark.** With a warm model cache, asr transcribed 2 h 27 min
(8,837.9 s, 346 segments) of meeting audio in a median **10.58 seconds**
(836× real time; **9.79 s / 903×** on a cool run), **1.084× faster** than
`655d4c5`. All 346 primary segments and 191 held-out segments matched byte for
byte, with +14 MiB peak memory (3.48 GiB). See the
[benchmark and reproduction steps](#exact-output-tier-1-and-tier-2-optimizations-on-m5-max).

## Quick start

Use macOS 26 with the macOS 26 SDK, [Blood](https://github.com/anomalyco/blood),
Rust with Cargo, and FFmpeg. Download the [tested checkpoint and tokenizer](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/48365bd792a8542f8a833ee468c261106a9dc80d)
separately. Set ASR_MODEL below to their actual location. Python 3 is needed
for smoke tests and benchmarks. See [build and model](#build-and-model) for versions.

```sh
git clone https://github.com/wcygan/asr.git
cd asr
make verify
# Point at the directory containing model.safetensors and tokenizer.json.
export ASR_MODEL="$HOME/models/cohere-transcribe-2.0/48365bd7"
export ASR_CACHE="$HOME/Library/Caches/asr/48365bd7.nmw"
make smoke
./asr --help
./asr meeting.m4a board.mp4 > meetings.jsonl
```

Use a new output path. For unattended runs publish the result only on success.

```sh
umask 077
tmp=$(mktemp ./meetings.XXXXXX) || exit 1
if ./asr ./recordings/*.m4a > "$tmp"; then
    mv -n "$tmp" meetings.jsonl
else
    echo "Transcription failed. Partial output is in $tmp" >&2
    exit 1
fi
```

If meetings.jsonl already exists, `mv -n` leaves the new result in the temporary
file. The CLI streams completed groups. It can return a nonzero status after
writing useful but incomplete output. It never deletes sources or updates an
external index.

Each line has this shape. Times count decoded mono samples at 16,000 Hz.
Divide by 16,000 for seconds. The end is exclusive and offsets restart at zero
for each input. The source string is the path as passed on the command line.

```json
{"source":"meeting.m4a","start_sample":0,"end_sample":400000,"text":"Example text."}
```

These are clip boundaries. The model doesn't identify speakers, align individual
words, or carry language context across cuts. A cut can split a word. Empty
text is possible. Check important quotes, names and votes against the original
recording. A complete audio decode can still cover only part of a meeting.

## Build and model

Tested on arm64 macOS 26.5.2 with an M5 Max, 128 GiB unified memory,
Blood 0.0.25 (initial development on 0.0.19), Rust 1.95, the macOS 26 SDK and FFmpeg 9.0.2 on PATH. The
Makefile uses `~/.blood/bin/blood` by default. Override with `make BLOOD=/path/to/blood`.
Cargo builds a static library, then Blood links the executable with Foundation,
Metal and Accelerate. Building may fetch the locked Rust dependencies. Metal
compiles embedded shader source on this Mac at runtime. There is no CPU fallback.

Use the [Cohere Transcribe 2 checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and its tokenizer. The tested revision is
`48365bd792a8542f8a833ee468c261106a9dc80d`. The default path is
`~/Library/Application Support/Nemo/models/<revision>`. To use another local
copy, point at the directory containing `model.safetensors` and `tokenizer.json`.

```sh
export ASR_MODEL="$HOME/models/cohere-transcribe-2.0/48365bd7"
export ASR_CACHE="$HOME/Library/Caches/asr/48365bd7.nmw"
```

The model has the full 2B architecture. The implementation quantizes the
original BF16 weights. Major encoder projections use signed 8-bit weights
and activations, and decoder projections use 8-bit weights with BF16
activations and float accumulation. No full-BF16 accuracy claim is implied.
The first load can create a roughly 2 GiB packed weight file and its JSON
index. Later loads memory-map the packed weights into Metal shared memory.

For the default installation, asr reuses the existing compatible Nemo packed
cache if present, otherwise it builds its own under `~/Library/Caches/asr`.
With an explicit ASR_MODEL and no ASR_CACHE, it packs beside the checkpoint.
Use a trusted checkpoint and a separate cache filename for each revision.
Cache validation checks format and source size, so replacing a checkpoint with
one of identical size under the same path can reuse stale weights. Keep the
checkpoint license and use terms with the weights. No weights are distributed here.

## Architecture

```text
local files → FFmpeg pipe → Blood segmenter → Accelerate features
                                                  ↓
JSONL ← Blood ordered output              Metal encoder groups → per-clip prompts
            ↑                                     ↓
        EOS and active slots ← token bursts ← shared Metal decoder
```

1. **Bound the input.** [Blood](src/main.blood) reads a 32-second sliding
   buffer. It searches from 21 to just under 30 seconds for the lowest energy
   200 ms interval, testing every 40 ms. It emits through the center and keeps
   every remaining sample for the next window. There is no silence removal.
   The last partial window is retained. The queue carries file identity and
   exact sample ranges across file boundaries.
2. **Overlap feature extraction and encoding.** The [frontend](native/src/frontend.rs)
   applies pre-emphasis, a Hann window, 512-point vDSP FFTs, 128 mel filters
   and per-feature normalization. Each clip gets separate feature staging.
   The [engine](native/src/engine.rs) groups up to eight long clips, runs
   the subsampler separately for each, then runs all 48 FastConformer layers
   over their combined frames. Each clip gets its own cross-attention cache
   and prompt. The CPU can prepare the next group while the GPU runs. One
   ordered Metal queue protects shared scratch memory. The host waits at
   the prompt boundary.
3. **Use the M5 GPU.** The [encoder kernels](native/src/shaders/encoder.metal)
   use Metal Performance Primitives tensor operations for large projections,
   select tile sizes by frame count, and fuse normalization or nonlinearities
   with quantization. The [decoder](native/src/shaders/decoder.metal) has
   eight layers. Its default projection kernels load 16 bytes of signed integer
   weights at a time and fuse operations such as normalization and projection.
   Vectorizing across output channels and using the second grid dimension for
   independent clips gives a wider dispatch without changing the reduction
   order inside each clip.
4. **Reuse attention state.** Each clip owns a fixed slot for its encoder keys
   and values and growing decoder history. [Blood](src/decode.blood) sends
   only an active list of slot, frame count and last token. GPU attention
   gathers by slot. A short answer can leave the batch without moving the
   history of any other clip. New clips enter on the next batch.
5. **Reduce GPU waits.** The first token comes from the English verbatim prompt.
   Each subsequent command buffer encodes four dependent greedy steps.
   The GPU feeds each argmax into the next embedding. Blood checks all four
   tokens, discards everything from the first end marker onward, and compacts
   the next active list. Larger bursts save waits but waste computation after
   a clip finishes. There is a 511-token limit per clip. Failure to reach the
   end marker within the limit fails the job.
6. **Restore order.** The [native bridge](native/src/host.rs) detokenizes each
   completed slot. Blood emits the original spans in order. Buffer and cache
   capacity depend on batch width, independent of total recording duration.

The Blood executable owns the scheduling policy, segmentation, token loop and
output. Rust handles FFmpeg, feature extraction, weight packing, GPU resources
and command encoding. Objective-C bridges the Metal API. The native code adapts
the MIT-licensed [Nemo Metal implementation](https://github.com/nu-sync/nemo/tree/main/crates/nemo-metal) ([notice](native/LICENSE-Nemo)).
All inference runs in this process.
[llama.blood](https://github.com/Heman10x-NGU/llama.blood) was a reference for
the Blood/native boundary. For background see Apple's
[Metal guide](https://developer.apple.com/wwdc26/guides/metal/) and
[Metal Performance Primitives programming guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).

## Benchmark and regression tests

The workload comprised two long English meeting recordings in M4A format.
FFmpeg decoded 138,583,005 mono samples, or 2 h 24 min 21.44 s, yielding 336
segments. No recordings, transcripts or model weights are included.

### Exact-output Tier 1 and Tier 2 optimizations on M5 Max

Building on [655d4c5](https://github.com/wcygan/asr/commit/655d4c5), these
changes keep the full 2B model, quantization, segmentation, 128-slot decoder,
and existing `.nmw` weight cache intact while cutting both encoder/prompt and
decoder time:

* **Split decoder RMSNorm + multi-row exact GEMV ([#2](https://github.com/wcygan/asr/issues/2)).**
  Swapped projection grids from `(N/32, M)` to `(M, N/32)` for weight L2/SLC
  locality, separated the exact 8-simdgroup `dec_rmsnorm_1024_v16`, and added
  zero-threadgroup-memory multi-row kernels (`BR=4, RPS=2`; SwiGLU `BR=4, RPS=1`).
  An active-width sweep (`M = 1, 8, 32, 64, 128`, 18,796 row-steps) placed the
  crossover at `m >= 16`: fused single-row wins at `M = 1` (-4.6%) and `M = 8`
  (-9.2%), while split + `BR=4/RPS=2` wins at `M = 32` (-3.0%), `M = 64`
  (-11.2%), and `M = 128` (**-16.1%**).
* **Deferred batched prompt prefill ([#3](https://github.com/wcygan/asr/issues/3)).**
  Prompts are queued during encoding and run in `prompts()` in batches of up to
  21 clips (126 rows inside existing `WIDTH=128` buffers, zero extra memory),
  with `dec_rmsnorm_1024_gather` projecting only the final prompt row.
  Measured `prompt_ms` fell from **615.4 ms to 47.1 ms (13.06×)**.
* **Encoder NAX tuning ([#4](https://github.com/wcygan/asr/issues/4)).**
  The retained microbenchmark (`native/examples/bench_gemm.rs`) verified the
  INT32 oracle on odd `M` (0 mismatches) and showed `64 × 64` with
  `execution_simdgroups<4>` and `dynamic_extent` already reaches **117.8 TOPS**
  W8A8; larger tiles (`128 × 64`, `64 × 128`, `128 × 128`) and explicit K-loops
  did not beat it. Adding 2D swizzled tile traversal (`SWZ_G=4`) on
  `nax_lin_dynk_impl` and widening W8A16 `o_proj`/`pw2` to `64 × 64` + swizzle
  improved all five benchmarked shapes by **1.03–1.07×**.
* **Fused paired gate/up + SwiGLU ([#5](https://github.com/wcygan/asr/issues/5)).**
  For `t_len > 256`, `nax_w8a8_64x64_swiglu_bi` reuses activations hot in L1/L2
  across gate and up weight slices directly from the existing layout, preserves
  exact BF16 rounding of both branches, and writes 3,840 BF16 values per frame
  instead of 7,680 (**-160 GB** logical `gu_buf` traffic). A lean
  `quant_i8_3840` kernel performs exact row quantization with zero `exp()`
  calls. In `native/examples/bench_swiglu.rs`, `M = 2555` improved from 0.526
  to **0.507 ms (1.04×)** and `M = 2581` from 0.541 to **0.501 ms (1.08×)**
  with bit-exact `h_q`/`h_s`.
* **Exact subsampler acceleration.**
  Across 346 clips, exact subsampler time dropped from **472.7 ms to 238.8 ms
  (1.98×, -233.9 ms)**: `sub_conv0_silu` stages a shared 3 × 17 input patch
  across all 256 output channels (`124.7 → 30.7 ms`, **4.06×**), `sub_dwconv2d`
  vectorizes 4 channels per thread with `bfloat4` (`66.5 → 36.3 ms`, **1.83×**),
  and `sub_pwconv2d_silu_tiled` stages 8 input rows in threadgroup memory while
  preserving the exact `k = 0..64` `dot(float4, float4)` order (`235.6 → 125.1 ms`,
  **1.88×**). An MPP NAX pointwise prototype reached 28.9 ms but drifted on
  JSONL SHA-256 and was replaced with the exact tiled kernel.

In four warmed alternating pairs on the 2-file long-form workload (8,837.9 s,
346 segments, Xcode 26.6 SDK, macOS 26.5.2):

| Build | Median wall | Audio s / wall s | Cool Pair 1 | Peak memory | Changed rows |
|---|---:|---:|---:|---:|---:|
| `655d4c5` | 11.460 s | 771 | 9.959 s | 3.46 GiB | 0 |
| Tier 1 + Tier 2 | **10.577 s** | **836** | **9.786 s (903×)** | 3.48 GiB | **0** |

That is **1.084×** end-to-end vs `655d4c5` (-883 ms median, **1.034×** / -365 ms
incremental from Tier 1 `c363366`). On a held-out 2-file workload (4,819.6 s,
191 segments), wall time moved from 6.178 s to **5.959 s (1.037×)** with 0
changed rows. Separate internal checks matched byte-for-byte on per-clip greedy
token IDs through EOS (all 346 clips) and valid layer-48 BF16 rows before
`out_norm` (283,031,040 bytes).

```sh
cargo run --release --locked --manifest-path native/Cargo.toml --example bench_gemm
cargo run --release --locked --manifest-path native/Cargo.toml --example bench_swiglu
```

### FastConformer throughput on M5 Max

The baseline [c9129f9](https://github.com/wcygan/asr/commit/c9129f9)
already used the GPU Neural Accelerators through Metal Performance Primitives
(`mpp::tensor_ops::matmul2d`). The optimization gives each matrix operation
more independent frames. It uses the same model, quantization, segmentation
and 128-slot decoder. No Core ML conversion or separate Neural Engine is needed.

* **Pack only valid frames.** Each subsampler writes to its own range in a
  shared matrix. The dense projections process all rows together without
  padding to the longest clip. Both feed-forward down projections now use
  64 × 64 tiles in place of 64 × 32 for long clips. Partial tiles store only
  their remaining rows. The 32-clip pilot compared groups of 2, 3, 4, 5, 6,
  8 and 12. Eight had the lowest encoder plus prompt times on that test.
* **Keep time local.** Each grouped kernel that mixes time steps gets a
  table of starting frames and lengths. Rotary positions restart at zero.
  Attention reads only that clip's keys and values. Depthwise convolution
  treats samples beyond each boundary as zero. Clips of 256 encoder frames
  or fewer flush the group and run alone to preserve the short kernels'
  reduction order. The last group can be partially full.
* **Trade space for reuse.** At eight or more decoder slots, scratch increases
  by about 106 MiB. The engine can wait for up to eight clips before starting
  a GPU submission. Use `--batch 1` to process clips individually. This also
  reduces decoder parallelism.

The table shows medians of four paired runs with a warm model cache. Each
invocation starts a new process. The first build in each pair alternates.
GPU times sum Metal command-buffer intervals and include the prompt in the
encoder column. Wall time includes input decoding, startup and JSONL output.

| Build | Encoder + prompt | Decoder | Wall | Audio seconds per wall second |
|---|---:|---:|---:|---:|
| c9129f9 | 8.315 s | 3.138 s | 11.945 s | 725 |
| Grouped encoder | 6.995 s | 3.146 s | 10.670 s | 812 |

Encoder plus prompt time fell **15.9%** and end-to-end throughput rose
**11.9%**. Wall times ranged from 11.675 to 12.094 s for c9129f9 and from
10.605 to 10.698 s with grouping. Every run matched the saved 145,125-byte
JSONL reference, including paths, sample offsets, text and punctuation.
The decoder executed the same 31,052 row-steps.

In a separate check, instrumented builds waited after each encoder
submission and copied the valid BF16 rows after layer 48, before the final
normalization. All 277,378,560 bytes matched in clip order. This check was
outside the timing runs. Exact agreement on other audio is unproven.

To repeat, save a copy of the c9129f9 executable, keep identical input paths
and save its output as `baseline.jsonl` for the same files in the same order.

```sh
DIGEST=$(shasum -a 256 baseline.jsonl) || exit 1
ASR_PROFILE=1 python3 bench/compare.py --reference /path/to/asr-c9129f9 \
  --expect-sha256 "${DIGEST%% *}" --repeat 4 ./recordings/*.m4a
```

#### Where the time goes

The two feed-forward blocks, attention projections and pointwise convolutions
use 25 × 1,280² INT8 weights per layer, or 1.97 GB across 48 layers.
For 108,351 encoder frames the dense work stays near 426 trillion operations
(counting a multiply and add separately). Grouping reduces the number of
passes through the stack from 336 to 45. If each pass read every weight once
from DRAM, that would mean 661 GB versus 88 GB, or 1.08 s versus 0.14 s at
[614 GB/s](https://support.apple.com/en-ca/148302). This is a traffic estimate.
Cache reuse, repeated loads, dispatch overhead and arithmetic all affect
actual times. We did not collect hardware bandwidth counters.

The encoder and prompts still account for roughly 66% of median wall time.
If the rest stays fixed, halving that stage would bring the workload to
about 7.17 s (1.49× throughput). This estimate assumes the same overlap
between CPU and GPU work.

### Decoder throughput on M5 Max

The current default processes **128 clips per batch** with four dependent
steps per submission. It keeps the v0.1.0 vector kernels and greedy arithmetic.
The wider dispatch gives the GPU more independent rows to work on between
synchronizations. It also creates more opportunities to reuse the same weights
from cache. Actual DRAM traffic was not measured.

On the same 336-segment workload, alternating the pinned v0.1.0 executable
and c9129f9 in three pairs gave the following wall times. All six outputs
were identical to the original 145,125-byte reference, including the file paths,
timestamps, text and punctuation.

| Build | Run 1 | Run 2 | Run 3 | Median | Audio seconds per wall second |
|---|---:|---:|---:|---:|---:|
| v0.1.0, 32 slots | 12.48 s | 13.22 s | 13.72 s | 13.22 s | 655 |
| c9129f9, 128 slots | 11.40 s | 11.39 s | 12.34 s | 11.40 s | 760 |

That is **1.16× throughput** and **13.8% less elapsed time**. Compare within
this run series. Other jobs on the GPU and clock speeds change absolute times
substantially. We tracked changes in decoded text and did no human scoring.

#### What changed

* A 128-bit mask tracks active cache slots. A compact eight-ID stride stores
  each prompt's predictions. Once Blood has read the prompts, the same
  1,024-ID allocation holds up to eight steps across 128 clips. The CPU allocates
  only the result space needed by this batch.
* Each self-attention cache holds 520 positions, enough for the prompt and
  maximum generation length. v0.1.0 allocated 1,024 per clip. Per-slot key and
  value storage for self-attention falls from 16 to 8.125 MiB. Projection scratch
  now scales with the maximum active width. The two attention caches together
  reserve 2,880 MiB at 128 slots, up from 972 MiB for the original 32. Use
  `--batch 32` for lower memory and earlier output on short jobs.
* In a paired experiment each projection loaded a 16-byte weight vector once
  for two clips. We replayed each burst through both kernels, alternating which
  ran first. All 31,052 row-steps agreed on token IDs, including work after
  the end marker inside a burst. Metal measured 3.52 s for the two-row kernel
  versus 3.37 s for the original under the same wide schedule. We kept the
  original. Reducing explicit loads alone did not improve execution time.

#### Measure the remaining cost

Set `ASR_PROFILE=1` in batched mode for a JSON summary on stderr. Times sum
Metal command-buffer intervals. Encoder timing includes prompt processing.
Decoder rows count every executed row-step, including discarded tokens.
The CLI still emits only JSONL on stdout.

```sh
ASR_PROFILE=1 ./asr --batch 32 ./recordings/*.m4a > /dev/null
ASR_PROFILE=1 ./asr --batch 128 ./recordings/*.m4a > /dev/null
python3 bench/compare.py --reference /path/to/asr-v0.1.0 --repeat 3 ./recordings/*.m4a
```

To isolate the decoder improvement, run this comparison from c9129f9.
Running it from the current build includes encoder changes too.
The script checks both
executable hashes before and after the run. Pass `--expect-sha256 DIGEST` to
also require an independently saved JSONL digest. Keep paths and input order
identical. A mismatch exits nonzero even if both executables agree.

### How much faster can the decoder make this workload?

A separate profile of c9129f9 on the same two files measured the following. GPU times
are command-buffer durations. Each run includes 31,052 executed decoder rows.

| Width | Submissions | Sequential steps | Decoder | Encoder + prompt | Wall |
|---|---:|---:|---:|---:|---:|
| 32 | 379 | 1,516 | 5.11 s | 8.49 s | 14.03 s |
| 128 | 108 | 432 | 3.32 s | 8.78 s | 12.38 s |

With all other work held fixed in that 128-slot run, eliminating the entire
decoder GPU interval would leave **9.06 s** (1.37× maximum additional
speedup from this interval alone). This is an optimistic estimate for this
schedule. Further gains depend heavily on encoding and prompt processing.
The machine's true throughput limit is unknown.

The projection matrices contain 14 MiB of INT8 weights per layer times eight
layers plus a 16 MiB vocabulary projection, or 128 MiB per step. In a model
where each step streams one complete copy from DRAM and all rows share it,
432 steps cost about 58 GB, or 94 ms at the 40-core M5 Max's
[614 GB/s peak bandwidth](https://support.apple.com/en-ca/148302).
That estimate excludes attention, activations, computation and command costs.
There is no guarantee of one DRAM read per step. Cache residency across steps
could lower it, and cache misses within a step could raise it.

A test build with a higher slot limit measured 3.18 s of decoder time at 128,
3.08 s at 256 and 3.07 s at 336 in one sweep. Going from 128 to 336 would
reserve another 4,680 MiB in attention caches. We stopped at 128 given those
diminishing gains.

### Historical v0.1.0 results on this M5 Max

The shared decoder ran **1.88× faster** than four independent
workers. It processed 484 seconds of audio per wall second,
or 7.44 seconds per audio hour on this workload.

| Mode | First run | Second run | Median |
|---|---:|---:|---:|
| Four workers | 33.33 s | 34.05 s | 33.69 s |
| 32 slots, four steps | 18.10 s | 17.69 s | 17.89 s |

Timings include process startup,
loading already packed weights, FFmpeg, inference, and reading JSONL from
stdout. They exclude downloads, first-time weight packing and independent
validation. All four outputs matched the original one-worker result byte for
byte. An earlier comparison gave 32.75 s vs 19.50 s.
Two trials per mode give a useful local comparison, with limited precision.
Short jobs, GPU contention and different speech rates can change throughput.

### How the design evolved

The first usable build kept an independent decoder on each worker. Each
worker waited for one GPU token at a time. This path remains available via
`--workers 1` through `--workers 6`. It gives a repeatable comparison against
the shared decoder. Both use the same model, frontend, cuts and greedy rule.

| Development experiment | Wall seconds | Changed segments vs first reference |
|---|---:|---:|
| Single worker | 59.16 | 0 |
| Four independent workers | 31.42 | 0 |
| Shared decoder, 16 clips | 17.80 | 0 |
| Queue encoder submissions, 16 clips | 16.30 | 0 |
| Queue submissions, 32 clips, 1 step | 15.09 | 0 |
| Queue submissions, 32 clips, 4 steps | 14.50 | 0 |
| Queue submissions, 32 clips, 8 steps | 16.93 | 0 |
| Matrix projections, 32 clips, 4 steps | 14.29 | 18 |

These are individual development runs. Use the repeated comparisons above for
planning. There was no consistent gain from unrolling the attention loop
4 or 8 times. The experimental `--matrix 32` mode uses tiled matrix operations
for decoder projections. Its arithmetic changed words, so it remains opt-in.
The current default is equivalent to `--batch 128 --burst 4`. Smaller batches reduce
latency to first output and memory use. Try widths 1–128 and bursts 1–8.

**Reproducibility fix.** Identical PCM sometimes yielded two slightly different
sets of log-mel features. This changed 60 of 336 segments on the full workload.
Changing the stack layout reproduced the issue. Holding the three FFT work
arrays at a fixed offset of 32 bytes modulo 64 reproduced the original reference
across repeated runs. Array addresses at offset zero reproduced the other
variant on a 15-clip excerpt. This observation is specific to this hardware and
OS. The optional speech smoke test varies environment length to catch regressions.

**Accuracy limits.** Exact agreement with a second inference path measures
regression risk. It cannot establish word error rate or rule out errors shared
by both paths. A human transcript would be needed to measure that.

### Reproduce or tune

`make verify` runs the Rust packing and numerical tests, the Blood tests,
64 generated scheduling cases, type checking, lint and the release link.
`make smoke` requires weights and a GPU. It covers multiple files, exact
window length, a sub-frame input, quoted and Unicode filenames, empty
transcripts, malformed media, missing files and alternate batch settings.
It compares isolated clips with groups across the 256/257-frame cutoff,
partial groups and file boundaries. Pass a speech file to `bench/smoke.py`
to repeat this check with real speech instead of silence.

Supply local recordings. Keep one invocation per collection and use the same
inputs for each comparison. To run a small repeatable example on macOS, use
the built-in speech synthesizer to make two temporary files.

```sh
mkdir -p .scratch
say -o .scratch/first.aiff "The meeting begins at seven o'clock."
say -o .scratch/second.aiff "The final vote was five to two."
python3 bench/compare.py --repeat 2 .scratch/first.aiff .scratch/second.aiff
```

Short clips primarily measure startup. Use longer recordings to evaluate throughput.

```sh
python3 bench/compare.py --workers 4 --batch 16 --burst 4 --repeat 3 ./recordings/*.mp4
python3 bench/smoke.py ./short-speech.wav
```

[compare.py](bench/compare.py) independently counts decoded samples, validates
gap-free spans and input order, checks any required phrases, and alternates
reference and candidate order. It emits a JSON report with elapsed time,
audio seconds per wall second, changed row indices and output hashes. A changed
transcript makes the comparison exit nonzero. With `--matrix`, this can be
expected. Reports never contain transcript text except any phrases you pass in.
The output hash includes the source paths. To test a future optimization,
keep the same paths, compare with the saved reference hash as well as the
live worker path, then repeat on different recording lengths and densities.
