# asr

Transcribe a collection of local recordings in one process on an Apple M5 Max.
The CLI loads Cohere Transcribe 2 (2B) once, streams the first audio track of
each file, and writes timestamped English segments as JSON Lines in input order.
Pass the whole collection to one invocation so clips from different files can
share a GPU batch. Inputs stay untouched. No network, temporary WAVs, model
server or Python interpreter is needed during transcription.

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
JSONL ← Blood ordered output              Metal encoder + prompt per clip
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
   The [engine](native/src/engine.rs) submits its convolutional subsampler,
   48 FastConformer layers, cross-attention projections and prompt on one
   ordered Metal queue. CPU work on the next clip can overlap GPU work.
   The queue serializes reuse of encoder scratch memory. The host waits for
   the queued clips at the prompt boundary. Clips never attend to other files.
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

### Decoder throughput on M5 Max

The current default processes **128 clips per batch** with four dependent
steps per submission. It keeps the v0.1.0 vector kernels and greedy arithmetic.
The wider dispatch gives the GPU more independent rows to work on between
synchronizations. It also creates more opportunities to reuse the same weights
from cache. Actual DRAM traffic was not measured.

On the same 336-segment workload, alternating the pinned v0.1.0 executable
and the new build in three pairs gave the following wall times. All six outputs
were identical to the original 145,125-byte reference, including the file paths,
timestamps, text and punctuation.

| Build | Run 1 | Run 2 | Run 3 | Median | Audio seconds per wall second |
|---|---:|---:|---:|---:|---:|
| v0.1.0, 32 slots | 12.48 s | 13.22 s | 13.72 s | 13.22 s | 655 |
| Current, 128 slots | 11.40 s | 11.39 s | 12.34 s | 11.40 s | 760 |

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

Use the original v0.1.0 binary as the reference. The script checks both
executable hashes before and after the run. Pass `--expect-sha256 DIGEST` to
also require an independently saved JSONL digest. Keep paths and input order
identical. A mismatch exits nonzero even if both executables agree.

### How much faster can the decoder make this workload?

A separate profile on the same two files measured the following. GPU times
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
