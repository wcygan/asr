---
name: asr-inference-research
description: Research, prioritize or benchmark exact-output Cohere Transcribe 2B inference optimizations in wcygan/asr on Apple Silicon. Use for M5 Metal kernels, FastConformer, decoder scheduling, throughput limits or new evidence for the inference epic. Skip routine transcription and meeting research.
---

# Find the next measurable ASR speedup

Start with [epic #1](https://github.com/wcygan/asr/issues/1) and the
[benchmark in this checkout](../../../README.md#fastconformer-throughput-on-m5-max).
Check current HEAD and open **and closed** experiments, including comments.
The epic tracks decisions. A closed experiment may explain why an appealing
idea failed. If offline, use the local notes below and flag unverified status.

```sh
git log -1 --oneline
gh issue view 1 -R wcygan/asr --comments
gh api repos/wcygan/asr/issues/1/sub_issues --paginate --jq '.[] | [.number,.state,.title] | @tsv'
gh issue list -R wcygan/asr --state all --limit 100
```

[Search history and primary sources](references/searches.md) maps the original
queries to issues #2–#8. Read the relevant rows when choosing a new experiment
or looking for prior art. Treat a research request as read-only. Implement,
publish issues, commit or push within the scope the user has authorized.

## Work from the current bottleneck

At `655d4c5` the benchmark took 10.670 s for 8,661.438 s of audio, about
812× real time. The 1,000× target allowed 8.661 s. Refresh these figures
when the machine, corpus or revision changes. The architecture uses the full
2B model with quantized projections. Nano, altered precision, silence removal
and different segmentation change the comparison.

- Inspect [Blood scheduling](../../../src/decode.blood), [host dispatch](../../../native/src/engine.rs)
  and the matching [Metal kernels](../../../native/src/shaders). Check which
  path actually runs for each shape. Distinguish the GPU Neural Accelerators
  used by Metal tensor operations from the separate Apple Neural Engine.
- Start with work that can disappear. Estimate the maximum wall time a change
  can save at the observed stage share. Separate logical traffic from measured
  DRAM traffic, useful arithmetic from padded tiles, and slot occupancy from
  GPU utilization. State assumptions about overlap. A microbenchmark rate
  is a comparison point, never a hardware limit.
- For each new idea, identify the primary source, relevant code, what differs
  on this machine, the smallest experiment that could disprove it and its
  correctness risk. Compare with existing tickets before suggesting a new one.

## When running an experiment

Pin a verified reference binary **before** rebuilding. Use a new private
directory under the ignored `.local/` tree for each run. Keep the model
revision, cache, input paths, order, prompt and other knobs fixed. Warm both
binaries. Capture cold setup separately if packing or compilation changes.
Run from the repository root. The example assumes an existing reference,
a trusted JSONL from that reference and the same local inputs in both runs.

```sh
make verify && make smoke
python3 bench/smoke.py ./short-speech.wav
digest=$(shasum -a 256 "$BASELINE_JSONL") || exit 1
ASR_PROFILE=1 python3 bench/compare.py --reference "$REFERENCE" \
  --expect-sha256 "${digest%% *}" --repeat 4 ./recordings/*.m4a
```

[compare.py](../../../bench/compare.py) alternates run order, checks decoded
sample coverage and hashes output and executables. Its candidate defaults
are explicitly 128 slots and a four-step burst. Check those flags against
the build under test. Profile JSON on stderr combines encoder **and prompt**
time. Separate those stages before attributing a gain. Report per-run times,
median wall time, audio seconds per wall second, memory and setup costs.

Byte-identical JSONL includes paths, order, exact sample ranges, punctuation
and text. For decoder changes compare greedy IDs through EOS per clip. For
encoder changes compare valid BF16 rows after layer 48 before final normalization
in clip order. These internal checks need separate instrumentation outside
timed runs. Record any missing checks. Exercise held-out speech, silence,
256/257-frame boundaries, partial groups and slot reuse. Shared output errors
remain possible even when the outputs match.

End with the measured gain or best estimate, remaining bottleneck and an
adopt, reject or defer recommendation. Distinguish a proposed test from a
completed one. Publish only aggregate evidence when authorized. Keep private
paths, recordings, transcripts, token traces, weights and raw reports local.
