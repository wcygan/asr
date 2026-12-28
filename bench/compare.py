"""Time end-to-end transcription. Fail on missing samples or changed text."""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

EXE = Path(__file__).resolve().parents[1] / "asr"


def samples(path):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist",
           "file,pipe", "-i", str(Path(path).resolve()), "-map", "0:a:0",
           "-ar", "16000", "-ac", "1", "-f", "s16le", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        size = sum(len(chunk) for chunk in iter(lambda: proc.stdout.read(1 << 20), b""))
    if proc.returncode or not size or size % 2:
        raise ValueError(f"Bad PCM from {path}")
    return size // 2


def validate(data, inputs, expected):
    rows = list(map(json.loads, data.splitlines()))
    i = 0
    for path, count in inputs:
        pos = 0
        while pos < count:
            if i == len(rows):
                raise ValueError(f"Missing audio in {path} at sample {pos}")
            row = rows[i]
            end = row["end_sample"]
            if (row["source"] != path or row["start_sample"] != pos
                    or type(end) is not int or not pos < end <= min(pos + 512000, count)
                    or not isinstance(row["text"], str)):
                raise ValueError(f"Invalid segment {i} at {path} sample {pos}")
            pos = end
            i += 1
    if i != len(rows):
        raise ValueError("Unexpected extra segments")
    text = "\n".join(row["text"] for row in rows)
    for phrase in expected:
        if phrase not in text:
            raise ValueError(f"Missing {phrase!r}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", type=int, default=2)
    baseline = p.add_mutually_exclusive_group()
    baseline.add_argument("--workers", type=int, default=4)
    baseline.add_argument("--reference", type=Path, help="compare against a pinned executable with its original defaults")
    p.add_argument("--expect-sha256", help="require this exact JSONL digest, including input paths")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--burst", type=int, default=4)
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--expect", action="append", default=[])
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    if a.repeat < 1:
        p.error("repeat must be positive")
    inputs = [(f, samples(f)) for f in a.files]
    audio = sum(n for _, n in inputs) / 16000
    programs = {"reference": a.reference.resolve() if a.reference else EXE, "candidate": EXE}
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in programs.items()}
    modes = {"reference": [] if a.reference else ["--workers", str(a.workers)],
             "candidate": ["--matrix" if a.matrix else "--batch", str(a.batch),
                           "--burst", str(a.burst)]}
    runs = []
    reference = None
    for trial in range(a.repeat):
        for mode in list(modes)[::(-1 if trial % 2 else 1)]:
            begin = time.perf_counter()
            data = subprocess.check_output([programs[mode], *modes[mode], *a.files])
            elapsed = time.perf_counter() - begin
            rows = validate(data, inputs, a.expect)
            if reference is None:
                reference = rows
            if len(rows) != len(reference):
                raise ValueError("Segment count changed")
            diff = [i for i, row in enumerate(rows) if row != reference[i]]
            digest = hashlib.sha256(data).hexdigest()
            run = dict(mode=mode, seconds=round(elapsed, 4), realtime=round(audio/elapsed, 2),
                       segments=len(rows), bytes=len(data), sha256=digest, changed_rows=diff)
            print(mode, run["seconds"], "s,", len(diff), "changes", file=sys.stderr, flush=True)
            runs.append(run)
    median = {m: statistics.median(r["seconds"] for r in runs if r["mode"] == m)
              for m in modes}
    exact = len({r["sha256"] for r in runs}) == 1
    if a.expect_sha256:
        exact &= all(r["sha256"] == a.expect_sha256.lower() for r in runs)
    for mode, binary in programs.items():
        if hashlib.sha256(binary.read_bytes()).hexdigest() != hashes[mode]:
            raise RuntimeError(f"{mode} executable changed during benchmark")
    print(json.dumps(dict(inputs=inputs, audio_seconds=audio, modes=modes, runs=runs,
                          expected=a.expect, expected_sha256=a.expect_sha256,
                          binary_sha256=hashes["candidate"], reference_sha256=hashes["reference"],
                          median_seconds=median, exact=exact,
                          speedup=round(median["reference"]/median["candidate"], 3)), indent=2))
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
