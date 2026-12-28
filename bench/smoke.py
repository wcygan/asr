"""Exercise the real CLI, FFmpeg, Metal, paths and error handling."""
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.dont_write_bytecode = True
from compare import EXE, validate


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(*args, pad=0, code=0):
    env = dict(os.environ, ASR_TEST_PADDING="p" * pad)
    proc = subprocess.run([EXE, *args], env=env, capture_output=True, timeout=60)
    require(proc.returncode == code, (args, proc.returncode, proc.stderr.decode()))
    return proc.stdout


def check_encoder_groups(tmp, speech):
    # One file per clip, all shorter than the 32-second segmentation window.
    # Include a full group, a partial group interrupted by a short clip, and
    # a partial group at EOF. The split-K cutoff is 256 frames (20.48 s).
    lengths = [257, 262, 288, 301, 315, 320, 333, 375, 270, 295, 256, 257, 368]
    sizes = [frames * 8 * 160 for frames in lengths]
    pcm = b""
    if speech:
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist",
            "file,pipe", "-i", str(Path(speech).resolve()), "-map", "0:a:0",
            "-t", str(sum(sizes) // 16000 + 1), "-ar", "16000", "-ac", "1",
            "-f", "s16le", "-"])
        require(pcm, "empty speech fixture")
    # Repeat short fixtures with a pause. Silence also exercises the GPU path.
    block = pcm + bytes(16000)
    data = block * (2 * sum(sizes) // len(block) + 1)
    files = []
    pos = 0
    for i, n in enumerate(sizes):
        path = str(Path(tmp) / f"clip-{i}.wav")
        with wave.open(path, "wb") as f:
            f.setparams((1, 2, 16000, n, "NONE", ""))
            f.writeframes(data[pos:pos + 2 * n])
        files.append((path, n))
        pos += 2 * n
    names = [path for path, _ in files]
    reference = run("--batch", "1", *names)
    require(len(validate(reference, files, [])) == len(files), "unexpected split")
    for width in ("7", "128"):
        require(run("--batch", width, *names) == reference,
                f"encoder grouping changed output at width {width}")


def main():
    require(not run("--batch", "129", "bad", code=2), "accepted bad width")
    run("--help")
    with tempfile.TemporaryDirectory(dir=EXE.parent) as tmp:
        files = [(str(Path(tmp) / name), n) for name, n in [
            ('silence "a".wav', 512000), ("tiny.wav", 80), ("β.wav", 16000)]]
        for path, n in files:
            with wave.open(path, "wb") as f:
                f.setparams((1, 2, 16000, n, "NONE", ""))
                f.writeframes(bytes(n * 2))
        names = [p for p, _ in files]
        reference = run("--workers", "1", *names)
        rows = validate(reference, files, [])
        require(len(rows) == 4 and rows[2]["text"] == "", "short audio or exact window")
        for opts in [[], ["--batch","33"], ["--batch", "3", "--burst", "1"], ["--batch", "2", "--burst", "8"]]:
            require(run(*opts, *names) == reference, opts)
        check_encoder_groups(tmp, sys.argv[1] if len(sys.argv) > 1 else None)
        bad = Path(tmp) / "bad.m4a"
        bad.write_bytes(b"bad data")
        run(str(bad), code=1)
        run(*names, str(bad) + ".missing", code=1)

    # Vary the stack layout on a real speech input to catch FFT drift.
    if len(sys.argv) > 1:
        speech = sys.argv[1:]
        reference = run("--workers", "1", *speech)
        for pad in range(0, 128, 13):
            require(run(*speech, pad=pad) == reference, f"drift with padding {pad}")
    print("smoke tests passed")


if __name__ == "__main__":
    main()
