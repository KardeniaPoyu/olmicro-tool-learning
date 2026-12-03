"""Fetch only the pinned public files and verify all six upstream checksums."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = "allenai/olmicro-275m-base"
REVISIONS = {
    1000: "a4efcc69465d60cdc51c7f72353e90e65dee8a5e",
    81000: "bba704d4cb1889a68ca89cc97054313df4c48edc",
    161186: "3d565f20402b1ad7cae8d4dc046161666e15926b",
}
FILES = {"config.json", "configuration_olmicro.py", "modeling_olmicro.py",
         "tokenizer.json", "tokenizer_config.json", "model.safetensors"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, expected=None):
    if expected and path.exists() and digest(path) == expected:
        return
    tmp = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                    "--max-time", "600", url, "-o", str(tmp)], check=True)
    if expected and digest(tmp) != expected:
        raise ValueError(f"checksum mismatch for {path}")
    tmp.replace(path)


def fetch(step):
    dest = ROOT / "weights" / f"s{step}"
    dest.mkdir(exist_ok=True, parents=True)
    base = f"https://huggingface.co/{REPO}/resolve/{REVISIONS[step]}/"
    manifest = dest / "SHA256SUMS"
    download(base + "SHA256SUMS", manifest)
    entries = dict(line.split()[::-1] for line in manifest.read_text().splitlines())
    if entries.keys() != FILES:
        raise ValueError("unexpected upstream file list")
    for name, checksum in entries.items():
        download(base + name, dest / name, checksum)
    print(step, REVISIONS[step], "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", type=int, nargs="*", default=list(REVISIONS))
    for stage_step in p.parse_args().steps:
        fetch(stage_step)
