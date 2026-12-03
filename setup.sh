#!/usr/bin/env bash
# Linux x86_64, Python 3.12. Installs only inside the experiment directory.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
mkdir -p source .cache/uv
wheel=source/uv.whl
digest=b474962e22ab0a1ee00921698763df427e944c166e27b0699c7f87db4dc80f7a
url=https://files.pythonhosted.org/packages/a7/96/b45e5b4fe983d24d331b0466184ac7047d2498e666731606322408f5cf09/uv-0.13.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
if ! echo "$digest  $wheel" | sha256sum --status -c; then
    curl -fsSL --retry 3 "$url" -o "$wheel.part"
    echo "$digest  $wheel.part" | sha256sum -c
    mv "$wheel.part" "$wheel"
fi
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile("source/uv.whl") as z:
    target = Path("source/uv")
    target.write_bytes(z.read(next(x for x in z.namelist() if x.endswith("/uv"))))
    target.chmod(0o700)
PY
python3 -m venv --without-pip .venv
export UV_CACHE_DIR="$PWD/.cache/uv"
source/uv pip install --python .venv/bin/python --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
source/uv pip install --python .venv/bin/python --no-deps -r requirements.lock
source/uv pip check --python .venv/bin/python
