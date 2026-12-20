#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
    ""|--test|--validate) ;;
    *) echo "Usage: bash run.sh [--test|--validate]" >&2; exit 2 ;;
esac
mkdir -p logs
log="logs/$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1
trap 'echo "exit=$? elapsed_seconds=$SECONDS"' EXIT
echo "Run $*"
python -V
g++ --version
sha256sum *.py tests/*.py cpp/*.cpp cpp/*.hpp run.sh requirements.txt
set -x

mkdir -p artifacts
if [[ ! -w "${TMPDIR:-/tmp}" ]]; then
    export TMPDIR="$PWD/artifacts"
fi
flags=(-std=c++20 -O3 -Wall -fopenmp)
g++ "${flags[@]}" cpp/retrieval.cpp -o artifacts/retrieve
for name in session sequence unique; do
    g++ "${flags[@]}" -shared -fPIC "cpp/$name.cpp" -o "artifacts/$name.so"
done
python -m unittest discover -s tests -v
if [[ "${1:-}" == "--test" ]]; then
    exit 0
fi

for table in catalog history requests requests_extra; do
    if [[ ! -f "data/$table.parquet" ]]; then
        python -m zipfile -e public_dataset.zip data
        break
    fi
done
python prepare.py
OMP_NUM_THREADS=8 artifacts/retrieve {1..14}
if [[ "${1:-}" == "--validate" ]]; then
    python train.py --validate
    python audit.py
fi
python train.py
python predict.py
python validate.py
sha256sum answer.csv answer_extra.csv
if [[ -f checksums.sha256 ]]; then
    sha256sum -c checksums.sha256
fi
