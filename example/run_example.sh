#!/usr/bin/env bash
# Run the TICA toy example end to end. Takes about 20 s on one CPU core.
#
#   conda activate tica
#   cd example && bash run_example.sh
#
# Override the interpreter if you are not using the conda environment:
#   PYTHON=/path/to/python bash run_example.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON=python3
    else
        echo "No python found. Activate the environment first:" >&2
        echo "    conda env create -f ../environment.yml   # once" >&2
        echo "    conda activate tica" >&2
        exit 1
    fi
fi

if ! "$PYTHON" -c "import numpy, pandas, torch, yaml" 2>/dev/null; then
    echo "$PYTHON is missing one of numpy / pandas / torch / pyyaml." >&2
    echo "Activate the TICA environment (conda activate tica), or set PYTHON." >&2
    exit 1
fi

if [ ! -f data/openness.bed ]; then
    echo "toy data missing; regenerating..."
    "$PYTHON" make_toy_data.py
fi

"$PYTHON" run_example.py --config config.toy.yaml "$@"
