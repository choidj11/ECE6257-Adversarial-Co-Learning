#!/usr/bin/env bash
# Install the LFM3 batched GRPO runtime on shared Scratch.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
module load python/3.11.9

runtime="$PROJECT_ROOT/.venv-grpo"
if [[ ! -x "$runtime/bin/python" ]]; then
    python3 -m venv "$runtime"
fi

"$runtime/bin/python" -m pip install --index-url https://pypi.org/simple \
    vllm==0.34.0 torch==2.14.0 transformers==5.22.2 trl==1.18.2 \
    pyarrow==26.0.1 sandbox-fusion==0.3.7
"$runtime/bin/python" -m pip check
"$runtime/bin/python" -c 'import pyarrow, sandbox_fusion, torch, transformers, vllm; print("GRPO runtime imports passed:", torch.__version__, transformers.__version__, vllm.__version__)'
