#!/usr/bin/env bash
# Submit one full-KodCode code-only final run with exactly one retained checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh

output=artifacts/final-code-full-2026-12-05
train=artifacts/study/train_full.parquet
test -s "$train"
if [[ -e "$output" ]]; then
    printf 'Refusing to reuse output: %s\n' "$output" >&2
    exit 1
fi
# The initial save is about 39 GiB; keep four GiB of room for logs and variance.
python3 scripts/check_quota.py --min-free-gib 43 --min-free-files 20000

common=(
    --output "$output" --train-file "$train"
    --problems 9684 --rollout-n 8 --problems-per-step 6 --max-steps 1614
    --lr 1e-6 --beta 0.001 --max-completion-length 1024
    --eval-every 100 --save-at 800,1614 --keep 1
    --tester-context code --tester-target-weight 0 --micro-batch 2
)
mkdir -p "$output"
python3 - "$output" "$train" "${common[@]}" <<'PY'
import datetime, hashlib, json, pathlib, subprocess, sys

output, train = map(pathlib.Path, sys.argv[1:3])
def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

paths = [train, pathlib.Path('models/LFM3-1.7B/model.safetensors'),
         pathlib.Path('scripts/lfm_dual_grpo_llm.py'),
         pathlib.Path('scripts/lfm_dual_grpo_direct.sbatch'),
         pathlib.Path('scripts/runtime_tester_context.py'),
         pathlib.Path('scripts/execution_feedback.py'),
         pathlib.Path('scripts/profile_probe.py')]
manifest = {
    'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'selected_recipe': 'code-only tester context; grid-mean reward, target weight 0',
    'selection_evidence': 'RUNTIME_CONTROL_STATUS.md corrected 542-task results and LFM3_RUNTIME_V9_COMPARISON_GAP.md',
    'seed': 42, 'dataset_rows': 9684, 'rollout_n': 8,
    'problems_per_step': 6, 'max_steps': 1614, 'micro_batch': 2,
    'training_argv': ['scripts/lfm_dual_grpo_llm.py', *sys.argv[3:]],
    'checkpoint_policy': 'one complete checkpoint retained; step 800 is overwritten at final step 1614',
    'file_sha256': {str(path): digest(path) for path in paths},
}
(output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
"$PROJECT_ROOT/.venv-grpo/bin/python" - "$output" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

packages = sorted((d.metadata['Name'], d.version) for d in metadata.distributions()
                  if d.metadata.get('Name'))
(Path(sys.argv[1]) / 'package_versions.json').write_text(
    json.dumps(packages, indent=2) + '\n')
PY

# Both jobs use the same ckpt directory. The low-space save routine removes
# step 800 before writing step 1614, so only one complete checkpoint remains.
first=$(sbatch --parsable --time=14:00:00 \
    --export=ALL,A1_LOW_SPACE_CKPT=1,A1_MIN_FREE_GIB=43 \
    scripts/lfm_dual_grpo_direct.sbatch "${common[@]}" --stop-after-step 800)
first=${first%%;*}
second=$(sbatch --parsable --time=14:00:00 --dependency="afterok:$first" \
    --export=ALL,A1_LOW_SPACE_CKPT=1,A1_MIN_FREE_GIB=3 \
    scripts/lfm_dual_grpo_direct.sbatch "${common[@]}")
second=${second%%;*}
python3 - "$output" "$first" "$second" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'run_manifest.json'
data = json.loads(p.read_text())
data['slurm_jobs'] = {'through_800': sys.argv[2], 'through_1614': sys.argv[3]}
p.write_text(json.dumps(data, indent=2) + '\n')
PY
printf 'First job: %s\nFinal job: %s\nOutput: %s\n' "$first" "$second" "$output"
