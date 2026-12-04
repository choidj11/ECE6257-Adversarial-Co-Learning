# Source from a Slurm launcher after env.sh. Prefer a shared Scratch environment.
module load python/3.11.9
if [[ -n "${LFM_GRPO_PYTHON:-}" ]]; then
    grpo_python="$LFM_GRPO_PYTHON"
elif [[ -x "$PROJECT_ROOT/.venv-grpo/bin/python" ]]; then
    grpo_python="$PROJECT_ROOT/.venv-grpo/bin/python"
else
    grpo_python=/tmp/lfm-grpo-env/bin/python
    if [[ ! -x "$grpo_python" ]]; then
        archive="$PROJECT_ROOT/envs/lfm-grpo-env.tar.zst"
        if [[ ! -r "$archive" ]]; then
            printf 'GRPO runtime missing. Expected %s or %s. Set LFM_GRPO_PYTHON to use another shared interpreter.\n' \
                "$PROJECT_ROOT/.venv-grpo/bin/python" "$archive" >&2
            return 1
        fi
        t0=$SECONDS
        zstd -dc "$archive" | tar -C /tmp -xf -
        echo "env extracted in $((SECONDS - t0)) s"
    fi
fi

if [[ ! -x "$grpo_python" ]]; then
    printf 'GRPO Python is unavailable at %s\n' "$grpo_python" >&2
    return 1
fi
printf 'GRPO Python: %s\n' "$grpo_python"
