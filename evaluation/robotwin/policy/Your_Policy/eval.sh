#!/usr/bin/env bash
set -euo pipefail
policy_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
policy_name=$(basename -- "$policy_dir")
export CUDA_VISIBLE_DEVICES="$5"
cd "$policy_dir/../.."
exec python script/eval_policy.py --config "policy/$policy_name/deploy_policy.yml" \
    --overrides --task_name "$1" --task_config "$2" --ckpt_setting "$3" \
    --seed "$4" --policy_name "$policy_name"
