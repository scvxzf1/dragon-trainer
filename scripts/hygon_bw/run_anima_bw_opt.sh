#!/usr/bin/env bash
# Anima, Hygon BW (gfx936)

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1
case ${MODE:-speed} in
    speed) profile=anima ;;
    gckpt) profile=anima-gckpt ;;
    *) printf '未知 Anima MODE=%q，可选 speed|gckpt。\n' "$MODE" >&2; exit 2 ;;
esac
source "$script_dir/hygon_bw_env.sh" "$profile" || exit $?

model_args=(
    --model_family anima --train_batch_size "${BS:-2}"
    --jetfire_mode bidirectional_int8 --jetfire_scope main_blocks
    --dit_triton_fusion norm,act,rope
)
if [[ $profile == anima-gckpt ]]; then
    model_args+=(--gradient_checkpointing)
fi
_dragon_bw_train "$root" 1e-4 'speed|gckpt' \
    'BS=2，gckpt 启用梯度重算，可用 CACHE_WT=0 关闭预转置缓存。' model_args "$@"
