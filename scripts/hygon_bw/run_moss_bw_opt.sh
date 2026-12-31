#!/usr/bin/env bash
# MOSS-Image, Hygon BW (gfx936)

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1
case ${MODE:-speed} in
    speed) profile=moss ;;
    wt)    profile=moss-wt ;;
    gckpt) profile=moss-gckpt ;;
    *) printf '未知 MOSS MODE=%q，可选 speed|wt|gckpt。\n' "$MODE" >&2; exit 2 ;;
esac
source "$script_dir/hygon_bw_env.sh" "$profile" || exit $?

# Keep the MOSS-specific mode off so resolve_moss_fusion_args preserves RoPE.
model_args=(
    --model_family moss_image --train_batch_size 1
    --moss_triton_fusion off --dit_triton_fusion all
    --moss_te_quantization bf16 --moss_compute_profile bf16
    --timestep_sampling logit_normal --discrete_flow_shift 1.0
    --weighting_scheme none --loss_type l2
)
if [[ $profile == moss-gckpt ]]; then
    model_args+=(--gradient_checkpointing)
fi
_dragon_bw_train "$root" 5e-5 'speed|wt|gckpt' \
    'wt 缓存预转置权重，gckpt 启用梯度重算。' model_args "$@"
