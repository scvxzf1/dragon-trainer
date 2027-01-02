#!/usr/bin/env bash
# Single-device Z-Image LoRA baselines on Hygon BW (gfx936).
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1
cd -- "$root" || exit 1

die() { printf '%s\n' "$*" >&2; exit 2; }
dry=${DRY_RUN:-0}
EXTRA_TRAIN_ARGS=()
while (( $# )); do
    case "$1" in
        --dry-run) dry=1 ;;
        -h|--help)
            printf '%s\n' \
                "用法  MODE=bf16|bf16-fuse|int8 ${0##*/} [--dry-run] [--] [train.py 额外参数...]" \
                '默认 B0 bf16，STEPS=20 BS=1 GCKPT=1 CACHE_WT=0 ATTN_MODE=flash SEED=936（64 GiB 高吞吐可设 GCKPT=0）。' \
                '固定启用 ANIMA_EXPANDABLE_SEGMENTS=0 与 DRAGON_HIP_FA2_CUSTOMOP=1。' \
                'IMAGE_DIR 指向预处理对应的图像目录，可覆盖 MODEL_ROOT、CACHE_DIR、RUNS_ROOT、TMP_RUNS_ROOT、PY、RUN_NAME。' \
                'RUN_NAME 必须为新目录名。DRY_RUN=1 或 --dry-run 只显示配置和命令，其余参数原样透传到 train.py 末尾。'
            exit 0 ;;
        --)
            shift
            EXTRA_TRAIN_ARGS+=("$@")
            break ;;
        *)
            EXTRA_TRAIN_ARGS+=("$1") ;;
    esac
    shift
done

MODE=${MODE:-bf16}
STEPS=${STEPS:-20}
BS=${BS:-1}
SEED=${SEED:-936}
ATTN_MODE=${ATTN_MODE:-flash}
CACHE_WT=${CACHE_WT:-0}
RUN_NAME=${RUN_NAME:-z_image_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$}
[[ $RUN_NAME =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die 'RUN_NAME 必须是单个安全目录名'
[[ $STEPS =~ ^[1-9][0-9]*$ && $BS =~ ^[1-9][0-9]*$ ]] || die 'STEPS 和 BS 必须为正整数'
[[ $dry =~ ^[01]$ && $CACHE_WT =~ ^[01]$ ]] || die 'DRY_RUN 和 CACHE_WT 只接受 0 或 1'
[[ $ATTN_MODE == flash || $ATTN_MODE == torch ]] || die 'ATTN_MODE 只接受 flash 或 torch'
case ${GCKPT:-1} in
    1|full|true) gckpt=1 ;;
    0|off|false) gckpt=0 ;;
    *) die 'GCKPT 只接受 0/1、off/full 或 false/true' ;;
esac

# Clear inherited Anima/MOSS overrides, including the split-half HIP RoPE path.
source "$script_dir/hygon_bw_env.sh" off || exit $?
export ANIMA_EXPANDABLE_SEGMENTS=0 DRAGON_HIP_FA2_CUSTOMOP=1
export DRAGON_JETFIRE_K128_BLOCKS="" DRAGON_BW_INT8_SKIP=""
base=bf16
fusion=norm,act,rope
case $MODE in
    bf16) arm=B0; fusion=off ;;
    bf16-fuse) arm=B1 ;;
    int8)
        arm=B2
        base=w8a8_jetfire
        export DRAGON_BW_INT8_BACKEND=rocblas DRAGON_BW_INT8_CACHE_WT="$CACHE_WT"
        export DRAGON_BW_INT8_FUSE_LORA=1 DRAGON_BW_INT8_FUSE_LORA_BWD=1
        export DRAGON_BW_HIP_LORA_FWD_VARIANT=v4_lds16 DRAGON_BW_HIP_LORA_BWD_VARIANT=v4_lds16
        ;;
    *) die 'MODE 只接受 bf16、bf16-fuse 或 int8' ;;
esac
export DRAGON_DIT_TRITON_FUSION="$fusion"
if [[ $fusion != off ]]; then
    export DRAGON_DIT_TRITON_HIP_WAVE64=1 DRAGON_HIP_WARP_TUNE=1
fi

model=${MODEL_ROOT:-/tmp/models/z_image/Z-Image}
cache=${CACHE_DIR:-/tmp/caches/z_image}
run_dir=${RUNS_ROOT:-/root/private_data/dragon-dtk/runs}/${RUN_NAME}
out_dir=${TMP_RUNS_ROOT:-/tmp/runs}/${RUN_NAME}
py=${PY:-/root/private_data/dragon-dtk/venv/bin/python}
if [[ -z ${PY:-} && ! -x $py ]]; then
    py=python3
    if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
fi

# Use only dataset geometry from the recipe. The store_true switches in
# train.py must stay absent for B0/eager and for GCKPT=0.
dataset_json() {
    "$py" - "$BS" "$cache" "${IMAGE_DIR:-}" <<'PY'
import json
import sys
import tomllib

with open("configs/methods/z_image_lora.toml", "rb") as f:
    dataset, = tomllib.load(f)["datasets"]
subset, = dataset["subsets"]
dataset["batch_size"] = int(sys.argv[1])
subset["cache_dir"] = sys.argv[2]
if sys.argv[3]:
    subset["image_dir"] = sys.argv[3]
print(json.dumps({"datasets": [dataset]}, ensure_ascii=False))
PY
}

cmd=("$py" -u "$root/train.py" --model_family z_image
    --pretrained_model_name_or_path "$model" --qwen3 "$model" --vae "$model"
    --dataset_config "$run_dir/dataset.json" --use_vae_cache --use_text_cache
    --network_module networks.lora_anima --network_train_unet_only
    --network_dim 16 --network_alpha 16 --lora_target_preset attn_mlp
    --optimizer_type AdamW --learning_rate 1e-4 --seed "$SEED"
    --train_batch_size "$BS" --max_train_steps "$STEPS" --mixed_precision bf16
    --attn_mode "$ATTN_MODE" --base_compute "$base" --dit_triton_fusion "$fusion"
    --blocks_to_swap 0 --selective_checkpoint off --caption_dropout_rate 0
    --timestep_sampling uniform --discrete_flow_shift 6.0 --weighting_scheme none --loss_type l2
    --output_dir "$out_dir" --output_name "$RUN_NAME" --save_model_as safetensors)
if [[ $gckpt == 1 ]]; then cmd+=(--gradient_checkpointing); fi
if [[ $arm == B2 ]]; then
    cmd+=(--jetfire_mode bidirectional_int8 --jetfire_scope main_blocks --no-jetfire_fused_nonlinear)
fi
if (( ${#EXTRA_TRAIN_ARGS[@]} )); then
    cmd+=("${EXTRA_TRAIN_ARGS[@]}")
fi

plan() {
    local arg
    printf '# %s MODE=%s STEPS=%s BS=%s GCKPT=%s torch_compile=false\n' "$arm" "$MODE" "$STEPS" "$BS" "$gckpt"
    printf '# RUN_DIR=%q OUT_DIR=%q CACHE_DIR=%q\n' "$run_dir" "$out_dir" "$cache"
    printf '# ANIMA_EXPANDABLE_SEGMENTS=%s DRAGON_HIP_FA2_CUSTOMOP=%s\n' \
        "$ANIMA_EXPANDABLE_SEGMENTS" "$DRAGON_HIP_FA2_CUSTOMOP"
    printf '# DRAGON_BW_INT8_BACKEND=%s DRAGON_BW_INT8_CACHE_WT=%s DRAGON_BW_INT8_FUSE_LORA=%s DRAGON_BW_INT8_FUSE_LORA_BWD=%s\n' \
        "$DRAGON_BW_INT8_BACKEND" "$DRAGON_BW_INT8_CACHE_WT" "$DRAGON_BW_INT8_FUSE_LORA" "$DRAGON_BW_INT8_FUSE_LORA_BWD"
    printf '# DRAGON_BW_HIP_LORA_FWD_VARIANT=%s DRAGON_BW_HIP_LORA_BWD_VARIANT=%s DRAGON_BW_HIP_FUSE_ROPE=%s\n' \
        "$DRAGON_BW_HIP_LORA_FWD_VARIANT" "$DRAGON_BW_HIP_LORA_BWD_VARIANT" "$DRAGON_BW_HIP_FUSE_ROPE"
    printf '%q' "${cmd[0]}"
    for arg in "${cmd[@]:1}"; do
        if [[ $arg =~ ^[[:alnum:]_.,:/+=-]+$ ]]; then printf ' %s' "$arg"; else printf ' %q' "$arg"; fi
    done
    printf '\n'
}
if [[ $dry == 1 ]]; then
    plan
    dataset_json
    exit $?
fi

write_status() {
    printf '{"status":"%s","exit_code":%d,"run_name":"%s","mode":"%s","arm":"%s"}\n' \
        "$1" "$2" "$RUN_NAME" "$MODE" "$arm" > "$run_dir/STATUS.json.tmp" &&
        mv -- "$run_dir/STATUS.json.tmp" "$run_dir/STATUS.json"
}
finish() {
    local code=$1
    if (( code == 0 )); then
        if write_status done 0 && touch -- "$run_dir/.READY"; then exit 0; fi
        code=1
    fi
    write_status failed "$code" || printf '无法写入 STATUS.json\n' >&2
    exit "$code"
}

# Never re-use a previous run or disturb its completion marker.
mkdir -p -- "${run_dir%/*}" && mkdir -- "$run_dir" || exit 1
trap 'finish "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
plan > "$run_dir/launch.txt" || exit 1
dataset_json > "$run_dir/dataset.json" || exit 1
[[ -d $model && -d $cache ]] || die "请先准备 Diffusers 模型 $model 和预处理缓存 $cache"
mkdir -p -- "${out_dir%/*}" && mkdir -- "$out_dir" || exit 1
"${cmd[@]}" 2>&1 | tee "$run_dir/train.log"
result=("${PIPESTATUS[@]}")
(( result[0] == 0 )) || exit "${result[0]}"
(( result[1] == 0 )) || exit "${result[1]}"
adapter="$out_dir/$RUN_NAME.safetensors"
[[ -s $adapter ]] || die "训练未生成 LoRA 文件 $adapter"
cp -- "$adapter" "$run_dir/" || exit 1
