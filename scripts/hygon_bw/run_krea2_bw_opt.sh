#!/usr/bin/env bash
# Single-card Krea-2 P2 LoRA baselines, Hygon BW (gfx936).
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1

die() {
    printf '%s\n' "$1" >&2
    exit 2
}

dry=${DRY_RUN:-0}
EXTRA_TRAIN_ARGS=()
while (( $# )); do
    case "$1" in
        --dry-run) dry=1 ;;
        -h|--help)
            printf '用法：%s [--dry-run] [--] [train.py 额外参数...]\n' "${0##*/}"
            printf '%s\n' \
                'MODE=bf16 (B0) | bf16-fuse (B1) | int8 (B2)，默认 bf16。' \
                'int8 默认 JETFIRE_SCOPE=all、DRAGON_BW_INT8_SKIP=""、CACHE_WT=0（变长桶防 OOM；仅严格 <=1MP 固定桶可试 CACHE_WT=1）。' \
                'STEPS=50 BS=1 GCKPT=1 CACHE_WT=0 LR=2e-4 SEED=936 ATTN_MODE=flash（64 GiB 高吞吐可设 GCKPT=0，居中甜点可设 GCKPT=0 并透传 --selective_checkpoint every_other）。' \
                'DATASET 默认 /tmp/caches/krea2/dataset.toml，须提前完成 latent 和 TE 缓存。' \
                '可覆盖 DIT、TE、VAE、CACHE_DIR、JETFIRE_SCOPE、DRAGON_BW_INT8_SKIP、RUN_NAME、RUN_ROOT、TMP_ROOT、PY。' \
                'DRY_RUN=1 或 --dry-run 仅打印，其余参数原样透传到 train.py 末尾；正式运行须使用新 RUN_NAME。'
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

mode=${MODE:-bf16}
steps=${STEPS:-50}
bs=${BS:-1}
gckpt=${GCKPT:-1}
wt=${CACHE_WT:-0}
attn=${ATTN_MODE:-flash}
jetfire_scope=${JETFIRE_SCOPE:-all}
int8_skip=${DRAGON_BW_INT8_SKIP:-}
[[ $steps =~ ^[1-9][0-9]*$ && $bs =~ ^[1-9][0-9]*$ ]] || die 'STEPS、BS 必须为正整数。'
[[ $dry$gckpt$wt =~ ^[01]{3}$ ]] || die 'DRY_RUN、GCKPT、CACHE_WT 必须为 0 或 1。'
[[ $attn == flash || $attn == torch ]] || die 'ATTN_MODE 仅支持 flash 或 torch。'
[[ $jetfire_scope == all || $jetfire_scope == main_blocks || $jetfire_scope == mlp ]] ||
    die 'JETFIRE_SCOPE 仅支持 all、main_blocks 或 mlp。'

# Clear inherited Anima/MOSS flags. Krea uses its own 2x2 RoPE path.
source "$script_dir/hygon_bw_env.sh" off || exit $?
export ANIMA_EXPANDABLE_SEGMENTS=0 DRAGON_HIP_FA2_CUSTOMOP=1
export DRAGON_HIP_WARP_TUNE=1 DRAGON_DIT_TRITON_HIP_WAVE64=1
export DRAGON_JETFIRE_K128_BLOCKS="" DRAGON_BW_INT8_SKIP=""
export KREA2_PP_SIMPLIFY=0 KREA2_PP_MLP_CHUNKS=8 KREA2_PP_MLP_CKPT=1
base=bf16
fusion=norm,act,rope
quant_args=()
case $mode in
    bf16) arm=B0; fusion=off ;;
    bf16-fuse) arm=B1 ;;
    int8)
        arm=B2
        base=w8a8_jetfire
        export DRAGON_BW_INT8_BACKEND=rocblas DRAGON_BW_INT8_CACHE_WT="$wt"
        export DRAGON_BW_INT8_FUSE_LORA=1 DRAGON_BW_INT8_FUSE_LORA_BWD=1
        export DRAGON_BW_HIP_LORA_FWD_VARIANT=v4_lds16 DRAGON_BW_HIP_LORA_BWD_VARIANT=v4_lds16
        export DRAGON_BW_INT8_SKIP="$int8_skip"
        quant_args=(--jetfire_mode bidirectional_int8 --jetfire_scope "$jetfire_scope"
                    --no-jetfire_fused_nonlinear --no-jetfire_stochastic_rounding) ;;
    *) die "未知 MODE=$mode，可选 bf16|bf16-fuse|int8。" ;;
esac
export DRAGON_DIT_TRITON_FUSION="$fusion"

name=${RUN_NAME:-krea2_${arm}_$(date -u +%Y%m%dT%H%M%SZ)_$$}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die 'RUN_NAME 必须为单个安全目录名。'
run_dir=${RUN_ROOT:-/root/private_data/dragon-dtk/runs}/$name
scratch=${TMP_ROOT:-/tmp/runs}/$name
cache=${CACHE_DIR:-/tmp/caches/krea2}
dataset=${DATASET:-$cache/dataset.toml}
dit=${DIT:-/tmp/models/krea2/diffusion_models/krea2_raw_bf16.safetensors}
te=${TE:-/tmp/models/krea2/text_encoders/qwen3vl_4b_bf16.safetensors}
vae=${VAE:-/tmp/models/krea2/vae/qwen_image_vae.safetensors}
py=${PY:-python3}
if [[ -z ${PY:-} && -x $root/.venv/bin/python ]]; then py=$root/.venv/bin/python; fi

# CLI only. --method krea2_lora would turn on the store_true compile flag.
cmd=("$py" "$root/train.py" --model_family krea2_raw
     --pretrained_model_name_or_path "$dit" --qwen3 "$te" --vae "$vae"
     --dataset_config "$dataset" --use_vae_cache --use_text_cache
     --network_module networks.lora_anima --network_train_unet_only
     --network_dim 16 --network_alpha 8 --lora_target_preset attn_mlp
     --network_args lora_fp32_compute=false use_timestep_mask=false
     --base_compute "$base" "${quant_args[@]}" --dit_triton_fusion "$fusion"
     --attn_mode "$attn" --mixed_precision bf16 --blocks_to_swap 0
     --train_batch_size "$bs" --max_train_steps "$steps" --seed "${SEED:-936}"
     --optimizer_type AdamW --learning_rate "${LR:-2e-4}"
     --output_dir "$scratch" --output_name "$name" --save_model_as safetensors
     --logging_dir "$run_dir/logs" --progress_jsonl "$run_dir/metrics.jsonl")
if [[ $gckpt == 1 ]]; then cmd+=(--gradient_checkpointing); fi
if (( ${#EXTRA_TRAIN_ARGS[@]} )); then cmd+=("${EXTRA_TRAIN_ARGS[@]}"); fi

print_plan() {
    printf '# MODE=%s ARM=%s RUN_NAME=%s torch_compile=false gradient_checkpointing=%s\n' \
        "$mode" "$arm" "$name" "$([[ $gckpt == 1 ]] && echo true || echo false)"
    printf '# RUN_DIR=%q TMPDIR=%q CACHE_DIR=%q\n' "$run_dir" "$scratch" "$cache"
    local key
    for key in ANIMA_EXPANDABLE_SEGMENTS DRAGON_HIP_FA2_CUSTOMOP \
               DRAGON_DIT_TRITON_FUSION DRAGON_BW_HIP_FUSE_ROPE DRAGON_BW_INT8_BACKEND \
               DRAGON_BW_INT8_SKIP DRAGON_BW_INT8_CACHE_WT DRAGON_BW_INT8_FUSE_LORA \
               DRAGON_BW_INT8_FUSE_LORA_BWD DRAGON_BW_HIP_LORA_{FWD,BWD}_VARIANT; do
        printf '# %s=%s\n' "$key" "${!key}"
    done
    printf '%q' "${cmd[0]}"
    local arg
    for arg in "${cmd[@]:1}"; do
        if [[ $arg =~ ^[[:alnum:]_.,:/+=-]+$ ]]; then printf ' %s' "$arg"; else printf ' %q' "$arg"; fi
    done
    printf '\n'
}
if [[ $dry == 1 ]]; then
    print_plan
    exit 0
fi

write_status() {
    printf '{"status":"%s","exit_code":%d,"run_name":"%s","mode":"%s","arm":"%s"}\n' \
        "$1" "$2" "$name" "$mode" "$arm" > "$run_dir/STATUS.json.tmp" &&
        mv -- "$run_dir/STATUS.json.tmp" "$run_dir/STATUS.json"
}

finish() {
    local rc=$?
    if (( rc == 0 )); then
        if write_status done 0 && touch "$run_dir/.READY"; then return 0; fi
        rc=1
    fi
    write_status failed "$rc" || printf '无法写入 STATUS.json\n' >&2
    exit "$rc"
}

# Claim a fresh run directory before installing the exit handler. Never reuse a ready run.
mkdir -p -- "$(dirname -- "$run_dir")" || exit 1
mkdir -- "$run_dir" || exit 1
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p -- "$(dirname -- "$scratch")" || exit 1
mkdir -- "$scratch" || exit 1
export TMPDIR="$scratch"
print_plan | tee "$run_dir/train.log" || exit 1
for path in "$dit" "$te" "$vae" "$dataset"; do
    [[ -f $path ]] || die "找不到输入文件：$path"
done
"${cmd[@]}" 2>&1 | tee -a "$run_dir/train.log"
codes=("${PIPESTATUS[@]}")
(( codes[0] == 0 )) || exit "${codes[0]}"
(( codes[1] == 0 )) || exit "${codes[1]}"
[[ -s $scratch/$name.safetensors ]] || die '训练未生成最终 LoRA。'
cp -- "$scratch/$name.safetensors" "$run_dir/" || exit 1
