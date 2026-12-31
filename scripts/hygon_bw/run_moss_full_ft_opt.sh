#!/usr/bin/env bash
# MOSS-Image 5.08B full fine-tuning, single Hygon BW (gfx936), Bash 4.3+.

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1

# Dense trainable weights must never inherit the frozen-base INT8/LoRA profile.
export ANIMA_EXPANDABLE_SEGMENTS=0
export DRAGON_DIT_TRITON_FUSION=norm,act,rope
export MOSS_TRITON_FUSION=off
export DRAGON_MOSS_HIP_TRITON_FUSION=1
export DRAGON_BW_INT8_BACKEND=off
export DRAGON_BW_HIP_SHARE_QKV_QUANT=0
export DRAGON_BW_INT8_FUSE_LORA=0
export DRAGON_BW_INT8_FUSE_LORA_BWD=0
export DRAGON_BW_HIP_FUSE_NORM_QUANT=0
export DRAGON_BW_HIP_FUSE_SITU_QUANT=0
export DRAGON_BW_HIP_FUSE_ROPE=1
export DRAGON_BW_HIP_ROPE_VARIANT=v3
export DRAGON_BW_HIP_FUSE_SITU=1
export DRAGON_BW_HIP_SITU_VARIANT=v4
export DRAGON_BW_HIP_FUSE_RESIDUAL=1
export DRAGON_HIP_FA2_CUSTOMOP=1
export DRAGON_HIP_WARP_TUNE=1
export DRAGON_DIT_TRITON_HIP_WAVE64=1

usage() {
    printf '用法：%s [--dry-run] [train_full_ft.py 参数...]\n' "${0##*/}"
    printf '%s\n' \
        'MODE=safe（默认，FP32 Adafactor 全重算）|muon-balanced（隔层重算）|muon-fast（无重算）。' \
        '提供 CACHE_DIR、DIT 或 RESUME、VAE 或 DATASET_CONFIG（TOML）。' \
        '可选 PY、OUT_DIR、OUT_NAME、STEPS=100、SAVE_EVERY=50、GRAD_ACCUM=4、LR=1e-5。' \
        'FREEZE_TEXT=1 冻结文本嵌入层，SAVE_STATE=1 保存续训状态，NO_VERIFY_EXPORT=1 跳过导出校验。' \
        'STAGE_CACHE=1 暂存到 STAGE_DIR（默认 /tmp/moss_full_ft_cache），非空目录直接复用。' \
        'DRY_RUN=1 仅打印。EXTRA_ARGS 以空白分词，命令行参数最后生效。'
}

die() {
    printf '%s\n' "$1" >&2
    exit 2
}

mode=${MODE-safe}
case $mode in
    safe)          optimizer=adafactor_fp32; checkpointing=full ;;
    muon-balanced) optimizer=muon_adamw; checkpointing=every_other ;;
    muon-fast)     optimizer=muon_adamw; checkpointing=off ;;
    *) die "未知 MODE=$mode，可选 safe|muon-balanced|muon-fast。" ;;
esac
case ${FREEZE_TEXT-1} in
    1) freeze=--freeze_text_embedder ;;
    0) freeze=--no_freeze_text_embedder ;;
    *) die 'FREEZE_TEXT 必须为 0 或 1。' ;;
esac
stage_cache=${STAGE_CACHE-0}
[[ $stage_cache == 0 || $stage_cache == 1 ]] || die 'STAGE_CACHE 必须为 0 或 1。'

dry=${DRY_RUN:-0}
dit=${DIT:-}
resume=${RESUME:-}
cache_dir=${CACHE_DIR:-}
vae=${VAE:-}
dataset_config=${DATASET_CONFIG:-}
args=()
if [[ -n ${EXTRA_ARGS:-} ]]; then
    read -r -a args <<< "${EXTRA_ARGS//$'\n'/ }"
fi
while (( $# )); do
    case $1 in
        --dry-run) dry=1 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; args+=("$@"); break ;;
        *) args+=("$1") ;;
    esac
    shift
done

# Consume path overrides once so a trailing --cache_dir cannot undo staging.
extra=()
for ((i=0; i<${#args[@]}; i++)); do
    arg=${args[i]}
    key=${arg%%=*}
    case $key in
        --dit|--resume|--cache_dir|--vae|--dataset_config|--optimizer)
            if [[ $arg == *=* ]]; then
                value=${arg#*=}
            else
                ((++i))
                value=${args[i]-}
                [[ $value != --* ]] || die "$key 缺少参数。"
            fi
            [[ -n $value ]] || die "$key 缺少参数。"
            case $key in
                --dit) dit=$value ;;
                --resume) resume=$value ;;
                --cache_dir) cache_dir=$value ;;
                --vae) vae=$value ;;
                --dataset_config) dataset_config=$value ;;
                --optimizer) optimizer=$value ;;
            esac ;;
        --freeze_text_embedder|--no_freeze_text_embedder) freeze=$arg ;;
        *) extra+=("$arg") ;;
    esac
done

if [[ $mode == muon-fast ]]; then
    printf 'muon-fast 在 4214 tokens 下 reserved 峰值达 60.13/64 GiB，序列更长建议切回 muon-balanced 或 safe。\n' >&2
fi
if [[ $dry != 1 ]]; then
    [[ -d $cache_dir ]] || die "CACHE_DIR 必须为已有目录：$cache_dir"
    [[ -n $dit || -n $resume ]] || die '请提供 DIT 或 RESUME。'
    [[ -n $vae || -n $dataset_config ]] || die '请提供 VAE 或 DATASET_CONFIG。'
    [[ -z $dit || -e $dit ]] || die "DIT 路径不存在：$dit"
    [[ -z $resume || -d $resume ]] || die "RESUME 必须为已有目录：$resume"
    [[ -z $vae || -e $vae ]] || die "VAE 路径不存在：$vae"
    [[ -z $dataset_config || -f $dataset_config ]] || die "DATASET_CONFIG 必须为已有文件：$dataset_config"
fi

stage_sidecars() {
    local source target first
    target=$(realpath -m -- "$stage_dir") || return 1
    if [[ -d $target ]]; then
        first=$(find "$target" -mindepth 1 -maxdepth 1 -print -quit) || return 1
        if [[ -n $first ]]; then
            printf '复用已有暂存目录 %q。若需刷新，请换新 STAGE_DIR 或手动清理。\n' "$stage_dir" >&2
            return 0
        fi
    fi
    source=$(realpath -- "$cache_dir") || return 1
    [[ $target != "$source" && $target != "${source%/}"/* ]] || die '不能将缓存复制到自身或其子目录，请更换 STAGE_DIR。'
    mkdir -p -- "$stage_dir" || return 1
    printf '暂存缓存 %q -> %q\n' "$cache_dir" "$stage_dir" >&2
    if command -v rsync >/dev/null 2>&1; then
        rsync -a -- "$source/" "$target/"
    else
        cp -a -- "$source/." "$target/"
    fi
}

if [[ $stage_cache == 1 ]]; then
    stage_dir=${STAGE_DIR:-/tmp/moss_full_ft_cache}
    if [[ -n $dataset_config ]]; then
        printf 'STAGE_CACHE=1 时 TOML 的 cache_dir 须匹配暂存目录 %q。若写死了原路径，请改用临时 TOML、关闭 STAGE_CACHE 或仅传 --vae 并省略 TOML。\n' "$stage_dir" >&2
    fi
    if [[ $dry == 1 ]]; then
        printf '# STAGE_CACHE=1 %q -> %q\n' "${cache_dir:-<CACHE_DIR>}" "$stage_dir"
    elif ! stage_sidecars; then
        printf '暂存失败，未启动训练。重试前请换新 STAGE_DIR 或手动清理不完整的副本。\n' >&2
        exit 1
    fi
    cache_dir=$stage_dir
fi

py=${PY:-}
if [[ -z $py ]]; then
    py=python3
    if [[ -x $root/.venv/bin/python ]]; then py=$root/.venv/bin/python; fi
fi
cmd=("$py" "$root/scripts/moss_image/train_full_ft.py"
    --optimizer "$optimizer" --gradient_checkpointing "$checkpointing" --grad_accum "${GRAD_ACCUM:-4}"
    --dtype bf16 --attn_mode "${ATTN_MODE:-flash}" --batch_size 1 --max_token_length "${MAX_TOKEN_LENGTH:-4096}"
    --lr "${LR:-1e-5}" --weight_decay "${WEIGHT_DECAY:-0.01}" --max_grad_norm "${MAX_GRAD_NORM:-1.0}"
    --final_qk_norm_decay "${FINAL_QK_NORM_DECAY:-1e-3}" --timestep_sampling "${TIMESTEP_SAMPLING:-logit_normal}"
    --discrete_flow_shift "${DISCRETE_FLOW_SHIFT:-1.0}" --max_steps "${STEPS:-100}" --save_every "${SAVE_EVERY:-50}"
    --seed "${SEED:-936}" --device "${DEVICE:-cuda:0}" "$freeze"
    --output_dir "${OUT_DIR:-$root/output/hygon_bw_full_ft}" --output_name "${OUT_NAME:-moss_full_ft_${mode}}"
    --cache_dir "${cache_dir:-<CACHE_DIR>}")
if [[ $optimizer == muon_adamw ]]; then
    cmd+=(--momentum_dtype "${MOMENTUM_DTYPE:-bf16}" --muon_ns_steps "${MUON_NS_STEPS:-5}" --adamw_lr "${ADAMW_LR:-5e-6}")
fi
if [[ -n $dit || -z $resume ]]; then cmd+=(--dit "${dit:-<DIT>}"); fi
if [[ -n $resume ]]; then cmd+=(--resume "$resume"); fi
if [[ -n $vae || -z $dataset_config ]]; then cmd+=(--vae "${vae:-<VAE>}"); fi
if [[ -n $dataset_config ]]; then cmd+=(--dataset_config "$dataset_config"); fi
if [[ ${SAVE_STATE:-0} == 1 ]]; then cmd+=(--save_state); fi
if [[ ${NO_VERIFY_EXPORT:-0} == 1 ]]; then cmd+=(--no_verify_export); fi
cmd+=("${extra[@]}")

if [[ $dry == 1 ]]; then
    printf '# MODE=%s DRAGON_DIT_TRITON_FUSION=%s MOSS_TRITON_FUSION=%s DRAGON_BW_INT8_BACKEND=%s\n' \
        "$mode" "$DRAGON_DIT_TRITON_FUSION" "$MOSS_TRITON_FUSION" "$DRAGON_BW_INT8_BACKEND"
    printf '%q' "${cmd[0]}"
    printf ' %q' "${cmd[@]:1}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
