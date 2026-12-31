#!/usr/bin/env bash
# Source to apply a profile to this shell, or execute to print Bash exports.

_dragon_bw_profile() {
    local profile=$1 enabled=1 moss=0 wt=0 situ_quant=0 key
    local backend=rocblas lora_variant=v4_lds16 rope_variant=v3 situ_variant=off
    case "$profile" in
        moss)        moss=1; situ_quant=1 ;;
        moss-wt)     moss=1; situ_quant=1; wt=1 ;;
        moss-gckpt)  moss=1 ;;
        anima)       wt=1 ;;
        anima-gckpt)
            # Do not inherit a zero left by a different sourced profile.
            case ${DRAGON_BW_PROFILE:-} in
                moss|moss-gckpt|off) wt=1 ;;
                *) wt=${DRAGON_BW_INT8_CACHE_WT:-1} ;;
            esac
            wt=${CACHE_WT:-$wt}
            if [[ $wt != 0 && $wt != 1 ]]; then
                printf 'anima-gckpt 的 CACHE_WT 必须为 0 或 1。\n' >&2
                return 2
            fi
            ;;
        off) enabled=0; backend=off; lora_variant=off; rope_variant=off ;;
        *)
            printf '未知 BW 档位 %q，可选 moss|moss-wt|moss-gckpt|anima|anima-gckpt|off。\n' "$profile" >&2
            return 2
            ;;
    esac
    if (( moss )); then
        situ_variant=v4
    fi

    local -A values=(
        [DRAGON_BW_PROFILE]=$profile
        [DRAGON_HIP_WARP_TUNE]=$enabled
        [DRAGON_DIT_TRITON_HIP_WAVE64]=$enabled
        [DRAGON_HIP_FA2_CUSTOMOP]=$enabled
        [DRAGON_BW_INT8_BACKEND]=$backend
        [DRAGON_BW_INT8_CACHE_WT]=$wt
        [DRAGON_BW_INT8_FUSE_LORA]=$enabled
        [DRAGON_BW_INT8_FUSE_LORA_BWD]=$enabled
        [DRAGON_BW_HIP_LORA_FWD_VARIANT]=$lora_variant
        [DRAGON_BW_HIP_LORA_BWD_VARIANT]=$lora_variant
        [DRAGON_BW_HIP_FUSE_ROPE]=$enabled
        [DRAGON_BW_HIP_ROPE_VARIANT]=$rope_variant
        [DRAGON_MOSS_HIP_TRITON_FUSION]=$moss
        [DRAGON_BW_HIP_FUSE_SITU]=$moss
        [DRAGON_BW_HIP_SITU_VARIANT]=$situ_variant
        [DRAGON_BW_HIP_FUSE_SITU_QUANT]=$situ_quant
        [DRAGON_BW_HIP_FUSE_RESIDUAL]=$moss
        [DRAGON_BW_HIP_FUSE_NORM_QUANT]=$moss
        [DRAGON_BW_HIP_SHARE_QKV_QUANT]=$moss
    )
    if (( moss )); then
        # --moss_triton_fusion off still consults this legacy override.
        values[MOSS_TRITON_FUSION]=off
    elif [[ $profile == off ]]; then
        for key in "${!DRAGON_BW_@}"; do
            values[$key]=${values[$key]-}
        done
    fi

    for key in "${!values[@]}"; do
        if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
            printf 'export %s=%q\n' "$key" "${values[$key]}"
        else
            export "$key=${values[$key]}" || return 1
        fi
    done
}

# Shared by the two launchers. Keep arrays intact, including paths with spaces.
_dragon_bw_train() {
    local root=$1 default_lr=$2 modes=$3 mode_help=$4
    local -n family_args=$5
    shift 5
    local dry=${DRY_RUN:-0} tlora=${TLORA:-0} py=${PY:-} rank=${RANK:-16}
    local dit=${DIT:-} te=${TE:-} vae=${VAE:-} dataset=${DATASET:-}
    local -a extra=() cli=() cmd
    local arg value i
    while (( $# )); do
        case $1 in
            --dry-run) dry=1 ;;
            -h|--help)
                printf '用法：%s [--dry-run] [train.py 参数...]\n' "${0##*/}"
                printf 'MODE=%s（默认 speed），LR=%s。%s\n' "$modes" "$default_lr" "$mode_help"
                printf '%s\n' \
                    '必填 DIT、TE、VAE、DATASET（已预处理的数据集 TOML/JSON）。' \
                    '可选 PY、OUT_DIR、OUT_NAME、STEPS=1000、SAVE_EVERY=500、RANK=16、ALPHA 默认跟随 rank。' \
                    'DRY_RUN=1 仅打印。TLORA=1 关闭 LoRA16 融合。EXTRA_ARGS 以空白分词，命令行参数最后生效。' \
                    'BW INT8 建议 eager。传入训练 TOML 时请确认 torch_compile=false。'
                return 0 ;;
            --) shift; cli+=("$@"); break ;;
            *) cli+=("$1") ;;
        esac
        shift
    done
    if [[ -n ${EXTRA_ARGS:-} ]]; then
        read -r -a extra <<< "${EXTRA_ARGS//$'\n'/ }"
    fi
    extra+=("${cli[@]}")

    # Validate the effective input paths and rank, including last-flag-wins overrides.
    for i in "${!extra[@]}"; do
        arg=${extra[i]}
        value=${extra[i+1]-}
        if [[ $arg == *=* ]]; then value=${arg#*=}; fi
        case ${arg%%=*} in
            --pretrained_model_name_or_path) dit=$value ;;
            --qwen3) te=$value ;;
            --vae) vae=$value ;;
            --dataset_config) dataset=$value ;;
            --network_dim) rank=$value ;;
            --method) if [[ $value == tlora ]]; then tlora=1; fi ;;
        esac
        if [[ ${arg,,} =~ (^|[^[:alnum:]_])use_timestep_mask=(true|1|on|yes)($|[^[:alnum:]_]) ]]; then
            tlora=1
        fi
    done
    if [[ $dry != 1 ]]; then
        for arg in dit te vae dataset; do
            if [[ -z ${!arg} || ! -e ${!arg} ]]; then
                printf '%s 未设置或路径不存在：%q。请提供 DIT、TE、VAE、DATASET。\n' "${arg^^}" "${!arg}" >&2
                return 2
            fi
        done
        if [[ ! -f $dataset ]]; then
            printf 'DATASET 应为数据集配置文件（TOML/JSON）：%q\n' "$dataset" >&2
            return 2
        fi
    fi
    if [[ $tlora == 1 ]]; then
        export DRAGON_BW_INT8_FUSE_LORA=0
        printf 'T-LoRA 时间步掩码保护：DRAGON_BW_INT8_FUSE_LORA=0。\n' >&2
    fi
    if [[ $rank != 16 ]]; then
        printf 'rank=%s 的层自动跳过 LoRA16 融合尾声。\n' "$rank" >&2
    fi
    printf 'BW INT8 建议 eager，若传入训练 TOML 请确认 torch_compile=false。\n' >&2
    if [[ -z $py ]]; then
        py=python3
        if [[ -x $root/.venv/bin/python ]]; then py=$root/.venv/bin/python; fi
    fi
    cmd=("$py" "$root/train.py" "${family_args[@]}"
        --pretrained_model_name_or_path "${dit:-<DIT>}" --qwen3 "${te:-<TE>}"
        --vae "${vae:-<VAE>}" --dataset_config "${dataset:-<DATASET>}"
        --network_module networks.lora_anima --network_train_unet_only
        --network_dim "$rank" --network_alpha "${ALPHA:-$rank}"
        --base_compute w8a8_jetfire --attn_mode flash --mixed_precision bf16
        --max_train_steps "${STEPS:-1000}" --save_every_n_steps "${SAVE_EVERY:-500}"
        --learning_rate "${LR:-$default_lr}" --output_dir "${OUT_DIR:-$root/output/hygon_bw}"
        --output_name "${OUT_NAME:-$DRAGON_BW_PROFILE}" "${extra[@]}")
    if [[ $dry == 1 ]]; then
        printf '# DRAGON_BW_PROFILE=%s DRAGON_BW_INT8_CACHE_WT=%s DRAGON_BW_HIP_FUSE_SITU_QUANT=%s DRAGON_BW_INT8_FUSE_LORA=%s\n' \
            "$DRAGON_BW_PROFILE" "$DRAGON_BW_INT8_CACHE_WT" "$DRAGON_BW_HIP_FUSE_SITU_QUANT" "$DRAGON_BW_INT8_FUSE_LORA"
        printf '%q' "${cmd[0]}"
        for arg in "${cmd[@]:1}"; do
            if [[ $arg =~ ^[[:alnum:]_.,:/+=-]+$ ]]; then printf ' %s' "$arg"; else printf ' %q' "$arg"; fi
        done
        printf '\n'
        return 0
    fi
    exec "${cmd[@]}"
}

_dragon_bw_profile "${1:-${DRAGON_BW_PROFILE:-moss}}"
