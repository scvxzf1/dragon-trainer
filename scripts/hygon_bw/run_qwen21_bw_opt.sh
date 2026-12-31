#!/bin/bash
# Single selected BW, T2I LoRA16. Run on already preprocessed Qwen sidecars.
die() { printf '%s\n' "$*" >&2; exit 2; }

dry=${DRY_RUN:-0}
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1 ;;
        -h|--help)
            printf '%s\n' 'MODE=bf16|bf16-fuse|int8 STEPS=30 BS=1 GCKPT=1 run_qwen21_bw_opt.sh [--dry-run]' \
                '可选 RUN_NAME、IMAGE_DIR（已预处理图像目录）、PY、CACHE_WT=0|1、DRY_RUN=1。'
            exit 0 ;;
        *) die "未知参数 $arg" ;;
    esac
done

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
root=$(CDPATH= cd -- "$script_dir/../.." && pwd -P) || exit 1
mode=${MODE:-bf16}
steps=${STEPS:-30}
bs=${BS:-1}
wt=${CACHE_WT:-0}
[[ $dry =~ ^[01]$ && $wt =~ ^[01]$ ]] || die 'DRY_RUN 和 CACHE_WT 仅接受 0 或 1'
[[ $steps =~ ^[1-9][0-9]*$ && $bs =~ ^[1-9][0-9]*$ ]] || die 'STEPS 和 BS 应为正整数'
case ${GCKPT:-1} in
    1|true|on|full) checkpoint=true ;;
    0|false|off) checkpoint=false ;;
    *) die 'GCKPT 应为 0 或 1' ;;
esac

# Reset inherited MOSS/Anima switches. The shared launcher always selects Jetfire
# and execs train.py, so only reuse the environment reset here.
source "$script_dir/hygon_bw_env.sh" off || exit 1
export DRAGON_DIT_TRITON_FUSION=off DRAGON_JETFIRE_K128_BLOCKS="" DRAGON_BW_INT8_SKIP=""
export DRAGON_HIP_FA2_CUSTOMOP=1
base=bf16
projections=off
fusion=off
case "$mode" in
    bf16) arm=B0 ;;
    bf16-fuse)
        arm=B1
        # Explicit QKV + gate/up packing requires full checkpointing.
        if [[ $checkpoint == true ]]; then
            projections=all
        else
            fusion=pack
            printf 'B1 GCKPT=0 仅请求按资格打包，实际 QKV 覆盖需单独确认。\n' >&2
        fi ;;
    int8)
        arm=B2
        base=w8a8_jetfire
        export DRAGON_BW_INT8_BACKEND=rocblas DRAGON_BW_INT8_CACHE_WT="$wt"
        export DRAGON_BW_INT8_FUSE_LORA=1 DRAGON_BW_INT8_FUSE_LORA_BWD=1
        export DRAGON_BW_HIP_LORA_FWD_VARIANT=v4_lds16 DRAGON_BW_HIP_LORA_BWD_VARIANT=v4_lds16 ;;
    *) die 'MODE 应为 bf16、bf16-fuse 或 int8' ;;
esac

run_name=${RUN_NAME:-qwen21-$arm-$(date -u +%Y%m%dT%H%M%SZ)-$$}
[[ $run_name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die 'RUN_NAME 必须是单个安全目录名'
home_bw=/root/private_data/dragon-dtk
run_dir=$home_bw/runs/$run_name
out_dir=/tmp/runs/$run_name
cache_dir=/tmp/caches/qwen_image_2_1
model=/tmp/models/qwen_image_2_1/Qwen-Image-2.1
images=${IMAGE_DIR:-$home_bw/datasets/shiratama_92_1000/resized}
[[ $images == /* && $images != *"'"* && $images != *$'\n'* && $images != *$'\r'* ]] ||
    die 'IMAGE_DIR 须为不含单引号和换行的绝对路径'
py=${PY:-$home_bw/venv/bin/python}

# --torch_compile is store_true. Use a standalone TOML with no preset inheritance.
train_config() {
    printf '%s\n' 'torch_compile=false' 'auto_block_swap=false' "gradient_checkpointing=$checkpoint" \
        'jetfire_fused_nonlinear=false' 'jetfire_stochastic_rounding=false'
}
dataset_config() {
    printf '%s\n' '[[datasets]]' "batch_size=$bs" 'caption_extension=".txt"' \
        '[[datasets.subsets]]' "image_dir='$images'" "cache_dir='$cache_dir'" 'caption_dropout_rate=0.0'
}

cmd=("$py" "$root/train.py" --config_file "$run_dir/train.toml" --dataset_config "$run_dir/dataset.toml"
    --model_family qwen_image_2_1 --qwen_image_2_1_task t2i
    --pretrained_model_name_or_path "$model/transformer" --qwen3 "$model/text_encoder" --vae "$model/vae"
    --network_module networks.lora_anima --network_train_unet_only --network_dim 16 --network_alpha 16
    --lora_target_preset attn --attn_mode flash --mixed_precision bf16 --blocks_to_swap 0
    --selective_checkpoint off --base_compute "$base" --qwen_fused_projections "$projections"
    --dit_triton_fusion "$fusion" --jetfire_scope main_blocks --jetfire_mode bidirectional_int8
    --use_vae_cache --use_text_cache --caption_dropout_rate 0.0 --timestep_sampling uniform --weighting_scheme none
    --optimizer_type AdamW --learning_rate 1e-4 --lr_scheduler constant --seed 936
    --max_train_steps "$steps" --train_batch_size "$bs" --output_dir "$out_dir" --output_name "$run_name"
    --save_model_as safetensors --save_precision bf16 --progress_jsonl "$run_dir/progress.jsonl")

plan() {
    local key
    printf '# %s MODE=%s RUN_NAME=%s cfg_dropout=0\n' "$arm" "$mode" "$run_name"
    for key in DRAGON_BW_INT8_BACKEND DRAGON_BW_INT8_CACHE_WT DRAGON_BW_INT8_FUSE_LORA \
        DRAGON_BW_INT8_FUSE_LORA_BWD DRAGON_BW_HIP_LORA_FWD_VARIANT DRAGON_BW_HIP_LORA_BWD_VARIANT; do
        printf '%s=%s\n' "$key" "${!key}"
    done
    printf '# train.toml\n'
    train_config
    printf '# dataset.toml\n'
    dataset_config
    printf '# command\n'
    printf '%q' "${cmd[0]}"
    printf ' %q' "${cmd[@]:1}"
    printf '\n'
}
if [[ $dry == 1 ]]; then plan; exit 0; fi

# Claim fresh directories before writing any artifacts. Never reuse stale readiness.
mkdir -p -- "$home_bw/runs" || exit 1
mkdir -- "$run_dir" || die "不能新建运行目录 $run_dir"
write_status() {
    printf '{"status":"%s","exit_code":%d,"run_name":"%s","mode":"%s","arm":"%s"}\n' \
        "$1" "$2" "$run_name" "$mode" "$arm" > "$run_dir/STATUS.json.tmp" &&
        mv -- "$run_dir/STATUS.json.tmp" "$run_dir/STATUS.json"
}
finish() {
    local rc=$?
    if (( rc == 0 )); then
        write_status done 0 && touch "$run_dir/.READY" && return 0
        rc=1
    fi
    write_status failed "$rc" || printf '无法写入 STATUS.json\n' >&2
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

plan > "$run_dir/plan.txt" || exit 1
train_config > "$run_dir/train.toml" || exit 1
dataset_config > "$run_dir/dataset.toml" || exit 1
mkdir -p -- /tmp/runs && mkdir -- "$out_dir" || die "不能新建输出目录 $out_dir"
for component in transformer text_encoder vae; do
    [[ -f $model/$component/config.json ]] || die "缺少 $model/$component/config.json"
done
[[ -f $model/tokenizer/tokenizer_config.json || -f $model/text_encoder/tokenizer_config.json ||
   -f $model/text_encoder/tokenizer/tokenizer_config.json ]] || die '缺少本地 Qwen3-VL tokenizer_config.json'
[[ -d $images && -d $cache_dir ]] || die "请先预处理 $images 到 $cache_dir"
cd -- "$root" || exit 1
printf '%s\n' "训练日志 $run_dir/train.log"
"$py" - > "$run_dir/train.log" 2>&1 <<'PY' || exit $?
import torch
if not torch.version.hip or torch.cuda.device_count() != 1:
    raise SystemExit("Select one visible HIP device before training")
props = torch.cuda.get_device_properties(0)
if props.gcnArchName.split(":")[0] != "gfx936":
    raise SystemExit(f"Expected gfx936, got {props}")
print(torch.__version__, torch.version.hip, props)
PY
"${cmd[@]}" >> "$run_dir/train.log" 2>&1 || exit $?
# An interrupted trainer can exit normally. Require the final step and adapter.
adapter=$out_dir/$run_name.safetensors
"$py" - "$run_dir/progress.jsonl" "$steps" "$adapter" "$arm" <<'PY' || exit $?
import json
import sys
from pathlib import Path

from safetensors import safe_open

end = json.loads(Path(sys.argv[1]).read_text().strip().splitlines()[-1])
if end.get("ev") != "run_end" or end.get("status") != "ok" or end.get("final_step") != int(sys.argv[2]):
    raise SystemExit(f"Incomplete training run: {end}")
with safe_open(sys.argv[3], framework="pt", device="cpu") as checkpoint:
    metadata = checkpoint.metadata() or {}
    if not checkpoint.keys() or metadata.get("ss_model_family") != "qwen_image_2_1":
        raise SystemExit("Missing or unexpected LoRA checkpoint")
    if sys.argv[4] == "B2" and metadata.get("ss_jetfire_backend") != "bw_rocblas_rowwise":
        raise SystemExit("B2 did not use the BW rocBLAS backend")
PY
cp -- "$adapter" "$run_dir/" || exit 1
