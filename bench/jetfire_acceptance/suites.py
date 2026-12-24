"""Pure Jetfire schedules and train.py inputs. No device or filesystem access."""

from dataclasses import dataclass
from pathlib import Path

ANIMA = "anima_fusion_ortho"
COMPILE = "compile_smoke"
Z_PARITY = "z_image_w2_parity"
QUALITY = "four_family_quality_400"
SUITES = (ANIMA, COMPILE, Z_PARITY, QUALITY)
QWEN = "qwen_image_2_1"
KREA = "krea2_raw"
MOSS = "moss_image"
JET = "w8a8_jetfire"
SAVE_INTERVAL = 100
INPUT_KEYS = ("pretrained_model_name_or_path", "qwen3", "vae", "image_dir", "cache_dir")


@dataclass(frozen=True)
class Case:
    suite: str
    family: str
    arm: str
    base_compute: str = JET
    fused: bool = False
    sr: bool = False
    swap: int = 0

    @property
    def name(self):
        return f"{self.suite}/{self.family}/{self.arm}"

    @property
    def steps(self):
        return {ANIMA: 20, COMPILE: 5, Z_PARITY: 5, QUALITY: 400}[self.suite]

    @property
    def warmup(self):
        return 5 if self.suite == ANIMA else 2

    @property
    def size(self):
        return (896, 1184 if self.family == QWEN else 1200)

    def config(self, directory: Path, inputs: dict[str, str]) -> dict:
        """Standalone --config_file. Never inherit the routed lora.toml defaults."""
        compiled = self.suite == COMPILE
        config = dict(
            model_family=self.family,
            pretrained_model_name_or_path=inputs["pretrained_model_name_or_path"],
            qwen3=inputs["qwen3"],
            vae=inputs["vae"],
            dataset_config=str(directory / "dataset.toml"),
            output_dir=str(directory / "model"),
            output_name="probe",
            logging_dir=str(directory / "logs"),
            log_with="tensorboard",
            log_every_n_steps=1,
            save_model_as="safetensors",
            save_precision="bf16",
            seed=42,
            max_train_steps=self.steps,
            train_batch_size=1,
            max_data_loader_n_workers=0,
            persistent_data_loader_workers=False,
            use_vae_cache=True,
            use_text_cache=True,
            cache_llm_adapter_outputs=False,
            use_shuffled_caption_variants=False,
            caption_dropout_rate=0.0,
            masked_loss=False,
            sample_at_first=False,
            use_cmmd=False,
            network_module="networks.lora_anima",
            network_train_unet_only=True,
            network_dim=16,
            network_alpha=16,
            use_moe_style=False,
            route_per_layer=False,
            router_source="none",
            use_ortho=False,
            use_timestep_mask=False,
            optimizer_type="AdamW",
            optimizer_args=["fused=True"],
            lr_scheduler="constant",
            lr_warmup_steps=0,
            weighting_scheme="none",
            learning_rate=5e-5 if self.family == MOSS else 1e-4,
            timestep_sampling="sigmoid" if self.family in ("anima", KREA) else "uniform",
            discrete_flow_shift=6.0 if self.family == "z_image" else 1.0,
            attn_mode="torch" if self.family == MOSS else "flash",
            mixed_precision="bf16",
            base_compute=self.base_compute,
            gradient_checkpointing=True,
            selective_checkpoint="off",
            torch_compile=compiled,
            compile_dynamic_seq=compiled and self.family == QWEN,
            compile_seq_bands=False,
            compile_block_scope="all" if self.family == QWEN else "resident",
            compile_inductor_mode="default",
            blocks_to_swap=self.swap,
            auto_block_swap=False,
            block_swap_transfer_dtype="bf16",
        )
        if self.family == MOSS:
            config.update(moss_te_quantization="nf4", max_token_length=4096)
        if self.suite == QUALITY:
            config["save_every_n_steps"] = SAVE_INTERVAL
        return config

    def train_args(self, directory: Path) -> list[str]:
        # These switches are registered in cli_args.py but absent from the TOML presets.
        return [
            "--config_file", str(directory / "case.toml"), "--config-strict",
            "--progress_jsonl", str(directory / "progress.jsonl"),
            "--console_log_simple",
            "--dit_triton_fusion", "off" if self.suite == COMPILE else "auto",
            "--jetfire_scope", "main_blocks",
            "--jetfire_mode", "bidirectional_int8",
            "--jetfire_backward_scale", "fp32",
            "--jetfire_fused_nonlinear" if self.fused else "--no-jetfire_fused_nonlinear",
            "--jetfire_stochastic_rounding" if self.sr else "--no-jetfire_stochastic_rounding",
        ]


def dataset(inputs: dict[str, str]) -> dict:
    subset = dict(image_dir=inputs["image_dir"], cache_dir=inputs["cache_dir"], num_repeats=8)
    return {"datasets": [dict(batch_size=1, validation_split_num=0, subsets=[subset])]}


def cases(suite: str, *, include_bf16=False, swap3=True) -> list[Case]:
    if suite == "all":
        return [case for name in SUITES for case in cases(name, include_bf16=include_bf16, swap3=swap3)]
    if suite == ANIMA:
        schedule = [Case(ANIMA, "anima", arm, fused=arm.startswith("B"))
                    for arm in ("A1", "B1", "B2", "A2")]
        if include_bf16:
            schedule.append(Case(ANIMA, "anima", "C", "bf16"))
        return schedule
    if suite == COMPILE:
        return [Case(COMPILE, family, "resident") for family in (KREA, QWEN)]
    if suite == Z_PARITY:
        schedule = []
        for swap in ((0, 3) if swap3 else (0,)):
            schedule.extend([
                Case(Z_PARITY, "z_image", f"bf16_swap{swap}", "bf16", swap=swap),
                Case(Z_PARITY, "z_image", f"unfused_swap{swap}", swap=swap),
                Case(Z_PARITY, "z_image", f"fused_swap{swap}", fused=True, swap=swap),
            ])
        return schedule
    if suite == QUALITY:
        schedule = []
        for family in (KREA, "z_image", QWEN, MOSS):
            schedule.extend([
                Case(QUALITY, family, "bf16", "bf16"),
                Case(QUALITY, family, "jet", fused=True),
                Case(QUALITY, family, "jet_sr", fused=True, sr=True),
            ])
        return schedule
    raise ValueError(f"unknown suite: {suite}")
