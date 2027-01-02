"""WebUI form metadata retained independently of the removed desktop GUI."""

from __future__ import annotations

FIELD_HELP: dict[str, dict[str, str]] = {
    # Architecture
    "network_dim": {
        "en": "LoRA rank (dimension of low-rank matrices). Higher = more expressive but more VRAM. Typical: 8–64.",
        "ko": "LoRA 랭크 (저랭크 행렬의 차원). 높을수록 표현력이 좋지만 VRAM 사용량 증가. 일반적: 8–64.",
    },
    "network_alpha": {
        "en": "LoRA scaling factor. Effective scale = alpha / dim. When alpha == dim, scale is 1.0. Lower alpha = more conservative updates.",
        "ko": "LoRA 스케일링 계수. 실효 스케일 = alpha / dim. alpha == dim이면 1.0. 낮을수록 보수적 업데이트.",
    },
    "lora_target_preset": {
        "zh": "LoRA 注入范围预设：attn_mlp（默认，覆盖注意力与 MLP/FFN 主要权重）、attn（仅注意力，显存较轻）、all（额外纳入块内调制/门控层）。",
        "en": "LoRA target preset: attn_mlp (default, covers major attention and MLP/FFN weights), attn (attention only, lower VRAM), or all (also includes block modulation/gating layers).",
        "ko": "LoRA 주입 범위 프리셋입니다. attn_mlp(기본값, 주요 어텐션 및 MLP/FFN 가중치), attn(어텐션만, VRAM 절약), all(블록 조절/게이트 계층 추가)을 선택합니다.",
    },
    "network_module": {
        "en": "Python module path for the LoRA network implementation.",
        "ko": "LoRA 네트워크 구현의 Python 모듈 경로.",
    },
    "use_timestep_mask": {
        "en": "Enable T-LoRA during training. Set min_rank and alpha_rank_scale to control how the effective rank varies with the denoising timestep.",
        "ko": "학습 시 T-LoRA를 활성화합니다. min_rank와 alpha_rank_scale로 디노이징 타임스텝에 따른 유효 랭크 변화를 조정합니다.",
    },
    "timestep_mask_mode": {
        "en": "[Retired] The trainer ignores this legacy key. Use min_rank and alpha_rank_scale for T-LoRA.",
        "ko": "[사용 종료] 학습기는 이 이전 키를 무시합니다. T-LoRA에는 min_rank와 alpha_rank_scale을 사용하세요.",
    },
    "timestep_mask_at_inference": {
        "en": "[Retired] T-LoRA applies the timestep mask during training. The trainer ignores this legacy inference switch.",
        "ko": "[사용 종료] T-LoRA는 학습 시 타임스텝 마스크를 적용합니다. 학습기는 이 이전 추론 설정을 무시합니다.",
    },
    "use_ortho": {
        "en": "Enable OrthoLoRA: SVD-based orthogonal parameterization of the update matrix (linear layers only). Regularizes toward structured updates; saved as plain LoRA via thin SVD at checkpoint time.",
        "ko": "OrthoLoRA 활성화: 업데이트 행렬의 SVD 기반 직교 파라미터화 (선형 레이어 전용). 구조화된 업데이트로 정규화되며, 저장 시 thin SVD로 일반 LoRA로 변환.",
    },
    "use_lokr": {
        "en": "Enable LoKr (Low-Rank Kronecker Product): decomposes the weight delta as kron(W1, W2) and saves LyCORIS-compatible lokr_w1/lokr_w2 tensors.",
        "ko": "LoKr (Low-Rank Kronecker Product) 활성화: 가중치 델타를 kron(W1, W2)로 분해하고 LyCORIS 호환 lokr_w1/lokr_w2 텐서로 저장합니다.",
    },
    "lokr_factor": {
        "en": "LoKr Kronecker factor. W1 is factor×factor and W2 is (out/factor)×(in/factor). Default 8 works for common Anima DiT dimensions.",
        "ko": "LoKr Kronecker 인자. W1은 factor×factor, W2는 (out/factor)×(in/factor)입니다. 기본값 8은 일반적인 Anima DiT 차원에 맞습니다.",
    },
    "use_moe_style": {
        "en": "MoE expert layout: 'shared_A' (HydraLoRA — one shared lora_down + N per-expert lora_up heads), 'independent_A' (FeRA — N fully-independent down/up pairs), or false (no MoE). Produces a *_moe.safetensors sibling for router-live inference; requires cache_llm_adapter_outputs=true.",
        "ko": "MoE 전문가 레이아웃: 'shared_A' (HydraLoRA — 공유 lora_down + N개 전문가별 lora_up), 'independent_A' (FeRA — 독립적인 N쌍의 down/up), 또는 false (MoE 비활성화). 라우터-라이브 추론용 *_moe.safetensors 동반 파일 생성. cache_llm_adapter_outputs=true 필요.",
    },
    "route_per_layer": {
        "en": "If true, each layer owns its own router (per-layer routing). If false, a single network-level GlobalRouter broadcasts gate weights to every routed module.",
        "ko": "true이면 레이어별 라우터 사용 (per-layer routing). false이면 네트워크 전역 GlobalRouter 하나가 모든 라우팅 모듈에 게이트 가중치 브로드캐스트.",
    },
    "router_source": {
        "en": "Routing signal: 'sigma' (sinusoidal embedding of the denoising timestep), 'fei' (mean-pooled rank features from preceding LoRA modules), or 'pooled_text' (pooled T5 caption embedding).",
        "ko": "라우팅 신호: 'sigma' (디노이징 타임스텝의 sinusoidal 임베딩), 'fei' (선행 LoRA 모듈의 평균 풀링 랭크 특징), 또는 'pooled_text' (T5 캡션 풀링 임베딩).",
    },
    "num_experts": {
        "en": "HydraLoRA expert count. More experts = more capacity but more VRAM and slower training. Typical: 2–8.",
        "ko": "HydraLoRA 전문가 수. 많을수록 표현력 증가하지만 VRAM 사용량 증가 및 학습 속도 감소. 일반적: 2–8.",
    },
    "balance_loss_weight": {
        "en": "HydraLoRA load-balancing loss weight. Discourages router collapse onto a single expert. Typical: 0.01.",
        "ko": "HydraLoRA 부하 균형 손실 가중치. 라우터가 단일 전문가로 붕괴되는 것을 방지. 일반적: 0.01.",
    },
    "balance_loss_warmup_ratio": {
        "en": "Fraction of training steps to hold the balance loss at 0 before activating it. Lets the router specialize first, then switches the penalty on to stop further collapse of a diverged router. 0.0 disables the warmup. Typical: 0.3–0.5.",
        "ko": "밸런스 손실을 0으로 유지하는 학습 스텝 비율. 먼저 라우터가 전문화되도록 한 뒤 페널티를 활성화해 분화된 라우터의 추가 붕괴를 방지. 0.0 = 비활성화. 일반적: 0.3–0.5.",
    },
    "add_reft": {
        "en": "Enable ReFT: block-level residual-stream intervention (Wu et al. 2024). Adds R^T·(ΔW·h + b)·scale to each selected DiT block's output. Composes with any LoRA variant.",
        "ko": "ReFT 활성화: 블록 수준 잔차 스트림 개입 (Wu et al. 2024). 선택된 DiT 블록 출력에 R^T·(ΔW·h + b)·scale 추가. 모든 LoRA 변형과 함께 사용 가능.",
    },
    "reft_dim": {
        "en": "ReFT intervention rank — dimension of R and ΔW in each ReFTModule. Typical: 32–64.",
        "ko": "ReFT 개입 랭크 — 각 ReFTModule의 R 및 ΔW 차원. 일반적: 32–64.",
    },
    "reft_alpha": {
        "en": "ReFT scaling factor (effective scale = alpha / dim). Typical: same as reft_dim.",
        "ko": "ReFT 스케일링 계수 (실효 스케일 = alpha / dim). 일반적: reft_dim과 동일.",
    },
    "reft_layers": {
        "en": "Which DiT blocks receive ReFT modules. 'all', 'last_8', 'first_4', 'stride_2', or comma-separated indices like '3,7,11,15'.",
        "ko": "ReFT 모듈이 적용될 DiT 블록. 'all', 'last_8', 'first_4', 'stride_2', 또는 '3,7,11,15'와 같은 쉼표 구분 인덱스.",
    },
    "sigma_feature_dim": {
        "en": "Sinusoidal σ feature dimension fed into the σ-router bias MLP. Typical: 128.",
        "ko": "σ 라우터 바이어스 MLP에 입력되는 sinusoidal σ 특징 차원. 일반적: 128.",
    },
    "router_targets": {
        "en": "Regex over layer names — only matching Linears participate in routed adaptation (Hydra MoE leaves + σ / FEI feature concatenation share the same scope). Typical: '.*(mlp\\.layer[12])$' to confine MoE to the FFN sublayers.",
        "ko": "레이어 이름에 대한 정규식 — 일치하는 Linear만 라우팅된 적응에 참여 (Hydra MoE leaves + σ / FEI 특징 연결이 동일한 범위를 공유). 일반적: '.*(mlp\\.layer[12])$' — FFN 서브레이어로 MoE 제한.",
    },
    "per_bucket_balance_weight": {
        "en": "Extra per-σ-bucket load-balance penalty, scaled by balance_loss_weight. Encourages routing diversity within each timestep bucket. Typical: 0.3.",
        "ko": "σ 버킷별 추가 부하 균형 페널티, balance_loss_weight로 스케일. 각 타임스텝 버킷 내 라우팅 다양성 유도. 일반적: 0.3.",
    },
    "num_sigma_buckets": {
        "en": "Number of timestep buckets used for per-bucket balance accounting. Typical: 3 (low / mid / high noise).",
        "ko": "버킷별 균형 계산에 사용되는 타임스텝 버킷 수. 일반적: 3 (저/중/고 노이즈).",
    },
    "specialize_experts_by_sigma_buckets": {
        "en": "Hard-partition the expert pool into σ-bands: each timestep bucket only routes to its assigned experts. Forces specialization on top of the soft σ-router bias. Pairs with sigma_bucket_boundaries.",
        "ko": "전문가 풀을 σ-밴드로 하드 분할: 각 타임스텝 버킷은 할당된 전문가만 사용. 소프트 σ-라우터 바이어스 위에 강제 특화 부여. sigma_bucket_boundaries와 함께 사용.",
    },
    "sigma_bucket_boundaries": {
        "en": "Custom σ-bucket edges, length = num_sigma_buckets + 1, monotone 0.0 → 1.0. Defaults to uniform linspace(0, 1, N+1) when omitted. Example: [0.0, 0.5, 0.8, 1.0].",
        "ko": "사용자 지정 σ-버킷 경계, 길이 = num_sigma_buckets + 1, 0.0 → 1.0 단조 증가. 생략 시 uniform linspace(0, 1, N+1) 사용. 예: [0.0, 0.5, 0.8, 1.0].",
    },
    "network_args": {
        "en": "Extra kwargs passed to the network module. Pick a Variant to auto-fill.",
        "ko": "네트워크 모듈에 전달되는 추가 kwargs. Variant 선택으로 자동 채우기 가능.",
    },
    "min_rank": {
        "en": "Minimum active rank when T-LoRA timestep masking is enabled. At the lowest-noise timesteps, rank drops to this value.",
        "ko": "T-LoRA 타임스텝 마스킹 사용 시 최소 활성 랭크. 가장 낮은 노이즈에서 이 값까지 감소.",
    },
    "alpha_rank_scale": {
        "en": "Power-law exponent for the T-LoRA rank schedule. 1.0 is linear; >1 steeper (more capacity near high noise); <1 flatter.",
        "ko": "T-LoRA 랭크 스케줄의 멱함수 지수. 1.0은 선형, >1은 더 가파름(고노이즈 쪽 용량 증가), <1은 더 평탄.",
    },
    "network_train_unet_only": {
        "en": "Train only the DiT (U-Net). Text encoder weights are frozen. Recommended for most LoRA training.",
        "ko": "DiT(U-Net)만 학습. 텍스트 인코더 가중치는 동결. 대부분의 LoRA 학습에 권장.",
    },
    "network_weights": {
        "en": "Path to a pre-trained adapter checkpoint to warm-start from. Leave empty for plain LoRA training.",
        "ko": "워밍업으로 사용할 사전 학습 어댑터 체크포인트 경로. 일반 LoRA 학습 시에는 비워두세요.",
    },
    "dim_from_weights": {
        "en": "Read network_dim from the warm-start checkpoint instead of the form value. Set together with network_weights so rank matches the warm-start LoRA.",
        "ko": "network_dim을 폼 값 대신 워밍업 체크포인트에서 읽기. network_weights와 함께 설정하여 랭크를 워밍업 LoRA와 일치시킵니다.",
    },
    # Training
    "learning_rate": {
        "en": "Base learning rate for the optimizer. Typical: 1e-5 to 1e-4.",
        "ko": "옵티마이저 기본 학습률. 일반적: 1e-5 ~ 1e-4.",
    },
    "max_train_epochs": {
        "en": "Total training epochs. One epoch = one full pass through the dataset.",
        "ko": "총 학습 에폭 수. 1 에폭 = 데이터셋 전체를 1회 순회.",
    },
    "save_every_n_epochs": {
        "en": "Save a checkpoint every N epochs. Set equal to max_train_epochs to save only the final model.",
        "ko": "N 에폭마다 체크포인트 저장. max_train_epochs와 같게 설정하면 최종 모델만 저장.",
    },
    "checkpointing_epochs": {
        "en": "Save resumable training state every N epochs. State files are large; use a larger interval than save_every_n_epochs.",
        "ko": "N 에폭마다 학습 재개 상태 저장. 상태 파일이 크므로 save_every_n_epochs보다 큰 간격 권장.",
    },
    "gradient_accumulation_steps": {
        "en": "Accumulate gradients over N steps before updating. Effective batch size = batch_size × accumulation_steps.",
        "ko": "N 스텝 동안 그레이디언트 누적 후 업데이트. 실효 배치 크기 = batch_size × accumulation_steps.",
    },
    "use_shuffled_caption_variants": {
        "en": "Consume preprocessed caption-shuffle variants from the text-encoder cache. When the cache holds multiple variants, a random one is drawn per sample. Falls back silently to single-variant if no variants were preprocessed.",
        "ko": "전처리된 캡션 셔플 변형을 텍스트 인코더 캐시에서 사용. 캐시에 여러 변형이 있으면 샘플당 무작위 선택. 변형이 전처리되지 않았다면 단일 캡션으로 자동 대체.",
    },
    "caption_dropout_rate": {
        "en": "Probability per sample of dropping the caption (replaced with empty text embedding). Pushes the LoRA toward an unconditional bias — useful for style training where you want the look to apply regardless of prompt. Typical: 0.0–0.05 for character/concept LoRAs, 0.1–0.25 for style LoRAs (그림체 학습). Too high can blur prompt-driven diversity (pose/composition).",
        "ko": "샘플별로 캡션을 비울(빈 텍스트 임베딩으로 대체) 확률. LoRA를 무조건부(unconditional) 방향으로 학습시켜, 프롬프트와 무관하게 항상 적용되는 \"스타일\"을 학습할 때 유리. 일반적: 캐릭터/컨셉 LoRA는 0.0–0.05, 그림체 학습은 0.1–0.25. 너무 높이면 캡션이 담당하던 다양성(포즈/구도)까지 함께 약해짐.",
    },
    "optimizer_type": {
        "en": "Optimizer algorithm. CAME is available via pytorch-optimizer; non-default optimizers may need LR retuning. ProdigyPlusScheduleFree is experimental and is best started with learning_rate=1.0, lr_scheduler=constant, max_grad_norm=0.",
        "ko": "옵티마이저 알고리즘. CAME는 pytorch-optimizer를 통해 사용할 수 있으며, 기본값이 아닌 옵티마이저는 학습률 재조정이 필요할 수 있습니다. ProdigyPlusScheduleFree는 실험적이며 learning_rate=1.0, lr_scheduler=constant, max_grad_norm=0으로 시작하는 것이 좋습니다.",
    },
    "lr_scheduler": {
        "en": "Learning rate schedule. constant: fixed LR. Others: cosine, cosine_with_restarts, polynomial, lulu_loss_gated_cosine. Fine-tune lulu via lr_scheduler_args.",
        "ko": "학습률 스케줄. constant: 고정 LR. 기타: cosine, cosine_with_restarts, polynomial, lulu_loss_gated_cosine. lulu 세부 조정은 lr_scheduler_args로 설정합니다.",
    },
    "timestep_sampling": {
        "en": "How denoising timesteps are sampled during training. sigmoid: biased toward middle timesteps (recommended for flow matching). MOSS-Image also supports uniform, shift, logit_normal, and clean_end.",
        "ko": "학습 중 디노이징 타임스텝 샘플링 방법. sigmoid: 중간 타임스텝 편향 (flow matching 권장). MOSS-Image는 uniform, shift, logit_normal, clean_end도 지원합니다.",
    },
    "discrete_flow_shift": {
        "en": "Flow-matching shift parameter controlling the noise schedule distribution. Default: 1.0.",
        "ko": "노이즈 스케줄 분포를 제어하는 flow-matching 시프트 매개변수. 기본값: 1.0.",
    },
    # Performance
    "attn_mode": {
        "zh": "torch 和 sdpa 使用 PyTorch SDPA。MOSS-Image 还支持 mem_efficient 和 flash（限 BF16）。SM75 上使用 FP16 和 retain_attention 时请选择 mem_efficient。旧版 flash4 已停用。",
        "en": "torch and sdpa use PyTorch SDPA. MOSS-Image also supports mem_efficient and flash (BF16 only). Choose mem_efficient for FP16 retain_attention on SM75. The legacy flash4 option is unsupported.",
        "ko": "torch와 sdpa는 PyTorch SDPA를 사용합니다. MOSS-Image는 mem_efficient와 flash(BF16 전용)도 지원합니다. SM75에서 FP16과 retain_attention을 함께 사용할 때는 mem_efficient를 선택하세요. 이전 flash4 옵션은 지원되지 않습니다.",
    },
    "v100_flash_stability": {
        "en": "V100 Flash diagnostic mode. off keeps full Flash; hybrid routes cross-attention through Torch SDPA; safe enables fail-fast finite checks. Flash remains diagnostic-only until strict validation passes.",
        "ko": "V100 Flash 진단 모드. off는 전체 Flash, hybrid는 크로스 어텐션을 Torch SDPA로 라우팅, safe는 유한성 검사를 즉시 수행합니다.",
    },
    "base_compute": {
        "en": "Frozen base model compute defaults to bf16. Select Block INT8 (Jetfire, w8a8_jetfire) to quantize frozen projections, or composable_int8 (aliases: w8a8_composable, composableint8) for the eager rowwise INT8 route (Triton on SM80+, cuBLASLt/int_mm on SM75; supports blocks_to_swap with block_swap_transfer_dtype=bf16). Select bf16 for PP v0, DoRA or pre-quantized mixed-NF4 weights. All five families support Block INT8 and composable_int8. On Linux SM75 and SM80+ with a build toolchain, Jetfire uses native CUDA by default and falls back to Triton if the extension cannot load. NF4 is specific to Krea-2 and ConvRot to Anima/Krea-2.",
        "ko": "기본값은 bf16입니다. 동결된 선형 레이어를 양자화하려면 Block INT8(Jetfire, w8a8_jetfire) 또는 eager 행별 INT8 경로인 composable_int8(별칭: w8a8_composable, composableint8; SM80+ Triton, SM75 cuBLASLt/int_mm; block_swap_transfer_dtype=bf16로 blocks_to_swap 지원)을 선택하세요. PP v0, DoRA 또는 사전 양자화된 mixed-NF4 가중치를 사용할 때는 bf16을 선택하세요. 5개 모델 계열 모두 Block INT8과 composable_int8을 지원합니다. 빌드 도구가 있는 Linux SM75 및 SM80 이상에서는 Jetfire가 기본적으로 네이티브 CUDA를 사용하고 확장을 불러올 수 없으면 Triton으로 자동 전환합니다. NF4는 Krea-2, ConvRot은 Anima/Krea-2 전용입니다.",
    },
    "jetfire_mode": {
        "en": "[Experimental] Use INT8 for both passes (bidirectional_int8, required on SM75). BF16 input gradients (forward_int8_backward_bf16) require SM80+.",
        "ko": "[실험적] 순전파와 역전파를 모두 INT8로 실행합니다(bidirectional_int8, SM75 필수). 입력 기울기를 BF16으로 계산하려면(forward_int8_backward_bf16) SM80 이상이 필요합니다.",
    },
    "jetfire_scope": {
        "en": "[Experimental] Block INT8 (Jetfire) target layers: eligible frozen Linear layers in main blocks, only their MLP projections, or all eligible layers.",
        "ko": "[실험적] Block INT8(Jetfire)의 적용 범위입니다. 주요 블록의 적용 가능한 동결 Linear(main_blocks), 해당 MLP 투영만(mlp), 또는 적용 가능한 전체 레이어(all)를 선택합니다.",
    },
    "jetfire_backward_scale": {
        "en": "[Experimental] Scale format for gradients in bidirectional Block INT8: fp32 (default) or power-of-two e8m0.",
        "ko": "[실험적] 양방향 Block INT8의 기울기 스케일 형식입니다. fp32(기본값) 또는 2의 거듭제곱인 e8m0를 선택합니다.",
    },
    "jetfire_stochastic_rounding": {
        "en": "[Experimental] Use stateless Philox stochastic rounding for dY quantization in bidirectional Block INT8 only. Default off; forward activations and static weights still use round-to-nearest.",
        "ko": "[실험적] 양방향 Block INT8의 dY 양자화에만 상태 없는 Philox 확률적 반올림을 사용합니다. 기본값은 꺼짐이며, 순전파 활성값과 정적 가중치는 최근접 반올림을 유지합니다.",
    },
    "jetfire_fused_nonlinear": {
        "en": "[Experimental] Fuse normalization, modulation and MLP activations into 32x32 block-INT8 inputs on all five model families. Switching to Jetfire in the WebUI normally enables fusion. For Anima and Z-Image in eager mode (torch_compile=false) with DiT norm fusion (dit_triton_fusion=auto, all or a list containing norm), the WebUI leaves this choice manual. Loading a config preserves the saved value. The CLI default is off.",
        "ko": "[실험적] 다섯 모델 계열에서 정규화, 변조 및 MLP 활성 함수를 32x32 블록 INT8 입력으로 융합합니다. WebUI에서 Jetfire로 전환하면 일반적으로 켜집니다. Anima와 Z-Image의 eager 모드(torch_compile=false)에서 DiT norm 융합(dit_triton_fusion이 auto, all 또는 norm을 포함한 목록)을 사용하면 수동 선택을 유지합니다. 설정을 열 때는 저장된 값을 따릅니다. CLI 기본값은 꺼짐입니다.",
    },
    "jetfire_dx_transpose_cache": {
        "zh": "原生 Jetfire 计算输入梯度（dX）时跨分块复用 INT8 权重转置，默认开启。每张 GPU 最多缓存 3 份转置结果。",
        "en": "[Experimental] Reuse transposed INT8 weights across chunks when computing input gradients (dX) with native Jetfire. Enabled by default. The cache holds up to three projections per GPU.",
        "ko": "[실험적] 네이티브 Jetfire에서 입력 기울기(dX)를 계산할 때 전치된 INT8 가중치를 청크 간에 재사용합니다. 기본값은 켜짐이며 GPU당 최대 3개의 투영을 저장합니다.",
    },
    "jetfire_dx_transpose_cache_max_mib": {
        "zh": "每张 GPU 的 dX 转置缓存上限，默认 384 MiB，填写 0..4096 的整数，0 表示禁用。与 QTIP 解包缓存预算相互独立。",
        "en": "[Experimental] Jetfire dX transpose cache limit per GPU in MiB. Enter an integer from 0 to 4096 (default 384). Zero disables caching. This budget is independent of qtip_jetfire_cache_mib.",
        "ko": "[실험적] GPU당 Jetfire dX 전치 캐시 상한입니다. 0~4096 사이의 정수(MiB)를 입력하세요. 기본값은 384이며 0은 캐시를 끕니다. qtip_jetfire_cache_mib와 별개입니다.",
    },
    "qtip_jetfire": {
        "en": "Run Block INT8 in the QTIP rotation domain (default false). Requires a prequantized qtip_1mad_v1 checkpoint, base_compute=bf16, mixed_precision=bf16, torch_compile=false and plain LoRA. A 1,000-step MOSS-Image 4-bit run on GA102 peaked at 7.78 / 9.37 GiB of allocated / reserved VRAM.",
        "ko": "QTIP 회전 영역에서 Block INT8 연산을 수행합니다(기본값 false). 사전 양자화된 qtip_1mad_v1 체크포인트와 base_compute=bf16, mixed_precision=bf16, torch_compile=false, 일반 LoRA가 필요합니다. GA102에서 MOSS-Image 4비트 모델을 1,000스텝 학습했을 때 최대 할당 / 예약 VRAM은 7.78 / 9.37 GiB였습니다.",
    },
    "qtip_jetfire_scale": {
        "en": "Block scale format for QTIP weights and forward activations. Choose e8m0 (default), fp32 or e8m0_k128 to share an E8M0 scale across 128 columns.",
        "ko": "QTIP 가중치와 순전파 활성값의 블록 스케일 형식입니다. e8m0(기본값), fp32 또는 128개 열이 E8M0 스케일을 공유하는 e8m0_k128을 선택합니다.",
    },
    "qtip_jetfire_backward_scale": {
        "en": "Scale QTIP gradients during backpropagation with fp32 (default) or power-of-two e8m0 block scales.",
        "ko": "QTIP 역전파 기울기에 fp32(기본값) 또는 2의 거듭제곱인 e8m0 블록 스케일을 적용합니다.",
    },
    "qtip_jetfire_stochastic_rounding": {
        "en": "Use stochastic rounding for QTIP forward activations and backward gradients (default false). The MOSS qtip_4b_jetfire profile enables it.",
        "ko": "QTIP 순전파 활성값과 역전파 기울기를 양자화할 때 확률적 반올림을 사용합니다(기본값 false). MOSS의 qtip_4b_jetfire 프로필에서는 켜집니다.",
    },
    "qtip_jetfire_shared_qkv": {
        "en": "Share the QTIP input rotation across compatible QKV or QKV + Gate projections to avoid repeated work (default true).",
        "ko": "호환되는 QKV 또는 QKV + Gate 투영이 QTIP 입력 회전 결과를 공유해 중복 연산을 줄입니다(기본값 true).",
    },
    "qtip_jetfire_cache_mib": {
        "en": "VRAM budget in MiB for keeping unpacked INT8 weights from the forward pass through backpropagation. Set a nonnegative integer. The default 0 disables caching.",
        "ko": "순전파에서 압축을 푼 INT8 가중치를 역전파까지 보관할 VRAM 예산입니다. MiB 단위로 0 이상의 정수를 입력하세요. 기본값 0은 캐시를 끕니다.",
    },
    "dit_triton_fusion": {
        "zh": "Eager 训练和推理可选 off（默认）、auto（不打包）、all，或用逗号组合 norm、act、rope、pack。MOSS 训练启用专属融合时接管 norm/act、排除 pack，保留显式 rope（含 auto、all）。",
        "en": "Eager DiT fusion for training and inference supports off (default), auto (no packing), all, or a comma-separated subset of norm, act, rope, pack. During MOSS training, active MOSS fusion controls norm/act, excludes pack and keeps explicit rope (including auto/all).",
        "ko": "Eager 학습 및 추론에서는 off(기본값), auto(패킹 제외), all 또는 norm, act, rope, pack의 쉼표 구분 조합을 선택합니다. MOSS 학습에서 전용 융합을 켜면 norm/act를 제어하고 pack을 제외하며 명시적으로 선택한 rope(auto/all 포함)를 유지합니다.",
    },
    "moss_compute_profile": {
        "en": "MOSS-Image defaults to jetfire_fused_sr (8-bit Jetfire with Philox SR, fused nonlinear operations and moss_triton_fusion=all). To reduce VRAM use, select qtip_4b_jetfire (Block INT8) with 4-bit weights generated by convert-qtip. Other options are jetfire_pure (no SR or fusion), bf16 (unquantized reference) and custom (individual controls).",
        "ko": "MOSS-Image의 기본 연산 프로필은 jetfire_fused_sr(8비트 Jetfire + SR + 융합)입니다. VRAM 사용량을 줄이려면 convert-qtip으로 4비트 가중치를 미리 생성한 후 qtip_4b_jetfire(Block INT8)를 선택하세요. jetfire_pure(SR 및 융합 없음), bf16(비양자화 기준), custom(개별 설정)도 선택할 수 있습니다.",
    },
    "moss_triton_fusion": {
        "zh": "MOSS 训练可选 all（SiTU-GLU 与 RMSNorm/AdaLN）、situ 或 norm。off（默认）先读 MOSS_TRITON_FUSION，仍关闭时继承共享设置。专属融合生效时排除 pack，仅保留 dit_triton_fusion 显式请求的 rope（含 auto、all），不从共享环境变量补入。",
        "en": "Choose all (SiTU-GLU and RMSNorm/AdaLN), situ or norm. The default off checks MOSS_TRITON_FUSION before inheriting shared settings. Active MOSS fusion excludes pack and keeps rope only when requested explicitly in dit_triton_fusion (including auto/all), never from the shared environment variable.",
        "ko": "all(SiTU-GLU와 RMSNorm/AdaLN), situ 또는 norm을 선택하세요. 기본값 off는 MOSS_TRITON_FUSION을 확인한 뒤 꺼져 있으면 공통 설정을 따릅니다. 전용 융합을 켜면 pack을 제외하고 공통 환경 변수와 관계없이 dit_triton_fusion에서 명시한 rope(auto/all 포함)만 유지합니다.",
    },
    "nf4_dir1": {
        "en": "[Experimental] Run the NF4 Linear inner GEMM in fp16 with per-layer frexp/ldexp rescaling. Only meaningful with base_compute=nf4, and only beneficial on GPUs without native bf16 tensor cores (sm70/sm75); enabling it on sm80+ raises. compute_dtype stays bfloat16.",
        "ko": "[실험적] NF4 Linear 내부 GEMM을 fp16으로 실행하고 레이어별 frexp/ldexp 스케일링을 적용합니다. base_compute=nf4에서만 의미가 있고, bf16 텐서 코어가 없는 GPU(sm70/sm75)에서만 이득이 있습니다. sm80+에서 켜면 오류가 발생합니다. compute_dtype은 bfloat16으로 유지됩니다.",
    },
    "krea2_attn_fp16": {
        "en": "[Experimental] Krea-2 attention fp16 inner path: expand GQA to MHA so fp16 takes the EFFICIENT SDPA kernel, plus frexp/ldexp rescaling of the backward dO. Only meaningful on sm<80; enabling it on sm80+ raises. compute_dtype stays bfloat16.",
        "ko": "[실험적] Krea-2 어텐션 fp16 내부 경로입니다. GQA를 MHA로 확장해 fp16이 EFFICIENT SDPA 커널을 사용하도록 하고, 역방향 dO에 frexp/ldexp 스케일링을 적용합니다. sm<80에서만 의미가 있으며 sm80+에서 켜면 오류가 발생합니다. compute_dtype은 bfloat16으로 유지됩니다.",
    },
    "debug_finite_checks": {
        "en": "Abort when attention tensors, residuals, loss, or gradients contain NaN/Inf. Diagnostic only; invalid values are never replaced or hidden.",
        "ko": "어텐션 텐서, 잔차, 손실 또는 그라디언트에 NaN/Inf가 있으면 즉시 중단합니다. 진단 전용으로 값을 숨기지 않습니다.",
    },
    "compile_dynamic_seq": {
        "en": "Mark the native token-sequence axis dynamic inside compiled DiT blocks so compatible buckets reuse one graph.",
        "ko": "컴파일된 DiT 블록의 토큰 시퀀스 축을 동적으로 표시해 호환 버킷이 하나의 그래프를 재사용합니다.",
    },
    "compile_seq_bands": {
        "en": "Split Anima dynamic sequence lengths into tight data-derived bands. Off by default; requires compile_dynamic_seq.",
        "ko": "Anima 동적 시퀀스 길이를 데이터 기반의 좁은 밴드로 나눉니다. 기본값은 비활성화이며 compile_dynamic_seq가 필요합니다.",
    },
    "gradient_checkpointing": {
        "en": "Recompute activations during backward pass instead of storing them. Trades compute for VRAM. Essential for low-VRAM setups.",
        "ko": "역전파 시 활성값을 저장 대신 재계산. 연산으로 VRAM 절약. 저사양 필수.",
    },
    "selective_checkpoint": {
        "zh": "默认 off。Anima 支持 every_other、mlp_only 等，Krea-2 与 MOSS 支持 every_other。MOSS 的 retain_attention 可用于 BF16、Jetfire 或 QTIP + Jetfire，保留注意力输出和 FP32 LSE。MOSS 换块或使用 PP 时、Z-Image 和 Qwen 均选 off。选择性重算需关闭 gradient_checkpointing、cpu_offload_checkpointing 和 unsloth_offload_checkpointing。",
        "en": "Default off. Anima supports every_other, mlp_only and other modes. Krea-2 and MOSS support every_other. MOSS retain_attention saves attention outputs and FP32 LSE with BF16, Jetfire or QTIP + Jetfire. Use off for MOSS with block swap or PP, Z-Image and Qwen. Disable gradient_checkpointing, cpu_offload_checkpointing and unsloth_offload_checkpointing for selective recomputation.",
        "ko": "기본값은 off입니다. Anima는 every_other, mlp_only 등을 지원하고 Krea-2와 MOSS는 every_other를 지원합니다. MOSS의 retain_attention은 BF16, Jetfire 또는 QTIP + Jetfire에서 어텐션 출력과 FP32 LSE를 저장합니다. 블록 스왑이나 PP를 쓰는 MOSS와 Z-Image, Qwen에서는 off를 선택하세요. 선택적 재계산 시 gradient_checkpointing, cpu_offload_checkpointing, unsloth_offload_checkpointing을 끄세요.",
    },
    "selective_checkpoint_blocks": {
        "en": "For peak_blocks_* modes, specify DiT block indices as a comma-separated list or range such as 25-27. Empty or auto selects the last three blocks.",
        "ko": "peak_blocks_* 모드에서 DiT 블록 번호를 쉼표로 구분하거나 25-27과 같은 범위로 입력하세요. 빈 값 또는 auto는 마지막 세 블록을 선택합니다.",
    },
    "unsloth_offload_checkpointing": {
        "en": "Offload gradient checkpoints to CPU RAM. Further VRAM reduction at cost of speed. Requires gradient_checkpointing=true.",
        "ko": "그레이디언트 체크포인트를 CPU RAM으로 오프로드. 속도 감소 대신 VRAM 추가 절약. gradient_checkpointing=true 필요.",
    },
    "max_token_length": {
        "en": "Caption token cap for MOSS-Image. MOSS stores real-length text states, so this value is part of the text cache identity: changing it requires rebuilding the text cache.",
        "ko": "MOSS-Image의 캡션 토큰 상한입니다. MOSS는 실제 길이 상태를 저장하므로 이 값이 텍스트 캐시 정체성에 포함되며, 변경 시 텍스트 캐시를 다시 만들어야 합니다.",
    },
    "blocks_to_swap": {
        "en": "Number of DiT blocks to swap between GPU and CPU. 0: all on GPU. Higher values = more CPU offloading for low VRAM.",
        "ko": "GPU와 CPU 간 스왑할 DiT 블록 수. 0: 전부 GPU. 높을수록 더 많이 CPU로 오프로드.",
    },
    "block_swap_transfer_dtype": {
        "en": "CPU-master and transfer precision for frozen block-swap weights. MOSS int8 is experimental and may shift per-step loss by roughly 0.3%-2.0%.",
        "ko": "블록 스왑 고정 가중치의 CPU 마스터/전송 정밀도입니다. MOSS int8은 실험적이며 스텝 손실이 약 0.3%-2.0% 이동할 수 있습니다.",
    },
    "block_swap_int8_restore_mode": {
        "en": "INT8 restore implementation. fused is the default one-kernel direct-to-slot path; copy, reuse_storage, and direct_bind remain diagnostic alternatives.",
        "ko": "INT8 복원 구현입니다. fused는 기본 단일 커널 슬롯 직접 쓰기 경로이며 나머지는 진단용 대안입니다.",
    },
    "block_swap_int8_staging_ring": {
        "en": "Fused INT8 staging-buffer count: 0 allocates per swapped slot for speed; 1 is minimal VRAM; 2 is the default two-buffer ring.",
        "ko": "fused INT8 staging 버퍼 수입니다. 0은 속도를 위한 슬롯별 버퍼, 1은 최소 VRAM, 2는 기본 이중 버퍼 링입니다.",
    },
    "block_swap_int8_dual_stream": {
        "en": "Use a DMA stream plus priority dequant stream for stable step times. The dual path owns two buffers and ignores staging_ring.",
        "ko": "안정적인 스텝 시간을 위해 DMA 스트림과 고우선순위 역양자화 스트림을 사용합니다. 이 경로는 자체 두 버퍼를 사용하며 staging_ring을 무시합니다.",
    },
    "block_swap_int8_restore_chunk_rows": {
        "en": "Rows per reuse_storage restore chunk. 0 restores whole tensors; smaller values lower temporary peaks but add kernels.",
        "ko": "reuse_storage 복원 청크당 행 수입니다. 0은 전체 텐서를 복원하며, 작은 값은 피크를 낮추지만 커널을 추가합니다.",
    },
    "block_swap_disk_slab_dir": {
        "en": "[Experimental] Disk-backed block-swap offloading on low-RAM hosts: set 'source' for zero-write direct pread from source .safetensors, or a directory path (direct-preads matching blocks first with lazy temp fallback). Empty or 'off' disables. Requires block_swap_restore_mode=slab, block_swap_transfer_dtype=bf16, and fast NVMe storage.",
        "ko": "[실험적] 저용량 RAM 호스트용 디스크 기반 블록 스왑 오프로딩입니다. 원본 .safetensors 직접 pread(쓰기 없음)는 'source', 비일치 블록용 임시 폴백까지 쓰려면 디렉터리 경로를 입력하세요. 비어 있거나 'off'면 비활성화됩니다. block_swap_restore_mode=slab, block_swap_transfer_dtype=bf16 및 빠른 NVMe가 필요합니다.",
    },
    "block_swap_disk_ring_size": {
        "en": "[Experimental] Number of pinned-RAM ring buffer slots (>= 2, default 2) used to prefetch block slabs from disk.",
        "ko": "[실험적] 디스크에서 블록 슬랩을 프리페치하는 데 사용하는 고정(pinned) RAM 링 버퍼 슬롯 수(>= 2, 기본 2)입니다.",
    },
    "block_swap_disk_evict_page_cache": {
        "en": "[Experimental] Advise the OS via posix_fadvise(POSIX_FADV_DONTNEED) to drop disk-slab pages after writes and reads, keeping Linux page cache bounded on low-RAM hosts.",
        "ko": "[실험적] 쓰기 및 읽기 후 posix_fadvise(POSIX_FADV_DONTNEED)로 디스크 슬랩 페이지를 해제하여 저용량 RAM 호스트에서 Linux 페이지 캐시 증가를 억제합니다.",
    },
    "pipeline_parallel": {
        "en": "Enable the experimental two-GPU pipeline for the selected model family. Anima, MOSS-Image and Krea-2 are wired to the dedicated PP trainer session (2 stages / 1F1B / fp16 / plain LoRA / full caches); other families keep a named launch refusal. Krea-2 additionally needs pipeline_parallel_blocks_to_swap above 0 to fit 896x1200 on two 16 GB cards.",
        "ko": "선택한 모델 패밀리의 실험적 2-GPU 파이프라인을 활성화합니다. Anima, MOSS-Image, Krea-2는 전용 PP 트레이너 세션(2 스테이지 / 1F1B / fp16 / plain LoRA / 전체 캐시)으로 연결되어 있으며, 다른 패밀리는 시작이 명시적으로 거부됩니다. Krea-2는 16GB 카드 2장에서 896x1200을 돌리려면 pipeline_parallel_blocks_to_swap을 0보다 크게 설정해야 합니다.",
    },
    "pipeline_parallel_stages": {
        "en": "Pipeline stage count. The current topology requires exactly two stages and two worker processes.",
        "ko": "파이프라인 스테이지 수입니다. 현재 토폴로지는 정확히 2개 스테이지와 2개 워커 프로세스가 필요합니다.",
    },
    "pipeline_parallel_microbatches": {
        "en": "Microbatches per pipeline step. Four to eight reduces the two-stage bubble while each microbatch remains batch size one.",
        "ko": "파이프라인 스텝당 마이크로배치 수입니다. 각 마이크로배치가 배치 1일 때 4~8개가 2단계 버블을 줄입니다.",
    },
    "pipeline_parallel_blocks_to_swap": {
        "en": "Per-stage block swap for pipeline parallel. Independent from blocks_to_swap: PP swaps only this rank's own blocks after their backward, and a model that already has blocks_to_swap above 0 is refused. Krea-2 only. 0 disables it; two 16 GB cards at 896x1200 need about 4.",
        "ko": "파이프라인 병렬용 스테이지별 블록 스왑입니다. blocks_to_swap과 별개입니다. PP는 이 랭크가 소유한 블록만 역전파 후 스왑하며, blocks_to_swap이 0보다 큰 모델은 거부됩니다. Krea-2 전용입니다. 0은 비활성이며, 16GB 카드 2장에서 896x1200은 약 4가 필요합니다.",
    },
    "pipeline_parallel_schedule": {
        "en": "Pipeline execution schedule. The first production target accepts only 1F1B.",
        "ko": "파이프라인 실행 스케줄입니다. 첫 구현 목표는 1F1B만 허용합니다.",
    },
    "pipeline_parallel_split": {
        "en": "Model-family block partition policy. Balanced uses contiguous ranges; Krea-2 keeps its initial 13/15 heuristic while Anima and Z-Image start evenly split.",
        "ko": "모델 패밀리 블록 분할 정책입니다. balanced는 연속 범위를 사용하며 Krea-2는 13/15, Anima와 Z-Image는 균등 분할로 시작합니다.",
    },
    "torch_compile": {
        "en": "Enable torch.compile for supported DiT blocks on Anima, Krea-2 or Qwen Image 2.1. Use eager mode on Z-Image and MOSS-Image.",
        "ko": "Anima, Krea-2 또는 Qwen Image 2.1에서 지원하는 DiT 블록에 torch.compile을 적용합니다. Z-Image와 MOSS-Image에서는 eager 모드를 사용하세요.",
    },
    "compile_mode": {
        "en": "[Deprecated] Legacy compilation setting. Use torch_compile and the model family's supported compile_inductor_mode.",
        "ko": "[지원 중단] 이전 컴파일 설정입니다. torch_compile과 모델 계열에서 지원하는 compile_inductor_mode를 사용하세요.",
    },
    "trim_crossattn_kv": {
        "en": "[Retired] Anima requires full text padding for cross-attention. The trainer ignores this legacy trimming option.",
        "ko": "[사용 종료] Anima의 크로스 어텐션에는 전체 텍스트 패딩이 필요합니다. 학습기는 이 이전 패딩 제거 설정을 무시합니다.",
    },
    "cache_llm_adapter_outputs": {
        "en": "Cache the LLM adapter layer outputs to disk. Avoids recomputing text encoder projections each epoch.",
        "ko": "LLM 어댑터 레이어 출력을 디스크에 캐싱. 매 에폭 텍스트 인코더 투영 재계산 회피.",
    },
    "masked_loss": {
        "en": "Apply loss only to non-masked regions (e.g., exclude text bubbles). Requires mask files in masks/ directory.",
        "ko": "마스크되지 않은 영역에만 손실 적용 (예: 말풍선 제외). masks/ 디렉토리에 마스크 파일 필요.",
    },
    "mixed_precision": {
        "en": "Mixed precision mode. bf16: recommended for modern GPUs. fp16: for older GPUs without bf16 support.",
        "ko": "혼합 정밀도 모드. bf16: 최신 GPU 권장. fp16: bf16 미지원 구형 GPU용.",
    },
    "static_token_count": {
        "en": "[Deprecated] Legacy fixed token count. Constant-token buckets use native sizes of 4032 or 4200 tokens.",
        "ko": "[지원 중단] 이전 고정 토큰 수 설정입니다. 고정 토큰 버킷은 4032 또는 4200 토큰의 기본 크기를 사용합니다.",
    },
    "vae_chunk_size": {
        "en": "VAE decoding chunk size. Larger = faster but more VRAM. 64 is a good balance.",
        "ko": "VAE 디코딩 청크 크기. 클수록 빠르지만 VRAM 더 사용. 64가 적절.",
    },
    "vae_disable_cache": {
        "en": "Disable VAE's internal KV cache. Reduces VRAM during VAE encoding/decoding.",
        "ko": "VAE 내부 KV 캐시 비활성화. VAE 인코딩/디코딩 시 VRAM 감소.",
    },
    "cache_latents": {
        "en": "Cache VAE-encoded latents in memory. Avoids re-encoding images every epoch.",
        "ko": "VAE 인코딩된 레이턴트를 메모리에 캐싱. 매 에폭 이미지 재인코딩 회피.",
    },
    "cache_latents_to_disk": {
        "en": "Save cached latents to disk instead of RAM. Frees system memory at cost of disk I/O.",
        "ko": "캐시된 레이턴트를 RAM 대신 디스크에 저장. 디스크 I/O 대신 시스템 메모리 절약.",
    },
    "cache_text_encoder_outputs": {
        "en": "Cache text encoder outputs. Essential for lazy loading: encode → cache → free encoder → load DiT.",
        "ko": "텍스트 인코더 출력 캐싱. 지연 로딩 필수: 인코딩 → 캐시 → 인코더 해제 → DiT 로드.",
    },
    "cache_text_encoder_outputs_to_disk": {
        "en": "Save cached text encoder outputs to disk. Required for the lazy loading sequence to free VRAM before loading DiT.",
        "ko": "캐시된 텍스트 인코더 출력을 디스크에 저장. DiT 로드 전 VRAM 해제를 위한 지연 로딩 필수.",
    },
    "skip_cache_check": {
        "en": "Skip validation of cached files on startup. Faster startup when caches are known to be valid.",
        "ko": "시작 시 캐시 파일 검증 건너뛰기. 캐시가 유효함을 알 때 빠른 시작.",
    },
    "use_cmmd": {
        "en": "Use CMMD (PE-Core MMD²) as the validation signal. Off by default in the WebUI — CMMD adds the PE encoder + a sampling pass per held-out item, which costs extra VRAM and time. Off → falls back to the cheaper per-σ FM-MSE val pass (uninformative on Anima but free).",
        "ko": "CMMD (PE-Core MMD²)를 검증 신호로 사용. WebUI 기본값은 OFF — CMMD는 검증 항목마다 PE 인코더와 샘플링 패스를 추가해 VRAM과 시간 비용이 큼. OFF면 더 저렴한 σ별 FM-MSE 검증으로 대체 (Anima에서 유의미한 신호는 아니지만 무료).",
    },
    # Paths
    "pretrained_model_name_or_path": {
        "en": "Path to the base DiT model weights (.safetensors).",
        "ko": "기본 DiT 모델 가중치 경로 (.safetensors).",
    },
    "qwen3": {
        "en": "Path to the Qwen3 text encoder weights for text-to-image conditioning.",
        "ko": "텍스트-투-이미지 컨디셔닝용 Qwen3 텍스트 인코더 가중치 경로.",
    },
    "vae": {
        "en": "Path to the VAE model for image encoding/decoding.",
        "ko": "이미지 인코딩/디코딩용 VAE 모델 경로.",
    },
    "output_dir": {
        "en": "Directory for saving trained LoRA checkpoints.",
        "ko": "학습된 LoRA 체크포인트 저장 디렉토리.",
    },
    "output_name": {
        "en": "Base filename for saved checkpoints (epoch number is appended automatically).",
        "ko": "저장되는 체크포인트의 기본 파일명 (에폭 번호 자동 추가).",
    },
    "save_model_as": {
        "en": "Checkpoint format. safetensors: recommended (fast, safe).",
        "ko": "체크포인트 형식. safetensors: 권장 (빠르고 안전).",
    },
    "source_image_dir": {
        "en": (
            "Where raw images and .txt captions live. The Preprocess button feeds "
            "this to resize_images.py (writes resized PNGs) and "
            "cache_text_embeddings.py (caches captions). Override per preset/method "
            "if you keep multiple datasets side by side."
        ),
        "ko": (
            "원본 이미지와 .txt 캡션이 있는 디렉토리. 전처리 버튼이 이 경로를 "
            "resize_images.py(리사이즈된 PNG 저장)와 cache_text_embeddings.py"
            "(캡션 캐시)에 전달합니다. 여러 데이터셋을 병행할 때 프리셋/메소드별로 "
            "오버라이드하세요."
        ),
    },
    "resized_image_dir": {
        "en": (
            "Where preprocess writes VAE-aligned PNGs. Also resolved into the dataset "
            "subset's image_dir at training time (via {resized_image_dir} template "
            "in base.toml), so editing this propagates to both preprocess and training."
        ),
        "ko": (
            "전처리가 VAE에 맞춰 리사이즈한 PNG를 저장하는 디렉토리. 학습 시 "
            "데이터셋 서브셋의 image_dir로도 사용됩니다(base.toml의 "
            "{resized_image_dir} 템플릿 치환). 이 값을 바꾸면 전처리와 학습 양쪽에 "
            "반영됩니다."
        ),
    },
    "lora_cache_dir": {
        "en": (
            "Where preprocess writes VAE latent (.npz) and text-encoder "
            "(_anima_te.safetensors) caches. Also resolved into the dataset subset's "
            "cache_dir at training time."
        ),
        "ko": (
            "전처리가 VAE 잠재 변수(.npz)와 텍스트 인코더 출력"
            "(_anima_te.safetensors) 캐시를 저장하는 디렉토리. 학습 시 데이터셋 "
            "서브셋의 cache_dir로도 사용됩니다."
        ),
    },
}

FORM_GROUPS = {
    "Architecture": {
        "network_dim",
        "network_alpha",
        "lora_target_preset",
        "network_module",
        "max_token_length",
        "network_args",
        "use_ortho",
        "use_timestep_mask",
        "use_moe_style",
        "route_per_layer",
        "router_source",
        "add_reft",
        "min_rank",
        "alpha_rank_scale",
        "timestep_mask_mode",
        "timestep_mask_at_inference",
        "num_experts",
        "balance_loss_weight",
        "balance_loss_warmup_ratio",
        "reft_dim",
        "reft_alpha",
        "reft_layers",
        "sigma_feature_dim",
        "router_targets",
        "per_bucket_balance_weight",
        "num_sigma_buckets",
        "specialize_experts_by_sigma_buckets",
        "sigma_bucket_boundaries",
        "network_train_unet_only",
    },
    "Training": {
        "learning_rate",
        "max_train_epochs",
        "save_every_n_epochs",
        "checkpointing_epochs",
        "gradient_accumulation_steps",
        "use_shuffled_caption_variants",
        "caption_dropout_rate",
        "optimizer_type",
        "lr_scheduler",
        "timestep_sampling",
        "discrete_flow_shift",
        "use_valid",
        "validation_split_num",
    },
    "Performance": {
        "attn_mode",
        "v100_flash_stability",
        "debug_finite_checks",
        "compile_dynamic_seq",
        "compile_seq_bands",
        "gradient_checkpointing",
        "selective_checkpoint",
        "selective_checkpoint_blocks",
        "unsloth_offload_checkpointing",
        "blocks_to_swap",
        "block_swap_transfer_dtype",
        "block_swap_int8_restore_mode",
        "block_swap_int8_staging_ring",
        "block_swap_int8_dual_stream",
        "block_swap_int8_restore_chunk_rows",
        "block_swap_disk_slab_dir",
        "block_swap_disk_ring_size",
        "block_swap_disk_evict_page_cache",
        "pipeline_parallel",
        "pipeline_parallel_stages",
        "pipeline_parallel_microbatches",
        "pipeline_parallel_blocks_to_swap",
        "pipeline_parallel_schedule",
        "pipeline_parallel_split",
        "base_compute",
        "jetfire_mode",
        "jetfire_scope",
        "jetfire_backward_scale",
        "jetfire_stochastic_rounding",
        "jetfire_fused_nonlinear",
        "jetfire_dx_transpose_cache",
        "jetfire_dx_transpose_cache_max_mib",
        "qtip_jetfire",
        "qtip_jetfire_scale",
        "qtip_jetfire_backward_scale",
        "qtip_jetfire_stochastic_rounding",
        "qtip_jetfire_shared_qkv",
        "qtip_jetfire_cache_mib",
        "dit_triton_fusion",
        "moss_compute_profile",
        "moss_triton_fusion",
        "convrot_group_size",
        "convrot_scope",
        "convrot_hadamard",
        "convrot_min_in_features",
        "convrot_largest_in_features_only",
        "convrot_large_layer_mode",
        "convrot_large_min_in_features",
        "nf4_dir1",
        "krea2_attn_fp16",
        "torch_compile",
        "cache_llm_adapter_outputs",
        "masked_loss",
        "mixed_precision",
        "vae_chunk_size",
        "vae_disable_cache",
        "use_vae_cache",
        "use_text_cache",
        "skip_cache_check",
        "layer_start",
        "use_cmmd",
    },
    "Paths": {
        "pretrained_model_name_or_path",
        "qwen3",
        "vae",
        "output_dir",
        "output_name",
        "save_model_as",
        "source_image_dir",
        "resized_image_dir",
        "lora_cache_dir",
        "path_pattern",
        "drop_lowres_images",
        "min_pixels",
    },
}

BASIC_FIELDS = {
    "learning_rate",
    "max_train_epochs",
    "save_every_n_epochs",
    "network_dim",
    "network_alpha",
    "network_weights",
    "num_experts",
    "output_name",
    "use_shuffled_caption_variants",
    "caption_dropout_rate",
    "gradient_checkpointing",
    "blocks_to_swap",
    "block_swap_transfer_dtype",
    "block_swap_int8_restore_mode",
    "block_swap_int8_staging_ring",
    "block_swap_int8_dual_stream",
    "block_swap_int8_restore_chunk_rows",
    "source_image_dir",
    "lora_cache_dir",
    "output_dir",
    "path_pattern",
    "drop_lowres_images",
    "min_pixels",
    "use_valid",
    "validation_split_num",
}

__all__ = ["BASIC_FIELDS", "FIELD_HELP", "FORM_GROUPS"]
