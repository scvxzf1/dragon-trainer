import type { Page } from "@playwright/test";

export const configFile = {
  path: "configs/imported/studio-portrait.toml",
  filename: "studio-portrait.toml",
  label: "Studio portrait",
  method: "lora",
  methods_subdir: "imported",
  trainable: true,
  locked: false,
};
const model = {
  id: "model-a",
  name: "Krea-2 Studio",
  model_family: "krea2_raw",
  pretrained_model_name_or_path:
    "models/diffusion_models/krea2_raw.safetensors",
  qwen3: "models/text_encoders/qwen3vl.safetensors",
  vae: "models/vae/qwen.safetensors",
  complete: true,
};
const config = {
  ...model,
  id: undefined,
  name: undefined,
  complete: undefined,
  output_name: "studio-portrait",
  network_dim: 32,
  network_alpha: 32,
  train_batch_size: 1,
  gradient_accumulation_steps: 4,
  learning_rate: 0.00002,
  max_train_steps: 1600,
  dataset_config: "configs/datasets/studio.toml",
  gradient_checkpointing: true,
  base_compute: "nf4",
  network_args: ["custom_extension=preserved"],
};
const metrics = Array.from({ length: 160 }, (_, i) => ({
  step: i * 10,
  loss: 0.19 * Math.exp(-i / 55) + 0.05 + Math.sin(i) * 0.01,
  lr: 0.00002,
  timestamp: i,
}));
const task = {
  id: "fixture-run",
  name: "Studio portrait / rank 32",
  job: "training",
  state: "idle",
  group: "Portrait studies",
  history_source_config_file: configFile.path,
  started_at_text: "2026-09-09 10:30",
  run_dir: "output/runs/studio-portrait",
  metric_count: 160,
  log_count: 1000,
};
const profiles = {
  active_profile_id: "provider-a",
  profiles: [
    {
      id: "provider-a",
      name: "Studio captions",
      provider: "openai_compatible",
      kind: "external",
      status: "可用",
      available: true,
      api_key_configured: true,
      config: {
        base_url: "https://example.invalid/v1",
        model: "fixture-model",
      },
    },
  ],
  provider_types: [
    { id: "openai_compatible", label: "OpenAI Compatible", kind: "external" },
  ],
};
const dataset = {
  path: "configs/datasets/studio.toml",
  filename: "studio.toml",
  label: "Studio / 48 images",
  summary: { dataset_count: 1, repeat_total: 48 },
  locked: false,
};

// Snapshot of model_family_capability_catalog() in library/models/family_registry.py.
const familyDefaults = {
  pixel_alignment: 16,
  supports_method_adapters: false,
  supported_tasks: ["t2i"],
  supported_preview_tasks: ["t2i"],
  max_preview_references: 0,
  supported_inference_modes: ["batch", "single"],
  supported_inference_samplers: ["euler"],
};
const animaAttentionModes = [
  "flash",
  "flex",
  "mem_efficient",
  "sageattn",
  "sdpa",
  "torch",
  "xformers",
];
const baseUiConstraints = {
  torch_compile: false,
  compile_dynamic_seq: false,
  compile_seq_bands: false,
  compile_inductor_modes: [],
  allows_cudagraphs: false,
  runtime_base_compute: ["bf16", "composable_int8", "w8a8_fp8", "w8a8_jetfire", "w8a8_mxfp8"],
  mixed_precisions: ["bf16", "fp16", "no"],
  block_swap_transfer_dtypes: ["bf16", "fp8_e4m3", "int8"],
  selective_checkpoint_modes: ["off"],
  supports_checkpoint_offload: false,
  supports_v100_flash_stability: false,
  supports_stage_block_swap: false,
};
const pipelineParallel = {
  configurable: true,
  runtime_available: true,
  runtime_backend: "torch_pipelining_1f1b",
  trainer_wired: true,
  requires_batch_divisible_by_microbatches: true,
  stages: [2],
  schedules: ["1f1b"],
  splits: ["balanced"],
};
const modelFamilyCapabilities = [
  {
    ...familyDefaults,
    name: "anima",
    display_name: "Anima",
    aliases: ["anima"],
    latent_cache_suffix: "_anima.npz",
    text_cache_suffix: "_anima_te.safetensors",
    text_cache_schema: "anima_te_v1",
    block_container: "blocks",
    default_num_blocks: 28,
    max_blocks_to_swap: 26,
    supported_network_specs: null,
    supports_method_adapters: true,
    plain_lora_only: false,
    supported_inference_modes: ["batch", "interactive", "single"],
    supported_inference_samplers: ["er_sde", "euler", "lcm"],
    inference_lora_policy: "existing",
    image_test_flow_shift_default: 1,
    automatic_flow_shift: false,
    flash_runtime_dtypes: null,
    supported_attention_modes: animaAttentionModes,
    supported_attention_aliases: {},
    ui_constraints: {
      ...baseUiConstraints,
      torch_compile: true,
      compile_dynamic_seq: true,
      compile_seq_bands: true,
      compile_inductor_modes: [
        "default",
        "max-autotune",
        "max-autotune-no-cudagraphs",
        "reduce-overhead",
      ],
      allows_cudagraphs: true,
      runtime_base_compute: [
        "bf16",
        "composable_int8",
        "w8a16_convrot",
        "w8a8_convrot",
        "w8a8_fp8",
        "w8a8_jetfire",
        "w8a8_mxfp8",
      ],
      selective_checkpoint_modes: [
        "adapter_aware",
        "every_other",
        "mlp_layer1_only",
        "mlp_only",
        "off",
        "peak_blocks_adapter_aware",
        "peak_blocks_mlp",
        "peak_blocks_mlp_layer1",
        "split_attention",
      ],
      supports_checkpoint_offload: true,
      supports_v100_flash_stability: true,
      supports_adaptive_swap_capacity: true,
      accepted_attention_modes: animaAttentionModes,
    },
    pipeline_parallel: {
      ...pipelineParallel,
      supports_stage_block_swap: false,
      block_container: "blocks",
      default_num_blocks: 28,
      known_num_blocks: [28, 40],
    },
  },
  {
    ...familyDefaults,
    name: "krea2_raw",
    display_name: "Krea-2",
    aliases: ["krea2", "krea2_raw"],
    latent_cache_suffix: "_anima.npz",
    text_cache_suffix: "_krea2_te.safetensors",
    text_cache_schema: "krea2_te_v1",
    block_container: "blocks",
    default_num_blocks: 28,
    max_blocks_to_swap: 26,
    supported_network_specs: null,
    plain_lora_only: false,
    inference_lora_policy: "existing",
    image_test_flow_shift_default: 3,
    automatic_flow_shift: true,
    flash_runtime_dtypes: ["bf16", "fp16"],
    supported_attention_modes: ["flash", "sdpa", "torch"],
    supported_attention_aliases: { sdpa: "torch", cudnn: "torch", cudnn_sdpa: "torch" },
    ui_constraints: {
      ...baseUiConstraints,
      torch_compile: true,
      compile_inductor_modes: ["default"],
      runtime_base_compute: [
        "bf16",
        "composable_int8",
        "nf4",
        "w8a16_convrot",
        "w8a8_convrot",
        "w8a8_fp8",
        "w8a8_jetfire",
        "w8a8_mxfp8",
      ],
      selective_checkpoint_modes: ["every_other", "off"],
      supports_adaptive_swap_capacity: true,
      accepted_attention_modes: ["cudnn", "cudnn_sdpa", "flash", "sdpa", "torch"],
      supports_stage_block_swap: true,
    },
    pipeline_parallel: {
      ...pipelineParallel,
      supports_stage_block_swap: true,
      block_container: "blocks",
      default_num_blocks: 28,
      known_num_blocks: [28],
    },
  },
  {
    ...familyDefaults,
    name: "z_image",
    display_name: "Z-Image",
    aliases: ["z_image", "zimage"],
    latent_cache_suffix: "_z_image.npz",
    text_cache_suffix: "_z_image_te.safetensors",
    text_cache_schema: "z_image_te_v1",
    block_container: "layers",
    default_num_blocks: 30,
    max_blocks_to_swap: 28,
    supported_network_specs: null,
    plain_lora_only: false,
    inference_lora_policy: "plain_single",
    image_test_flow_shift_default: 6,
    automatic_flow_shift: false,
    flash_runtime_dtypes: ["bf16"],
    supported_attention_modes: ["flash", "sdpa", "torch"],
    supported_attention_aliases: { sdpa: "torch", native: "torch" },
    ui_constraints: {
      ...baseUiConstraints,
      supports_adaptive_swap_capacity: true,
      accepted_attention_modes: ["flash", "native", "sdpa", "torch"],
    },
    pipeline_parallel: {
      ...pipelineParallel,
      runtime_available: false,
      runtime_backend: null,
      trainer_wired: false,
      supports_stage_block_swap: false,
      requires_batch_divisible_by_microbatches: false,
      block_container: "layers",
      default_num_blocks: 30,
      known_num_blocks: [30],
    },
  },
  {
    ...familyDefaults,
    name: "qwen_image_2_1",
    display_name: "Qwen Image 2.1",
    aliases: ["qwen21", "qwen_image_21", "qwen_image_2_1"],
    latent_cache_suffix: "_qwen_image_2_1.npz",
    pixel_alignment: 32,
    text_cache_suffix: "_qwen_image_2_1_te.safetensors",
    text_cache_schema: "qwen_image_2_1_te_v1",
    block_container: "transformer_blocks",
    default_num_blocks: 32,
    max_blocks_to_swap: 30,
    supported_network_specs: ["loha", "lokr", "lora"],
    plain_lora_only: true,
    supported_tasks: ["edit", "t2i"],
    supported_preview_tasks: ["edit", "t2i"],
    max_preview_references: 4,
    inference_lora_policy: "plain_single",
    image_test_flow_shift_default: 1,
    automatic_flow_shift: true,
    flash_runtime_dtypes: ["bf16"],
    supported_attention_modes: ["flash", "sdpa", "torch"],
    supported_attention_aliases: { sdpa: "torch", native: "torch" },
    ui_constraints: {
      ...baseUiConstraints,
      torch_compile: true,
      compile_dynamic_seq: true,
      compile_inductor_modes: ["default"],
      supports_adaptive_swap_capacity: false,
      accepted_attention_modes: ["flash", "native", "sdpa", "torch"],
    },
    pipeline_parallel: null,
  },
  {
    ...familyDefaults,
    name: "moss_image",
    display_name: "MOSS-Image",
    aliases: ["moss", "moss_image"],
    latent_cache_suffix: "_moss_image.npz",
    text_cache_suffix: "_moss_image_te_nf4.safetensors",
    text_cache_schema: "moss_image_te_v2",
    block_container: "layers",
    default_num_blocks: 42,
    max_blocks_to_swap: 40,
    supported_network_specs: ["lora"],
    plain_lora_only: true,
    inference_lora_policy: "plain_single",
    image_test_flow_shift_default: 5,
    automatic_flow_shift: false,
    flash_runtime_dtypes: null,
    supported_attention_modes: ["sdpa", "torch"],
    supported_attention_aliases: { sdpa: "torch" },
    ui_constraints: {
      ...baseUiConstraints,
      block_swap_transfer_dtypes: ["bf16", "int8"],
      supports_adaptive_swap_capacity: false,
      accepted_attention_modes: ["sdpa", "torch"],
    },
    pipeline_parallel: {
      ...pipelineParallel,
      supports_stage_block_swap: false,
      block_container: "layers",
      default_num_blocks: 42,
      known_num_blocks: [42],
    },
  },
];

export async function mockWorkspace(page: Page) {
  const writes: { path: string; body: unknown }[] = [];
  const unhandled: string[] = [];
  const imageData = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 480;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#d4e0e1";
    ctx.fillRect(0, 0, 480, 480);
    ctx.fillStyle = "#4c7b78";
    ctx.fillRect(30, 30, 200, 420);
    ctx.fillStyle = "#1c343a";
    ctx.beginPath();
    ctx.moveTo(240, 80);
    ctx.lineTo(450, 390);
    ctx.lineTo(245, 390);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#c7656d";
    ctx.fillRect(70, 130, 115, 205);
    ctx.fillStyle = "#fff";
    ctx.font = "20px sans-serif";
    ctx.fillText("STUDIO / 01", 270, 445);
    return canvas.toDataURL("image/png").split(",")[1];
  });
  const job = {
    id: "caption-1",
    state: "done",
    profile_name: "Studio captions",
    profile_id: "provider-a",
    dataset_file: dataset.path,
    total: 3,
    completed: 3,
    failed: 0,
    items: Array.from({ length: 3 }, (_, i) => ({
      id: `image-${i}`,
      name: `studio-${i + 1}.png`,
      file: `studio-${i + 1}.png`,
      url: `/api/config/dataset-presets/image?image=${i}`,
      state: "ready",
      caption: "abstract still life, geometric composition",
      proposed_caption:
        "Studio composition with crisp shapes, muted teal and a red accent.",
    })),
  };
  await page.routeWebSocket("**/ws/training", (ws) => {
    ws.onMessage(() => {});
  });
  await page.route(
    (url) => url.pathname.startsWith("/api/"),
    async (route) => {
      const url = new URL(route.request().url());
      const path = url.pathname;
      const method = route.request().method();
      const reply = (data: unknown, status = 200) =>
        route.fulfill({
          status,
          contentType: "application/json",
          body: JSON.stringify(data),
        });
      if (method !== "GET") {
        const body = route.request().postDataJSON();
        writes.push({ path, body });
        if (path === "/api/config/raw")
          return reply({ ok: false, error: "Fixture: readonly disk" }, 409);
        if (path === "/api/training/preflight")
          return reply({
            ok: true,
            summary: { errors: 0, warnings: 0, checks: 1 },
            checks: [{ level: "ok", key: "model", message: "Fixture ready" }],
          });
        return reply(
          { ok: false, error: `Fixture blocked command: ${path}` },
          409,
        );
      }
      if (path === "/api/config/data-dirs/suggest")
        return reply({ ok: true, source_exists: true, source_is_dir: true, source_image_count: 3, source_inspection_error: null });
      if (path === "/api/config/dataset-presets/cover")
        return reply({ ok: true, image: `data:image/png;base64,${imageData}`, reason: "" });
      if (
        path.endsWith("/dataset-presets/image") ||
        path === "/api/preview/image"
      )
        return route.fulfill({
          contentType: "image/png",
          body: Buffer.from(imageData, "base64"),
        });
      if (path === "/api/config/file-groups")
        return reply([
          { id: "imported", label: "Studio presets", files: [configFile] },
        ]);
      if (path === "/api/presets") return reply(["default", "low_vram"]);
      if (path === "/api/config/merged") return reply(config);
      if (path === "/api/config/model-blocks")
        return reply({ ok: true, block_count: 56, max_swap: 54 });
      if (path === "/api/config/raw")
        return reply({
          file: configFile.path,
          content: 'output_name = "studio-portrait"\nnetwork_dim = 32\n',
          meta: configFile,
        });
      if (path === "/api/config/model-families")
        return reply({ ok: true, items: modelFamilyCapabilities });
      if (path === "/api/config/steps")
        return reply({
          total_steps: 1600,
          steps_per_epoch: 12,
          train_image_count: 48,
          effective_batch_size: 4,
        });
      if (path === "/api/config/sample-prompts")
        return reply({
          file: "configs/sample_prompts.txt",
          content: "# Studio\nabstract still life --w 1024 --h 1024\n",
          prompts: ["abstract still life"],
        });
      if (path === "/api/settings/model-configs")
        return reply({
          items: [model],
          groups: [
            { id: "group-a", label: "Local models", item_ids: [model.id] },
          ],
          revision: "fixture-revision",
          default_id: model.id,
        });
      if (path === "/api/settings/model-path-status")
        return reply({ ok: true, kind: "file", size_bytes: 4096 });
      if (path === "/api/settings/distributed")
        return reply({ mode: "single", gpu_whitelist: [] });
      if (path === "/api/settings/global")
        return reply({
          output_root: "output/runs",
          ui_scale: 100,
          tagging_max_retained_jobs: 50,
          path_overrides: {
            configs_root: "",
            history_root: "",
            queue_root: "",
          },
          effective_paths: {
            configs_root: "/workspace/configs",
            history_root: "/workspace/history",
            queue_root: "/workspace/queue",
          },
          defaults: { output_root: "output/runs", ui_scale: 100 },
        });
      if (path === "/api/config/dataset-presets")
        return reply({
          ok: true,
          presets: [dataset],
          groups: [{ id: "studio", label: "Studio", files: [dataset] }],
        });
      if (path === "/api/config/dataset-presets/read")
        return reply({
          ok: true,
          file: dataset.path,
          name: "studio",
          content: "",
          datasets: [
            {
              source_dir: "images/studio",
              image_dir: "cache/studio",
              num_repeats: 1,
              settings: {},
            },
          ],
          defaults: { resolution: 1024, batch_size: 1 },
          readonly: false,
          summary: dataset.summary,
        });
      if (path === "/api/config/dataset-presets/images")
        return reply({
          ok: true,
          file: dataset.path,
          dataset_index: 0,
          dataset_label: "Studio",
          source: "source",
          source_label: "原始图目录",
          directory: "images/studio",
          directory_exists: true,
          caption_extension: ".txt",
          prefer_json_caption: false,
          caption_source_mode: "txt",
          caption_source_label: "TXT",
          caption_summary: "",
          count: 3,
          total: 3,
          limit: 120,
          images: job.items.map((item) => ({
            ...item,
            caption: {
              ok: true,
              file: item.file.replace(/\.png$/, ".txt"),
              extension: ".txt",
              source_mode: "txt",
              source_label: "TXT",
              detected_mode: "txt",
              format_label: "TXT",
              caption_count: 1,
              text: item.caption,
              truncated: false,
              length: item.caption.length,
            },
          })),
          row: {
            source_dir: "images/studio",
            image_dir: "cache/studio",
            num_repeats: 1,
            settings: {},
          },
          settings: { resolution: 1024, enable_bucket: true },
          message: "",
        });
      if (path === "/api/training/status")
        return reply({
          status: "running",
          task_id: "current-fixture",
          variant: "lora",
          preset: "default",
          job: "training",
          latest_progress: {
            current: 840,
            total: 1600,
            loss: 0.094,
            lr: 0.00002,
            rate: "2.73s/it",
          },
          latest_system: {
            vram_used_gb: 11.3,
            vram_total_gb: 24,
            gpu_temp: 67,
            gpu_util: 98,
          },
        });
      if (path === "/api/training/metrics") return reply(metrics);
      if (path === "/api/training/logs")
        return reply({
          records: [{ id: 1, line: "[training] step 840 / 1600 · loss=0.094" }],
        });
      if (path === "/api/training/gpus")
        return reply({
          gpus: [{ index: 0, name: "Fixture GPU", memory_total_gb: 24 }],
        });
      if (path === "/api/gpu/leases") return reply({ ok: true, leases: [] });
      if (path === "/api/training/queue")
        return reply({
          ok: true,
          paused: true,
          status: "idle",
          summary: { total: 3, queued: 2, error: 1 },
          items: [0, 1, 2].map((i) => ({
            id: `queue-${i}`,
            state: i === 2 ? "error" : "queued",
            variant: "lora",
            preset: "default",
            source_config_file: configFile.path,
            runtime_config_file: `output/runs/queue-${i}/runtime.toml`,
            attempt: 1,
            max_attempts: 2,
            message:
              i === 2 ? "Out of memory: review the memory configuration" : "",
          })),
        });
      if (path === "/api/training/history")
        return reply({ ok: true, tasks: [task] });
      if (path === "/api/training/history/collections/settings")
        return reply({
          collection_order: ["Portrait studies"],
          config_group_order: {},
        });
      if (path === "/api/training/history/fixture-run")
        return reply({
          ok: true,
          task,
          metrics,
          logs: [{ line: "[training] completed 1600 steps" }],
          system: [],
          config_toml: "network_dim = 32",
        });
      if (path === "/api/training/history/fixture-run/artifacts")
        return reply({ ok: true, task_id: "fixture-run", artifacts: [
          { key: "logs", name: "logs.jsonl", state: "available", size_bytes: 1000 },
          { key: "runtime-config", state: "missing", message: "未保存或文件已不存在" },
        ] });
      if (path === "/api/preview/images")
        return reply({
          images: [{ name: "step-1000.png", file: "step-1000.png" }],
        });
      if (path === "/api/preview/weights")
        return reply({
          weights: [
            {
              file: "model.safetensors",
              name: "model.safetensors",
              size_bytes: 96000000,
            },
          ],
        });
      if (path === "/api/captioning/profiles") return reply(profiles);
      if (path === "/api/captioning/caption-snapshots")
        return reply({ ok: true, snapshots: [] });
      if (path === "/api/captioning/jobs") return reply({ jobs: [job] });
      if (path === "/api/captioning/jobs/caption-1")
        return reply({ ok: true, job });
      if (path === "/api/captioning/logs") return reply({ lines: [] });
      if (path === "/api/captioning/prompt-presets")
        return reply({
          presets: [
            {
              id: "prompt",
              name: "Studio captions",
              system_prompt: "",
              user_prompt: "Describe the image.",
              builtin: true,
            },
          ],
        });
      if (path === "/api/captioning/model-assets")
        return reply({
          assets: [
            {
              id: "fixture-asset",
              label: "Local caption model",
              state: "installed",
              installed: true,
              total_size: 400000000,
              repo_id: "fixture/model",
              license: "Apache 2.0",
            },
          ],
          downloads: [],
        });
      if (path === "/api/captioning/tag-dictionary")
        return reply({
          state: "missing",
          installed: false,
          source_name: "Tag dictionary",
          entry_count: 0,
          download_size: 40000000,
        });
      unhandled.push(`${method} ${path}`);
      return reply({ ok: false, error: `Unhandled fixture: ${path}` }, 501);
    },
  );
  return { writes, unhandled };
}
