import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderInApp } from "../../test/renderInApp";
import { BaseQuantizePage } from "./BaseQuantizePage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const qtip = {
  id: "qtip_1mad",
  label: "QTIP 1MAD × AQLoRA",
  description: "QTIP",
  supported_families: ["qwen_image_2_1", "krea2_raw"],
  family_capabilities: {
    qwen_image_2_1: { source_kinds: ["file"], default_aqlora_scope: "main-blocks" },
    krea2_raw: { source_kinds: ["file"], default_aqlora_scope: "main-blocks" },
  },
  presets: [
    {
      id: "qtip_4b_base",
      label: "4-bit 平衡推荐",
      description: "通用 4-bit 基础配置",
      params: { bits: 4, L: 10, encoder_mode: "base", aqlora_scope: "main-blocks", keep_bf16_ratio: 0.103 },
    },
    {
      id: "qtip_3b_scale_refit",
      label: "3-bit Scale Refit",
      description: "迭代尺度重拟合",
      params: { bits: 3, L: 8, encoder_mode: "scale_refit", scale_refit_iters: 2, keep_bf16_ratio: 0.103 },
    },
    {
      id: "qtip_2b_diag_h",
      label: "2-bit Diag-H 探索",
      description: "对角 Hessian 编码",
      params: { bits: 2, L: 8, encoder_mode: "diag_h", keep_bf16_ratio: 0.103 },
      requires_hessian_dir: true,
    },
  ],
  defaults: {
    bits: 4,
    L: 10,
    encoder_mode: "base",
    aqlora_scope: "main-blocks",
    keep_bf16_ratio: 0.103,
    score_device: "cpu",
    quantize_device: "cpu",
  },
  options: {
    bits: [4, 3, 2],
    encoder_modes: ["base", "scale_refit", "diag_h", "block_ldlq"],
    aqlora_scopes: ["main-blocks", "main-mlp"],
    aqlora_metrics: ["rel_l2", "mse"],
    aqlora_budget_modes: ["param_ratio", "layer_ratio"],
    score_quant_formats: ["nf4", "higgs_2d4b"],
    devices: ["cpu", "cuda"],
  },
};

const mixed = {
  id: "mixed_nf4",
  label: "Mixed NF4",
  description: "Mixed NF4",
  supported_families: ["qwen_image_2_1", "krea2_raw", "anima"],
  family_capabilities: {
    qwen_image_2_1: { source_kinds: ["file"], policies: ["main-mlp", "all-linear", "aqlora"] },
    krea2_raw: { source_kinds: ["file"], policies: ["main-mlp", "aqlora"] },
    anima: { source_kinds: ["file"], policies: ["main-mlp", "aqlora"], default_aqlora_scope: "main-mlp" },
  },
  presets: [
    { id: "nf4_main_mlp", label: "Main-MLP", description: "Main MLP", params: { policy: "main-mlp" } },
    { id: "nf4_aqlora", label: "AQLoRA", description: "AQLoRA", params: { policy: "aqlora", keep_bf16_ratio: 0.15 } },
    { id: "nf4_all_linear", label: "All-Linear", description: "All Linear", params: { policy: "all-linear" }, supported_families: ["qwen_image_2_1"] },
  ],
  defaults: { policy: "main-mlp", keep_bf16_ratio: 0.15, score_device: "cpu", quantize_device: "cpu" },
  options: {
    policies: ["main-mlp", "all-linear", "aqlora"],
    aqlora_scopes: ["main-blocks", "main-mlp"],
    aqlora_metrics: ["rel_l2", "mse"],
    aqlora_budget_modes: ["layer_ratio", "param_ratio"],
    devices: ["cpu", "cuda"],
  },
};

const catalog = {
  ok: true,
  formats: [qtip, mixed],
  families: [
    { id: "qwen_image_2_1", label: "Qwen Image 2.1" },
    { id: "krea2_raw", label: "Krea-2" },
    { id: "anima", label: "Anima" },
    { id: "moss_image", label: "MOSS" },
  ],
  cpu_info: { logical_cores: 16 },
  gpu_busy: false,
  gpu_busy_reason: null,
};

const idle = {
  ok: true,
  status: "idle" as const,
  running: false,
  action: null,
  format: null,
  family: null,
  error: null,
  started_at_text: "",
  finished_at_text: "",
  elapsed_sec: 0,
  logs: [] as string[],
  last_request: {},
  plan_report: null,
  result: null,
  verify_result: null,
  history: [],
};

const realHybridPlan = {
  family: "qwen_image_2_1",
  policy: "hybrid-aqlora",
  quant_format: "nf4",
  keep_bf16_ratio: 0.2,
  estimated_bytes: 2 * 1024 * 1024 * 1024,
  effective_bpw: 4.35,
  candidate_count: 5,
  kept_candidate_count: 1,
  quantized_modules: ["blocks.0.mlp.w1", "blocks.0.mlp.w2", "blocks.0.mlp.w3", "blocks.0.attn.qkv"],
  kept_bf16_modules: ["blocks.0.attn.out"],
};

const realQtipConvert = {
  output: "/models/qwen-qtip.safetensors",
  family: "qwen_image_2_1",
  policy: "qtip-1mad-aqlora-v1",
  bytes: 1024 * 1024 * 1024,
  quantized_weights: 4,
  kept_bf16_weights: 1,
  effective_bpw: 3.12,
  qtip_config: { bits: 3, L: 8 },
  encoder_mode: "scale_refit",
  aqlora: {
    keep_bf16_ratio: 0.2,
    kept_bf16_modules: ["blocks.0.attn.out"],
  },
};

function setup(options: { initialRunning?: boolean; asyncLifecycle?: boolean } = {}) {
  const { initialRunning = false, asyncLifecycle = true } = options;
  let currentStatus: Record<string, unknown> = {
    ...idle,
    running: initialRunning,
    status: initialRunning ? "running" : "idle",
  };
  let statusPollCount = 0;
  const calls: { url: string; body?: Record<string, unknown> }[] = [];

  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined;
      calls.push({ url, body });

      if (url === "/api/base-quantize/catalog") return jsonResponse(catalog);
      if (url.startsWith("/api/training/gpus")) {
        return jsonResponse({
          ok: true,
          gpus: [
            { index: 0, name: "GTX 1050", memory_total_gb: 4.0, memory_used_gb: 1.5, gpu_util: 0 },
            { index: 1, name: "RTX 3090", memory_total_gb: 20.0, memory_used_gb: 0.5, gpu_util: 0 },
          ],
          stale: false,
        });
      }
      if (url === "/api/settings/model-configs") {
        return jsonResponse({
          ok: true,
          items: [
            { id: "saved", name: "Saved Qwen", model_family: "qwen_image_2_1", pretrained_model_name_or_path: "/models/qwen.safetensors" },
            { id: "saved-anima", name: "Saved Anima", model_family: "anima", pretrained_model_name_or_path: "/models/anima.safetensors" },
          ],
          default_id: "saved",
          revision: "1",
        });
      }
      if (url.endsWith("/suggest-output")) {
        return jsonResponse({
          ok: true,
          output: "/models/qwen_qtip_4b_l10.safetensors",
          filename: "qwen_qtip_4b_l10.safetensors",
          source_bytes: 1000,
          estimated_bytes: 500,
          free_bytes: 10000,
          enough_space: true,
          exists: false,
        });
      }
      if (url.endsWith("/suggest-hessian")) {
        return jsonResponse({
          ok: true,
          output_dir: "/output/qtip-hessian/krea_hessian_diag_h",
          dirname: "krea_hessian_diag_h",
          source_bytes: 1000,
          estimated_bytes: 16 * 1024 * 1024,
          free_bytes: 20 * 1024 * 1024 * 1024,
          enough_space: true,
          exists: false,
          existing_files: 0,
        });
      }
      if (url.endsWith("/collect-hessian")) {
        currentStatus = {
          ...idle,
          status: "completed",
          action: "collect_hessian",
          result: {
            collected: 8,
            skipped: 2,
            total_modules: 10,
            num_samples: 12,
            mode: "diag_h",
            stream_blocks: true,
          },
          logs: ["[qtip-hessian] pass 1/1 saved 8 modules (8/8)"],
        };
        return jsonResponse(currentStatus);
      }
      if (url.endsWith("/plan")) {
        if (asyncLifecycle) {
          statusPollCount = 0;
          currentStatus = { ...idle, status: "running", running: true, action: "plan", logs: ["scoring layers..."] };
          return jsonResponse(currentStatus);
        }
        currentStatus = { ...idle, status: "completed", action: "plan", plan_report: realHybridPlan, logs: ["plan done"] };
        return jsonResponse(currentStatus);
      }
      if (url.endsWith("/start")) {
        currentStatus = {
          ...idle,
          status: "completed",
          action: "verify",
          result: realQtipConvert,
          verify_result: { quantized_weights: 4, kept_bf16_weights: 1, qtip_config: { bits: 3, L: 8 }, aqlora: realQtipConvert.aqlora },
          logs: ["converted and verified"],
          history: [
            {
              id: "job-1",
              action: "convert",
              format: "qtip_1mad",
              family: "qwen_image_2_1",
              source: "/models/qwen.safetensors",
              output: "/models/qwen-qtip.safetensors",
              status: "completed",
              verified: true,
              finished_at_text: "2026-12-14T15:00:00+08:00",
            },
          ],
        };
        return jsonResponse(currentStatus);
      }
      if (url.endsWith("/verify")) {
        currentStatus = { ...idle, status: "completed", action: "verify", verify_result: { quantized_weights: 4, kept_bf16_weights: 1, qtip_config: { bits: 3, L: 8 } }, logs: ["verified"] };
        return jsonResponse(currentStatus);
      }
      if (url.endsWith("/stop")) {
        currentStatus = { ...idle, status: "stopped", running: false };
        return jsonResponse(currentStatus);
      }
      if (url === "/api/base-quantize/status") {
        statusPollCount += 1;
        if (asyncLifecycle && currentStatus.running && currentStatus.action === "plan" && statusPollCount >= 1) {
          currentStatus = { ...idle, status: "completed", running: false, action: "plan", plan_report: realHybridPlan, logs: ["plan done"] };
        }
        return jsonResponse(currentStatus);
      }
      throw new Error(`Unexpected ${url}`);
    }),
  );

  renderInApp(<BaseQuantizePage />);
  return calls;
}

it("loads catalog, shows source hint, and fills saved configs", async () => {
  setup({ asyncLifecycle: false });
  expect(await screen.findByRole("heading", { name: "基座量化" })).toBeInTheDocument();
  await screen.findByLabelText("量化格式");
  expect(screen.getByText("支持单个 BF16 .safetensors 文件")).toBeInTheDocument();
  expect(screen.getByLabelText("DiT 源路径")).toHaveValue("");
  await userEvent.setup().selectOptions(screen.getByRole("combobox", { name: "已保存模型快速填入" }), "saved");
  expect(screen.getByLabelText("DiT 源路径")).toHaveValue("/models/qwen.safetensors");
});

it("filters families, policies, and hides unused AQLoRA controls in mixed_nf4", async () => {
  const calls = setup({ asyncLifecycle: false });
  await screen.findByLabelText("量化格式");
  const user = userEvent.setup();

  expect(screen.queryByRole("option", { name: "Anima" })).not.toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("量化格式"), "mixed_nf4");
  expect(screen.queryByRole("option", { name: "MOSS" })).not.toBeInTheDocument();

  await user.click(screen.getByText("高级参数"));
  expect(screen.queryByLabelText("AQLoRA 候选范围")).not.toBeInTheDocument();

  await user.selectOptions(screen.getByLabelText("模型族"), "krea2_raw");
  expect(screen.queryByRole("option", { name: "all-linear" })).not.toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("模型族"), "qwen_image_2_1");
  expect(screen.getByRole("option", { name: "all-linear" })).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "AQLoRA" }));
  expect(screen.getByLabelText("AQLoRA 候选范围")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "All-Linear" }));
  expect(screen.getByRole("button", { name: "All-Linear" })).toHaveAttribute("aria-pressed", "true");

  await user.type(screen.getByLabelText("DiT 源路径"), "/models/qwen.safetensors");
  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/plan"))).toBe(true));
  const planParams = calls.find(({ url }) => url.endsWith("/plan"))?.body?.params as Record<string, unknown>;
  expect(planParams).toMatchObject({ policy: "all-linear" });
  expect(planParams).not.toHaveProperty("bits");
  expect(planParams).not.toHaveProperty("aqlora_scope");

  await user.selectOptions(screen.getByLabelText("量化格式"), "qtip_1mad");
  await user.selectOptions(screen.getByRole("combobox", { name: "已保存模型快速填入" }), "saved-anima");
  expect(screen.getByLabelText("量化格式")).toHaveValue("mixed_nf4");
  expect(screen.getByLabelText("模型族")).toHaveValue("anima");
  await user.click(screen.getByRole("button", { name: "AQLoRA" }));
  const scope = screen.getByLabelText("AQLoRA 候选范围");
  expect(scope).toHaveValue("main-mlp");
  expect(within(scope).queryByRole("option", { name: "main-blocks" })).toBeNull();
  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  await waitFor(() => expect(calls.filter(({ url }) => url.endsWith("/plan"))).toHaveLength(2));
  expect(calls.filter(({ url }) => url.endsWith("/plan")).at(-1)?.body).toMatchObject({
    family: "anima", format: "mixed_nf4", params: { policy: "aqlora", aqlora_scope: "main-mlp" },
  });
});

it("updates UI from running to completed via status polling and renders real QTIP schemas", async () => {
  const calls = setup({ asyncLifecycle: true });
  await screen.findByLabelText("量化格式");
  const user = userEvent.setup();

  expect(screen.getByRole("button", { name: "4-bit 平衡推荐" })).toHaveAttribute("aria-pressed", "true");
  await user.type(screen.getByLabelText("DiT 源路径"), "/models/source.safetensors");
  await user.selectOptions(screen.getByLabelText("分层 L"), "auto");
  await user.click(screen.getByRole("button", { name: "自动建议路径" }));
  await waitFor(() => expect(screen.getByLabelText("输出路径")).toHaveValue("/models/qwen_qtip_4b_l10.safetensors"));

  await user.click(screen.getByText("高级参数"));
  await user.clear(screen.getByLabelText("校准序列长度 (seq_len)"));
  await user.type(screen.getByLabelText("校准序列长度 (seq_len)"), "2048");

  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  await waitFor(() => expect(screen.getByText(/running/)).toBeInTheDocument());

  await user.click(screen.getByRole("button", { name: "刷新" }));
  expect(await screen.findByRole("heading", { name: "分层计划" })).toBeInTheDocument();
  expect(screen.getByText("plan done")).toBeInTheDocument();
  expect(screen.queryByText(/blocks\.0\.mlp\.w1,/)).not.toBeInTheDocument();
  const statusPanel = document.querySelector('[data-tour="base-quantize-status"]') as HTMLElement;
  expect(within(statusPanel).getByText("量化模块").closest(".tool-metric")).toHaveTextContent("4");
  expect(within(statusPanel).getByText("保留 BF16").closest(".tool-metric")).toHaveTextContent("1");
  expect(within(statusPanel).getByText("20.0%")).toBeInTheDocument();
  expect(within(statusPanel).getByText("4.35 bpw")).toBeInTheDocument();

  const planBody = calls.find(({ url }) => url.endsWith("/plan"))?.body?.params as Record<string, unknown>;
  expect(planBody).toMatchObject({ bits: 4, L: null, seq_len: 2048 });

  await user.click(screen.getByRole("button", { name: "2-bit Diag-H 探索" }));
  expect(screen.getByLabelText("Hessian 目录（必填）")).toBeRequired();
  await user.type(screen.getByLabelText("Hessian 目录（必填）"), "/data/hessian");

  const writeText = vi.fn(async () => undefined);
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  await user.click(screen.getByRole("button", { name: "开始量化" }));
  expect(await screen.findByText("3-bit · L=8 · scale_refit")).toBeInTheDocument();
  expect(screen.getByText("3.12 bpw")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "复制输出路径" }));
  expect(writeText).toHaveBeenCalledWith("/models/qwen-qtip.safetensors");
  expect(await screen.findByRole("button", { name: "已复制" })).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "仅校验输出 (Verify)" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/verify"))).toBe(true));
});

it("stops an active task", async () => {
  const calls = setup({ initialRunning: true });
  await screen.findByLabelText("量化格式");
  await userEvent.setup().click(screen.getByRole("button", { name: "停止任务" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/stop"))).toBe(true));
});

it("selects GPU, configures CPU quantization resources, and toggles field help popovers", async () => {
  localStorage.removeItem("dragon-next.base-quantize-gpu.v1");
  const calls = setup({ asyncLifecycle: false });
  await screen.findByLabelText("量化格式");
  const user = userEvent.setup();

  expect(await screen.findByText("主机 16 逻辑核")).toBeInTheDocument();
  const gpu1Radio = await screen.findByRole("radio", { name: "GPU 1 · RTX 3090" });
  expect(gpu1Radio).toBeChecked();

  await user.selectOptions(screen.getByLabelText("量化设备"), "cuda");
  await user.click(screen.getByRole("radio", { name: "GPU 0 · GTX 1050" }));
  await user.click(screen.getByRole("button", { name: "后台省资源 (4核)" }));
  expect(screen.getByLabelText("CPU 线程数")).toHaveValue(4);
  expect(screen.getByLabelText("算子间线程数")).toHaveValue(1);
  expect(screen.getByLabelText("CPU 调度优先级")).toHaveValue("low");

  await user.click(screen.getByRole("button", { name: "查看位宽帮助" }));
  expect(await screen.findByRole("note", { name: "位宽说明" })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "关闭字段帮助" }));
  expect(screen.queryByRole("note", { name: "位宽说明" })).not.toBeInTheDocument();

  await user.type(screen.getByLabelText("DiT 源路径"), "/models/krea.safetensors");
  await user.click(screen.getByRole("button", { name: "预估分层 (Plan)" }));
  await waitFor(() => expect(calls.some(({ url }) => url.endsWith("/plan"))).toBe(true));
  const planBody = calls.find(({ url }) => url.endsWith("/plan"))?.body as Record<string, unknown>;
  expect(planBody.gpu_index).toBe(0);
  expect(planBody.cpu_priority).toBe("low");
  expect(planBody.params).toMatchObject({ quantize_device: "cuda", threads: 4, interop_threads: 1 });

  await user.click(screen.getByRole("button", { name: "刷新 GPU 列表" }));
  await waitFor(() => expect(calls.some(({ url }) => url === "/api/training/gpus?refresh=1")).toBe(true));
});

it("suggests Hessian directory and runs inline Hessian collection", async () => {
  localStorage.removeItem("dragon-next.base-quantize-gpu.v1");
  const calls = setup({ asyncLifecycle: false });
  await screen.findByLabelText("量化格式");
  const user = userEvent.setup();

  await screen.findByRole("radio", { name: "GPU 1 · RTX 3090" });
  await user.type(screen.getByLabelText("DiT 源路径"), "/models/krea.safetensors");
  await user.click(screen.getByRole("button", { name: "2-bit Diag-H 探索" }));

  await user.click(screen.getByRole("button", { name: "自动建议目录" }));
  await waitFor(() =>
    expect(screen.getByLabelText("Hessian 目录（必填）")).toHaveValue("/output/qtip-hessian/krea_hessian_diag_h"),
  );

  await user.click(screen.getByRole("button", { name: "在线采集 Hessian" }));
  await user.selectOptions(screen.getByLabelText("校准来源"), "synthetic");
  await user.click(screen.getByRole("button", { name: "开始采集 Hessian" }));

  expect(await screen.findByRole("heading", { name: "Hessian 采集结果" })).toBeInTheDocument();
  const statusPanel = document.querySelector('[data-tour="base-quantize-status"]') as HTMLElement;
  expect(within(statusPanel).getByText("已采集模块").closest(".tool-metric")).toHaveTextContent("8");
  expect(within(statusPanel).getByText("跳过续传").closest(".tool-metric")).toHaveTextContent("2");
  expect(within(statusPanel).getByText("diag_h · 流式")).toBeInTheDocument();

  const collectBody = calls.find(({ url }) => url.endsWith("/collect-hessian"))?.body as Record<string, unknown>;
  expect(collectBody.output_dir).toBe("/output/qtip-hessian/krea_hessian_diag_h");
  expect(collectBody.gpu_index).toBe(1);
  expect(collectBody.params).toMatchObject({
    mode: "diag_h",
    synthetic: true,
    device: "cuda",
    stream_blocks: true,
    resume: true,
  });
});
