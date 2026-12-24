import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { useState } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { fieldsForConfig, filterTrainingFields } from "./fieldCatalog";
import { isMemoryField, type PresetUndo } from "./memoryOptimization";
import { draftFromMerged, type TrainingDraft } from "./trainingForm";
import { TrainingFieldHelpProvider } from "./TrainingFieldHelpPreference";
import { TrainingMemoryOptimizationView } from "./TrainingMemoryOptimizationView";

vi.mock("./TrainingDistributedCard", () => ({
  TrainingDistributedCard: () => <div data-testid="mock-distributed-card">分布式设备卡</div>,
}));

afterEach(cleanup);

function renderMemoryView(initial: TrainingDraft) {
  const allFields = fieldsForConfig(initial);
  const baseline = draftFromMerged(initial, allFields);

  function Harness() {
    const [draft, setDraft] = useState<TrainingDraft>(baseline);
    const [fieldSearch, setFieldSearch] = useState("");
    const [fieldView, setFieldView] = useState("applicable");
    const [undo, setUndo] = useState<PresetUndo | null>(null);
    const visible = filterTrainingFields(allFields, draft, baseline, fieldSearch, fieldView, "lora").filter(isMemoryField);

    const state = {
      draft,
      baseline,
      setDraft,
      fields: allFields,
      ownKeys: new Set<string>(),
      selectedFile: { path: "configs/imported/test.toml", method: "lora" },
      locked: false,
      busy: false,
      restoreDefaultsBlocked: false,
      capabilities: { error: null },
      context: { isPending: false },
      rawQuery: { isPending: false },
      fieldSearch,
      setFieldSearch,
      fieldView,
      setFieldView,
      preview: { reset: vi.fn() },
      preflight: { reset: vi.fn() },
    } as never;

    return (
      <MemoryRouter>
        <TrainingFieldHelpProvider>
          <TrainingMemoryOptimizationView
            state={state}
            fields={visible}
            defaults={baseline}
            inventory={{ block_count: 28, max_swap: 26 }}
            undo={undo}
            onUndoChange={setUndo}
          />
        </TrainingFieldHelpProvider>
      </MemoryRouter>
    );
  }

  return render(<Harness />);
}

it("renders linked 5-stage pipeline, nests active children, folds inactive options, and applies one-click fixes with undo", async () => {
  const user = userEvent.setup();
  renderMemoryView({
    model_family: "anima",
    mixed_precision: "bf16",
    base_compute: "w8a8_jetfire",
    blocks_to_swap: 0,
    block_swap_transfer_dtype: "int8",
    gradient_checkpointing: true,
  });

  const deck = screen.getByRole("region", { name: "当前显存优化链路" });
  expect(within(deck).getByText("Anima")).toBeInTheDocument();
  expect(within(deck).getByText("28 块 · 上限交换 26")).toBeInTheDocument();
  expect(within(deck).getByText("1 处冲突待处理")).toBeInTheDocument();
  expect(within(deck).getByRole("link", { name: "离线基座量化" })).toHaveAttribute("href", "/base-quantize");

  // Jetfire child controls are nested under base_compute instead of scattered flat
  const computeSection = document.getElementById("memory-compute")!;
  const jetfirePanel = computeSection.querySelector('.training-dependent-panel[data-parent-key="base_compute"]') as HTMLElement;
  expect(jetfirePanel).not.toBeNull();
  expect(within(jetfirePanel).getByLabelText("Jetfire 前反向模式")).toBeInTheDocument();

  // Extended engineering groups (diagnostics, cache, preprocess) stay collapsed behind toggle by default
  expect(document.getElementById("memory-diagnostics")).toBeNull();
  await user.click(screen.getByRole("button", { name: /扩展与工程调优/ }));
  expect(document.getElementById("memory-diagnostics")).not.toBeNull();

  // Conflict banner provides one-click fix that resolves warning and enables undo
  const warningsBanner = screen.getByRole("region", { name: "组合冲突提醒" });
  await user.click(within(warningsBanner).getByRole("button", { name: "改为 BF16 传输" }));
  expect(screen.queryByRole("region", { name: "组合冲突提醒" })).not.toBeInTheDocument();
  expect(within(deck).getByText("组合无明显冲突")).toBeInTheDocument();

  // Undo restores the pre-fix value
  const undoBtn = screen.getByRole("button", { name: /撤回「修正：改为 BF16 传输」/ });
  expect(undoBtn).toBeEnabled();
  await user.click(undoBtn);
  expect(screen.getByRole("region", { name: "组合冲突提醒" })).toBeInTheDocument();
});

it.each([
  ["anima", "合并残差门控与后续归一化"],
  ["z_image", "峰值 allocated 增加约 84.5 MiB"],
])("keeps Jetfire nonlinear selectable with %s eager DiT auto and shows the tradeoff", async (model_family, tradeoff) => {
  const user = userEvent.setup();
  renderMemoryView({ model_family, base_compute: "bf16", torch_compile: false, dit_triton_fusion: "auto" });
  await user.selectOptions(screen.getByLabelText("底模计算路径"), "w8a8_jetfire");
  const fusion = screen.getByRole("switch", { name: /Jetfire 融合非线性/ });
  expect(fusion).not.toBeChecked();
  await user.click(fusion);
  expect(fusion).toBeChecked();
  await user.click(screen.getByRole("button", { name: /查看Jetfire 融合非线性/ }));
  const help = await screen.findByRole("dialog", { name: /Jetfire 融合非线性/ });
  expect(help).not.toHaveTextContent("切换到 Jetfire 时自动开启");
  expect(help).toHaveTextContent(tradeoff);
});

it("enables fusion when selecting Jetfire but respects manual changes in both modes", async () => {
  const user = userEvent.setup();
  renderMemoryView({ model_family: "krea2_raw", base_compute: "bf16" });
  await user.selectOptions(screen.getByLabelText("底模计算路径"), "w8a8_jetfire");
  const fusion = screen.getByRole("switch", { name: /Jetfire 融合非线性/ });
  expect(fusion).toBeChecked();
  await user.click(fusion);
  await user.selectOptions(screen.getByLabelText("Jetfire 前反向模式"), "forward_int8_backward_bf16");
  expect(fusion).not.toBeChecked();
  await user.click(screen.getByRole("button", { name: /查看Jetfire 融合非线性/ }));
  const help = await screen.findByRole("dialog", { name: /Jetfire 融合非线性/ }, { timeout: 5000 });
  expect(help).toHaveTextContent("切换到 Jetfire 时自动开启");
  expect(within(help).getByText("当前值").parentElement).toHaveTextContent("关闭");
});

it("previews preset field diffs before applying and updates draft reversibly", async () => {
  const user = userEvent.setup();
  renderMemoryView({
    model_family: "anima",
    mixed_precision: "bf16",
    base_compute: "bf16",
    blocks_to_swap: 0,
    auto_block_swap: false,
    gradient_checkpointing: true,
    selective_checkpoint: "off",
  });

  const presetSection = screen.getByRole("region", { name: "显存优化预设" });
  const swapCard = within(presetSection).getByText("重算 + 块交换").closest("article")!;
  await user.hover(swapCard);
  expect(within(presetSection).getByText(/「重算 \+ 块交换」将修改/)).toBeInTheDocument();
  expect(within(presetSection).getByText("8 块")).toBeInTheDocument();

  await user.click(within(presetSection).getByRole("button", { name: "应用预设「重算 + 块交换」" }));
  const deck = screen.getByRole("region", { name: "当前显存优化链路" });
  expect(within(deck).getByText("手动 8 块")).toBeInTheDocument();

  // Dependent swap children immediately mount inline under blocks_to_swap
  const residency = document.getElementById("memory-residency")!;
  expect(residency.querySelector('.training-dependent-panel[data-parent-key="blocks_to_swap"]')).not.toBeNull();
});
