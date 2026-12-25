import { afterEach, describe, expect, it, vi } from "vitest";
import type { TrainingConfigGroup } from "../../api/trainingContext";
import {
  enqueueTrainingGroup,
  groupQueueItems,
  queueableTrainingFiles,
} from "./trainingGroupQueue";

describe("training group queue entries", () => {
  afterEach(() => vi.unstubAllGlobals());

  const group: TrainingConfigGroup = {
    id: "imported",
    label: "Imported",
    methods_subdir: "imported",
    files: [
      {
        path: "configs/imported/first.toml",
        filename: "first.toml",
        label: "First",
        method: "lora",
        trainable: true,
      },
      {
        path: "configs/imported/second.toml",
        filename: "second.toml",
        trainable: true,
      },
      { path: "configs/datasets/data.toml", trainable: true },
      { path: "configs/imported/readonly.toml", trainable: false },
    ],
  };

  it("keeps only trainable configs in group order and supplies a stable request", () => {
    const files = queueableTrainingFiles(group);
    expect(files.map((file) => file.path)).toEqual([
      "configs/imported/first.toml",
      "configs/imported/second.toml",
    ]);
    expect(groupQueueItems(files, "low_vram", group)).toEqual([
      {
        variant: "lora",
        preset: "low_vram",
        methods_subdir: "imported",
        config_file: "configs/imported/first.toml",
        filename: "first.toml",
        label: "First",
        confirm_preprocess: true,
      },
      {
        variant: "second",
        preset: "low_vram",
        methods_subdir: "imported",
        config_file: "configs/imported/second.toml",
        filename: "second.toml",
        label: "second.toml",
        confirm_preprocess: true,
      },
    ]);
  });

  it("requires explicit acknowledgement of batch enqueue", async () => {
    const files = queueableTrainingFiles(group);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ queued_count: 2 })));
    await expect(
      enqueueTrainingGroup(group, files, "default", []),
    ).rejects.toMatchObject({ status: 0, payload: null });
  });

  it("preserves the queued prefix and failed item on partial rejection", async () => {
    const files = queueableTrainingFiles(group);
    const payload = {
      ok: false,
      queued_count: 1,
      requested_count: 2,
      failures: [{ index: 1, config_file: files[1].path, error: "配置无法冻结" }],
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(payload)));
    await expect(
      enqueueTrainingGroup(group, files, "default", []),
    ).rejects.toMatchObject({ status: 200, payload });
  });
});
