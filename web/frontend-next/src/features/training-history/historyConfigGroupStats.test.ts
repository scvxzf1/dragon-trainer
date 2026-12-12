import { describe, expect, it } from "vitest";
import { splitConfigPrefixByNeighbors } from "./historyDisplay";
import { buildConfigGroupSummaries, mergeConfigGroupSummaries, sortConfigGroupSummaries } from "./historyConfigGroupStats";

describe("config group summaries", () => {
  it("weakens shared filename prefixes without splitting unrelated names", () => {
    expect(splitConfigPrefixByNeighbors(["codex-hot-moss-fp16-pp-resume-target.toml", "codex-hot-moss-fp16-pp-resume.toml", "Portrait A"])).toEqual([
      { prefix: "codex-hot-moss-fp16-pp-", suffix: "resume-target.toml" },
      { prefix: "codex-hot-moss-fp16-pp-", suffix: "resume.toml" },
      { prefix: "", suffix: "Portrait A" },
    ]);
  });
  it("keeps loaded and current-filter counts distinct and sorts groups", () => {
    const all = [
      { id: "a", group: "A", history_group_key: "ka", history_group_label: "Alpha", model_family: "anima", job: "training", state: "error", started_at: 10 },
      { id: "b", group: "A", history_group_key: "ka", history_group_label: "Alpha", model_family: "moss_image", job: "training", state: "idle", started_at: 20, archived: true },
      { id: "c", group: "B", history_group_key: "kb", history_group_label: "Beta", model_family: "qwen_image_2_1", job: "preprocess", state: "running", started_at: 30 },
    ];
    const groups = buildConfigGroupSummaries(all, [all[0]], "all");
    expect(groups.find(g => g.key === "ka")).toMatchObject({ loadedCount: 2, visibleCount: 1, errorCount: 1, archivedCount: 1, modelFamily: "moss_image" });
    expect(groups.find(g => g.key === "kb")).toMatchObject({ modelFamily: "qwen_image_2_1" });
    expect(sortConfigGroupSummaries(groups, "errors")[0].key).toBe("ka");
    expect(sortConfigGroupSummaries(groups, "recent")[0].key).toBe("kb");
    expect(sortConfigGroupSummaries(groups, "count")[0].key).toBe("ka");
    expect(sortConfigGroupSummaries(groups, "name")[0].key).toBe("ka");
  });
});
it('merges distinct loaded IDs and compares the newest trainings across groups', () => {
  const tasks = ['a','b','a'].map((key, i) => ({ id: String(i), history_group_key: key, job: 'training', started_at: i + 1 }));
  const groups = buildConfigGroupSummaries(tasks, tasks.slice(1), 'all');
  expect(mergeConfigGroupSummaries(groups, tasks)).toMatchObject({ loadedCount: 3, visibleCount: 2, trainingIds: ['2','1','0'] });
});
