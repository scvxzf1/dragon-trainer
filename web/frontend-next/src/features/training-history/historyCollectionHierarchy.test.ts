import { describe, expect, it } from "vitest";
import {
  buildCollectionTree,
  formatCollectionBadge,
  formatCollectionFilterLabel,
  joinCollectionPath,
  matchesCollectionFilter,
  parseCollectionFilter,
  splitCollectionPath,
  updateCollectionSettingsForMutation,
} from "./historyCollectionHierarchy";

describe("historyCollectionHierarchy", () => {
  it("parses and joins up to two collection levels safely", () => {
    expect(splitCollectionPath("历史遗留问题")).toEqual({ parent: "历史遗留问题", child: "" });
    expect(splitCollectionPath("历史遗留问题 / Anima")).toEqual({ parent: "历史遗留问题", child: "Anima" });
    expect(splitCollectionPath("  /A/B/C/ ")).toEqual({ parent: "A", child: "B C" });
    expect(joinCollectionPath("历史遗留问题", "Anima")).toBe("历史遗留问题/Anima");
    expect(joinCollectionPath("历史遗留问题", "")).toBe("历史遗留问题");
  });

  it("matches all, uncategorized, parent aggregate, direct-only, and child filters", () => {
    expect(matchesCollectionFilter("历史遗留问题/Anima", "all")).toBe(true);
    expect(matchesCollectionFilter("", "")).toBe(true);
    expect(matchesCollectionFilter("历史遗留问题", "")).toBe(false);

    expect(matchesCollectionFilter("历史遗留问题", "历史遗留问题")).toBe(true);
    expect(matchesCollectionFilter("历史遗留问题/Anima", "历史遗留问题")).toBe(true);
    expect(matchesCollectionFilter("123", "历史遗留问题")).toBe(false);

    expect(matchesCollectionFilter("历史遗留问题", "direct:历史遗留问题")).toBe(true);
    expect(matchesCollectionFilter("历史遗留问题/Anima", "direct:历史遗留问题")).toBe(false);

    expect(matchesCollectionFilter("历史遗留问题/Anima", "历史遗留问题/Anima")).toBe(true);
    expect(matchesCollectionFilter("历史遗留问题", "历史遗留问题/Anima")).toBe(false);
    expect(matchesCollectionFilter("历史遗留问题/MOSS", "历史遗留问题/Anima")).toBe(false);
  });

  it("builds a two-level collection tree with accurate aggregate and direct counts", () => {
    const tree = buildCollectionTree(
      ["历史遗留问题", "历史遗留问题/Anima", "历史遗留问题/MOSS", "123"],
      [
        { id: "1", group: "历史遗留问题" },
        { id: "2", group: "历史遗留问题/Anima" },
        { id: "3", group: "历史遗留问题/Anima" },
        { id: "4", group: "123" },
        { id: "5", group: "" },
      ],
    );
    expect(tree).toEqual([
      {
        name: "历史遗留问题",
        totalCount: 3,
        directCount: 1,
        children: [
          { name: "Anima", fullPath: "历史遗留问题/Anima", count: 2 },
          { name: "MOSS", fullPath: "历史遗留问题/MOSS", count: 0 },
        ],
      },
      { name: "123", totalCount: 1, directCount: 1, children: [] },
    ]);
  });

  it("formats badges and filter labels contextually", () => {
    expect(parseCollectionFilter("direct:历史遗留问题")).toEqual({
      mode: "direct",
      parent: "历史遗留问题",
      child: "",
    });
    expect(formatCollectionFilterLabel("历史遗留问题/Anima")).toBe("历史遗留问题 / Anima");
    expect(formatCollectionFilterLabel("direct:历史遗留问题")).toBe("历史遗留问题 / 仅直属");
    expect(formatCollectionBadge("历史遗留问题/Anima", "all")).toBe("历史遗留问题 / Anima");
    expect(formatCollectionBadge("历史遗留问题/Anima", "历史遗留问题", true)).toBe("Anima");
    expect(formatCollectionBadge("历史遗留问题", "历史遗留问题", true)).toBe("直属");
    expect(formatCollectionBadge("123", "123", false)).toBe("123");
  });

  it("remaps collection_order and config_group_order on parent rename and child delete", () => {
    const renamed = updateCollectionSettingsForMutation(
      ["旧大类", "旧大类/子A", "其他"],
      { "旧大类": ["cfg1"], "旧大类/子A": ["cfg2"], "其他": ["cfg3"] },
      "旧大类",
      "新大类",
      "parent",
    );
    expect(renamed).toEqual({
      collection_order: ["新大类", "新大类/子A", "其他"],
      config_group_order: { "新大类": ["cfg1"], "新大类/子A": ["cfg2"], "其他": ["cfg3"] },
    });

    const removedChild = updateCollectionSettingsForMutation(
      ["大类", "大类/子A"],
      { "大类": ["cfg1"], "大类/子A": ["cfg2"] },
      "大类/子A",
      null,
      "child",
    );
    expect(removedChild).toEqual({
      collection_order: ["大类"],
      config_group_order: { "大类": ["cfg1", "cfg2"] },
    });
  });
});
