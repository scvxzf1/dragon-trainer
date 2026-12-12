import type { PagePath } from "../../../app/navigation";

export type TourMode = "global" | "local";
export type Step = { target: string; title: string; body: string; focusRelated?: PagePath[] };
export type PageGuide = { steps: Step[]; related: PagePath[] };
export type LocalGuide = PageGuide & { id: string; name: string };

export function step(target: string, title: string, body: string, focusRelated?: PagePath[]): Step {
  return focusRelated?.length ? { target, title, body, focusRelated } : { target, title, body };
}
