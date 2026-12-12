export const onboardingKey = "dragon-next:onboarding:v1";

export type Progress = {
  version: 1;
  welcomeDismissed: boolean;
  globalCompleted: boolean;
  completedLocalPages: string[];
  updatedAt?: string;
};

export function readProgress(): Progress {
  const empty: Progress = {
    version: 1, welcomeDismissed: false, globalCompleted: false, completedLocalPages: [],
  };
  try {
    const saved = JSON.parse(localStorage.getItem(onboardingKey) || "null");
    if (saved?.version !== 1 || typeof saved.welcomeDismissed !== "boolean"
      || typeof saved.globalCompleted !== "boolean" || !Array.isArray(saved.completedLocalPages)
      || !saved.completedLocalPages.every((page: unknown) => typeof page === "string")) return empty;
    return {
      version: 1,
      welcomeDismissed: saved.welcomeDismissed,
      globalCompleted: saved.globalCompleted,
      completedLocalPages: [...new Set<string>(saved.completedLocalPages)],
      updatedAt: typeof saved.updatedAt === "string" ? saved.updatedAt : undefined,
    };
  } catch {
    return empty;
  }
}

export function saveProgress(current: Progress, completed?: string): Progress {
  const stored = readProgress();
  const pages = new Set([...stored.completedLocalPages, ...current.completedLocalPages]);
  if (completed && completed !== "global") pages.add(completed);
  const next: Progress = {
    version: 1,
    welcomeDismissed: true,
    globalCompleted: current.globalCompleted || stored.globalCompleted || completed === "global",
    completedLocalPages: [...pages],
    updatedAt: new Date().toISOString(),
  };
  try {
    localStorage.setItem(onboardingKey, JSON.stringify(next));
  } catch {
    return next;
  }
  return next;
}
