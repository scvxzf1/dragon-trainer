import { createContext, useContext, useLayoutEffect, type RefObject } from "react";
import type { Progress } from "./storage";
import type { LocalGuide, TourMode } from "./tours/types";

export const OnboardingContext = createContext<{
  page: LocalGuide | null;
  setPageOverride: (page: LocalGuide | null) => void;
  active: boolean;
  progress: Progress;
  trigger: RefObject<HTMLButtonElement | null>;
  start: (mode: TourMode) => void;
} | null>(null);

export function useGuideActive() {
  return useContext(OnboardingContext)?.active ?? false;
}

export function usePageGuide(page: LocalGuide | null) {
  const setPage = useContext(OnboardingContext)?.setPageOverride;
  useLayoutEffect(() => {
    if (!page || !setPage) return;
    setPage(page);
    return () => setPage(null);
  }, [page, setPage]);
}
