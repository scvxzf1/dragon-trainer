import { useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useLocation } from "react-router-dom";
import { OnboardingContext } from "./context";
import { TourDialog } from "./TourDialog";
import { WelcomeCard } from "./WelcomeCard";
import { readProgress, saveProgress } from "./storage";
import { localGuide } from "./tours/local";
import type { LocalGuide, TourMode } from "./tours/types";
import { useTourNavigation } from "./useTourNavigation";
import "./onboarding.css";

export function OnboardingProvider({ children }: { children: ReactNode }) {
  const { pathname, search } = useLocation();
  const [override, setPageOverride] = useState<LocalGuide | null>(null);
  const routeGuide = useMemo(() => localGuide(pathname, search), [pathname, search]);
  const page = override ?? routeGuide;
  const trigger = useRef<HTMLButtonElement>(null);
  const [progress, setProgress] = useState(readProgress);
  const { current, show } = useTourNavigation();

  function dismiss() {
    if (!progress.welcomeDismissed) setProgress(saveProgress(progress));
  }

  function start(mode: TourMode) {
    dismiss();
    show({ mode, index: 0 });
  }

  function close(completed: boolean) {
    if (completed) setProgress(saveProgress(progress, current?.mode === "global" ? "global" : page?.id));
    show(null);
    const focus = trigger.current?.getClientRects().length ? trigger.current : document.getElementById("workspace");
    focus?.focus({ preventScroll: true });
  }

  return (
    <OnboardingContext.Provider value={{ page, setPageOverride, active: Boolean(current), progress, trigger, start }}>
      {children}
      {current && page ? createPortal(
        <TourDialog
          {...current}
          page={page}
          select={(index) => show({ ...current, index })}
          switchToLocal={() => show({ mode: "local", index: 0 })}
          close={close}
          visit={(path, continueGuide) => show(continueGuide ? { mode: "local", index: 0 } : null, path)}
        />,
        document.body,
      ) : !progress.welcomeDismissed && page && createPortal(
        <WelcomeCard start={start} dismiss={dismiss} />, document.body,
      )}
    </OnboardingContext.Provider>
  );
}
