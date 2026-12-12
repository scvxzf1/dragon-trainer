import { useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import type { PagePath } from "../../app/navigation";
import { globalSteps } from "./tours/global";
import type { TourMode } from "./tours/types";

type Session = { mode: TourMode; index: number };
type Navigation = {
  key: string;
  current: Session | null;
  pending?: { token: string; path: PagePath; session: Session | null };
};

export function useTourNavigation() {
  const navigate = useNavigate();
  const { key, pathname, state } = useLocation();
  const sequence = useRef(0);
  const [navigation, setNavigation] = useState<Navigation>({ key, current: null });
  const { current, pending } = navigation;
  if (navigation.key !== key) {
    const arrived = pending && pending.path === pathname && pending.token === state?.guideRequest;
    setNavigation({ key, current: arrived ? pending.session : null });
  }

  function show(session: Session | null, destination?: PagePath) {
    const path = session?.mode === "global" ? globalSteps[session.index].path : destination;
    if (!path || path === pathname) {
      setNavigation({ key, current: session });
      return;
    }
    const token = `${key}-${++sequence.current}`;
    setNavigation({ key, current, pending: { token, path, session } });
    void navigate(path, { state: { guideRequest: token } });
  }

  return { current, show };
}
