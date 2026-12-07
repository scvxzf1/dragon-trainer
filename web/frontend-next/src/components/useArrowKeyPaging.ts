import { formatShortcutText, isShortcutInput, matchesShortcutEvent, useShortcutBinding, type ShortcutId } from "../app/shortcuts";
import { useEffect } from "react";

/**
 * Document-level ArrowLeft / ArrowRight paging for image list views, shared by
 * the history sample gallery and the live-monitor sample preview. Disabled
 * while a modal owns navigation (the image viewer dialog has its own arrow-key
 * handling) and inside editable targets so paging never fights typing.
 */
export function useArrowKeyPaging({ enabled = true, canPrev, canNext, onPrev, onNext, prevShortcutId, nextShortcutId }: {
  prevShortcutId?: ShortcutId;
  nextShortcutId?: ShortcutId;
  enabled?: boolean;
  canPrev: boolean;
  canNext: boolean;
  onPrev: () => void;
  onNext: () => void;
}) {
  const prevBinding = useShortcutBinding(prevShortcutId ?? 'history.sample_prev_page');
  const nextBinding = useShortcutBinding(nextShortcutId ?? 'history.sample_next_page');
  const prev = prevShortcutId ? prevBinding : 'ArrowLeft';
  const next = nextShortcutId ? nextBinding : 'ArrowRight';
  useEffect(() => {
    if (!enabled) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || isShortcutInput(event.target) || document.querySelector('[role="dialog"], [role="alertdialog"]')) return;
      if (matchesShortcutEvent(event, prev) && canPrev) {
        event.preventDefault();
        onPrev();
      } else if (matchesShortcutEvent(event, next) && canNext) {
        event.preventDefault();
        onNext();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [canNext, canPrev, enabled, onPrev, onNext, prev, next]);
  return `${formatShortcutText(prev)} / ${formatShortcutText(next)}`;
}
