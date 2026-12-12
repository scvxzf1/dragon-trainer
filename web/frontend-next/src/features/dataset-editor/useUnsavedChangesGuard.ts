import { useCallback, useEffect } from 'react';
import { useBeforeUnload, useBlocker } from 'react-router-dom';
import { useAppDialog } from '../../components/app-dialog/AppDialogContext';

export function useUnsavedChangesGuard(active: boolean, message: string) {
  const { confirm } = useAppDialog();
  const blocker = useBlocker(
    ({ currentLocation, nextLocation }) =>
      active &&
      (currentLocation.pathname !== nextLocation.pathname ||
        currentLocation.search !== nextLocation.search),
  );

  useBeforeUnload(useCallback((event) => {
    if (active) event.preventDefault();
  }, [active]));

  useEffect(() => {
    if (blocker.state !== 'blocked') return;
    let cancelled = false;
    void confirm({
      title: '放弃未保存修改？',
      message,
      confirmLabel: '放弃并离开',
      cancelLabel: '继续编辑',
      danger: true,
    }).then((confirmed) => {
      if (cancelled || blocker.state !== 'blocked') return;
      if (confirmed) blocker.proceed();
      else blocker.reset();
    });
    return () => {
      cancelled = true;
    };
  }, [blocker, confirm, message]);
}
