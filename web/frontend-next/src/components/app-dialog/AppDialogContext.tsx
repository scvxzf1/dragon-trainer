import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { InlineConfirmDialog } from "../InlineConfirmDialog";
import { InlinePromptDialog, type PromptOptions } from "./InlinePromptDialog";

export type ConfirmOptions = {
  title?: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
};

export type AppDialogApi = {
  confirm: (options: ConfirmOptions | string) => Promise<boolean>;
  prompt: (options: PromptOptions | string) => Promise<string | null>;
};

type ConfirmRequest = {
  kind: "confirm";
  options: ConfirmOptions;
  resolve: (value: boolean) => void;
};

type PromptRequest = {
  kind: "prompt";
  options: PromptOptions;
  resolve: (value: string | null) => void;
};

type DialogRequest = ConfirmRequest | PromptRequest;

const fallbackApi: AppDialogApi = {
  confirm: async () => false,
  prompt: async () => null,
};

const AppDialogContext = createContext<AppDialogApi>(fallbackApi);

export function useAppDialog(): AppDialogApi {
  return useContext(AppDialogContext);
}

export function AppDialogProvider({ children }: { children: ReactNode }) {
  const [queue, setQueue] = useState<DialogRequest[]>([]);
  const queueRef = useRef<DialogRequest[]>([]);
  queueRef.current = queue;

  useEffect(() => {
    return () => {
      for (const item of queueRef.current) {
        if (item.kind === "confirm") item.resolve(false);
        else item.resolve(null);
      }
    };
  }, []);

  const confirm = useCallback((input: ConfirmOptions | string) => {
    const options: ConfirmOptions = typeof input === "string" ? { message: input } : input;
    return new Promise<boolean>((resolve) => {
      setQueue((current) => [...current, { kind: "confirm", options, resolve }]);
    });
  }, []);

  const prompt = useCallback((input: PromptOptions | string) => {
    const options: PromptOptions = typeof input === "string" ? { title: input, label: input } : input;
    return new Promise<string | null>((resolve) => {
      setQueue((current) => [...current, { kind: "prompt", options, resolve }]);
    });
  }, []);

  const active = queue[0] ?? null;

  const finishConfirm = (result: boolean) => {
    if (!active || active.kind !== "confirm") return;
    setQueue((current) => current.slice(1));
    active.resolve(result);
  };

  const finishPrompt = (result: string | null) => {
    if (!active || active.kind !== "prompt") return;
    setQueue((current) => current.slice(1));
    active.resolve(result);
  };

  const api = useMemo(() => ({ confirm, prompt }), [confirm, prompt]);

  return (
    <AppDialogContext.Provider value={api}>
      {children}
      {active && createPortal(
        active.kind === "confirm" ? (
          <InlineConfirmDialog
            title={active.options.title ?? "请确认操作"}
            message={active.options.message}
            confirmLabel={active.options.confirmLabel ?? "确定"}
            cancelLabel={active.options.cancelLabel ?? "取消"}
            danger={active.options.danger}
            backdropClassName="app-dialog-backdrop"
            onConfirm={() => finishConfirm(true)}
            onCancel={() => finishConfirm(false)}
          />
        ) : (
          <InlinePromptDialog
            {...active.options}
            backdropClassName="app-dialog-backdrop"
            onSubmit={(value) => finishPrompt(value)}
            onCancel={() => finishPrompt(null)}
          />
        ),
        document.body,
      )}
    </AppDialogContext.Provider>
  );
}
