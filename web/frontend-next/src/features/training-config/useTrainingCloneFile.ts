import { useState } from "react";
import { useMutation, type QueryClient } from "@tanstack/react-query";
import { trainingContextKeys, type TrainingConfigFile } from "../../api/trainingContext";
import { fetchRawTrainingConfig, saveTrainingConfigAs } from "./api";
import { importedTrainingPath } from "./trainingForm";

export function useTrainingCloneFile({
  queryClient,
  selectedFile,
  onSelectFile,
  onHydrateReset,
  onNotice,
  saveCurrentAs,
}: {
  queryClient: QueryClient;
  selectedFile?: TrainingConfigFile;
  onSelectFile: (path: string) => void;
  onHydrateReset: () => void;
  onNotice: (msg: string) => void;
  saveCurrentAs: (name: string) => Promise<unknown>;
}) {
  const [sourceFile, setSourceFile] = useState<TrainingConfigFile | null>(null);

  const mutation = useMutation({
    mutationFn: async (name: string) => {
      if (!sourceFile) throw new Error("未选择要复制的配置");
      if (sourceFile.path === selectedFile?.path) {
        await saveCurrentAs(name);
        return null;
      }
      const target = importedTrainingPath(name);
      if (!target) throw new Error("请输入有效配置名称");
      const raw = await fetchRawTrainingConfig(sourceFile.path);
      const saved = await saveTrainingConfigAs(target, raw.content);
      return { ...saved, file: target };
    },
    onSuccess: async (result) => {
      setSourceFile(null);
      if (!result) return;
      onNotice(result.message || "已基于所选配置创建副本");
      await queryClient.invalidateQueries({ queryKey: trainingContextKeys.files() });
      onSelectFile(result.file);
      onHydrateReset();
    },
    retry: false,
  });

  const openClone = (file: TrainingConfigFile) => {
    mutation.reset();
    setSourceFile(file);
  };

  const closeClone = () => {
    if (!mutation.isPending) {
      mutation.reset();
      setSourceFile(null);
    }
  };

  return {
    sourceFile,
    openClone,
    closeClone,
    confirmClone: (name: string) => mutation.mutate(name),
    isPending: mutation.isPending,
    error: mutation.error?.message,
  };
}
