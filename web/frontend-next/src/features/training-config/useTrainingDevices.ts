import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchGpus, liveMonitorKeys } from "../live-monitor/api";
import { useGuideActive } from "../onboarding/context";
import { DEVICE_STORAGE_KEY, deviceSummary, normalizeDevices, readDeviceSelection, selectionIssue,
  type DeviceSelection, type TrainingDevice } from "./trainingDevices";

export function useTrainingDevices(pipeline = false) {
  const guiding = useGuideActive();
  const forceNext = useRef(false);
  const query = useQuery({ queryKey: liveMonitorKeys.gpus, queryFn: ({ signal }) => {
    const force = forceNext.current;
    forceNext.current = false;
    return fetchGpus(signal, force);
  }, retry: false });
  const devices = useMemo(() => normalizeDevices(query.error || query.data?.stale ? [] : query.data?.gpus || []), [query.data, query.error]);
  const [saved, setSaved] = useState(readDeviceSelection);
  // PP uses the multi-select controls even when the last local preference was single GPU.
  const selection: DeviceSelection = {
    mode: pipeline ? "ddp" : saved?.mode ?? "single",
    devices: saved?.devices ?? devices.slice(0, 1),
  };
  useEffect(() => {
    if (!guiding && saved === null && devices.length) setSaved({ mode: "single", devices: devices.slice(0, 1) });
  }, [devices, saved, guiding]);
  useEffect(() => {
    if (guiding || !saved) return;
    try { localStorage.setItem(DEVICE_STORAGE_KEY, JSON.stringify(saved)); } catch { /* Storage may be unavailable. */ }
  }, [saved]);
  const selectionError = selectionIssue(selection, devices);
  const issue = query.error ? `无法读取 GPU：${query.error.message}`
    : query.isPending ? "正在读取 GPU…" : query.data?.stale ? "GPU 采样暂不可用，请刷新列表。"
    : pipeline && devices.length && selection.devices.length !== 2 && !selectionError.startsWith("已选设备不可用")
      ? "流水线并行需要选择两张 GPU。" : selectionError;
  const summary = pipeline
    ? `流水线并行 · ${selection.devices.map((gpu) => `GPU ${gpu.id} · ${gpu.name}`).join(" / ") || "未选择"}`
    : deviceSummary(selection);
  function refreshDevices() {
    forceNext.current = true;
    return query.refetch();
  }
  function selectDevice(gpu: TrainingDevice) {
    setSaved({ ...selection, devices: selection.mode === "single" ? [gpu]
      : selection.devices.some((item) => item.id === gpu.id)
        ? selection.devices.filter((item) => item.id !== gpu.id) : [...selection.devices, gpu] });
  }
  function setMode(mode: DeviceSelection["mode"]) {
    // Never infer a second GPU or replace a missing device on a mode switch.
    setSaved({ mode, devices: mode === "single" ? selection.devices.slice(0, 1) : selection.devices });
  }
  return { devices, selection, selectDevice, setMode, issue, query, refreshDevices,
    gpuIds: selection.devices.map((gpu) => gpu.id), summary,
    resetSelection: () => setSaved({ ...selection, devices: selection.devices.filter((saved) =>
      devices.some((gpu) => gpu.id === saved.id && gpu.name === saved.name)) }) };
}
