import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError } from "../../api/client";
import { compareWeights, compareWeightUploads, inspectWeight, inspectWeightFile,
  type CompareResult, type WeightResult, type WeightSourceValue } from "./api";
import { isRelativeWeight } from "./compareSelection";

const empty: WeightSourceValue = { path: "", file: null };
type Analysis = {
  result?: WeightResult; other?: WeightResult; comparison?: CompareResult;
  errorA?: string; errorB?: string; error?: string; pending?: boolean; legacy?: boolean;
};

function fromQuery(params: URLSearchParams, side: string): WeightSourceValue | undefined {
  const taskId = params.get(`task_${side}`);
  const path = params.get(`file_${side}`);
  if (!taskId || !path || !isRelativeWeight(path)) return;
  return { path, file: null, taskId, name: path.split(/[/\\]/).pop() };
}

type Mode = "basic" | "spectral";

async function inspect(source: WeightSourceValue, mode: Mode) {
  try {
    const result = await (source.file ? inspectWeightFile(source.file, mode) : inspectWeight(source.path.trim(), source.taskId, mode));
    return { result };
  } catch (cause) {
    return { error: cause instanceof Error ? cause.message : String(cause) };
  }
}

async function requestAnalysis(first: WeightSourceValue, second: WeightSourceValue | undefined, mode: Mode, current: () => boolean): Promise<Analysis> {
  if (!second) {
    const primary = await inspect(first, mode);
    return { result: primary.result, errorA: primary.error };
  }
  const upload = first.file || second.file;
  try {
    const comparison = await (upload ? compareWeightUploads : compareWeights)(first, second, mode);
    return { result: comparison.primary, other: comparison.comparison, comparison };
  } catch (cause) {
    if (upload || !(cause instanceof ApiError) || cause.status !== 404 || !current()) {
      return { error: cause instanceof Error ? cause.message : String(cause) };
    }
    const [left, right] = await Promise.all([inspect(first, mode), inspect(second, mode)]);
    return { result: left.result, other: right.result, errorA: left.error, errorB: right.error, legacy: true };
  }
}

export function useWeightAnalysis() {
  const [params] = useSearchParams();
  const [first, setFirst] = useState(empty);
  const [second, setSecond] = useState(empty);
  const [compare, setCompare] = useState(false);
  const [spectral, setSpectral] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis>({});
  const requestSeq = useRef(0);
  const lastQuery = useRef("");
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  function invalidate() {
    requestSeq.current++;
    setAnalysis({});
  }

  const run = useCallback(async (left: WeightSourceValue, right?: WeightSourceValue) => {
    if (!left.path.trim() || (right && !right.path.trim())) return;
    const sequence = ++requestSeq.current;
    const current = () => mounted.current && sequence === requestSeq.current;
    setAnalysis({ pending: true });
    const next = await requestAnalysis(left, right, spectral ? "spectral" : "basic", current);
    if (current()) setAnalysis(next);
  }, [spectral]);

  useEffect(() => {
    const left = fromQuery(params, "a");
    const right = fromQuery(params, "b");
    const key = left ? JSON.stringify([left, right]) : "";
    if (lastQuery.current === key) return;
    lastQuery.current = key;
    setFirst(left ?? empty);
    setSecond(left && right ? right : empty);
    setCompare(Boolean(left && right));
    if (left) void run(left, right);
    else invalidate();
  }, [params, run]);

  return {
    first, second, compare, analysis, spectral, setSpectral,
    analyze: () => run(first, compare ? second : undefined),
    changeFirst(value: WeightSourceValue) { invalidate(); setFirst(value); },
    changeSecond(value: WeightSourceValue) { invalidate(); setSecond(value); },
    toggle(value: boolean) { invalidate(); setCompare(value); },
    swap() { invalidate(); setFirst(second); setSecond(first); },
  };
}
