import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "./client";

export type GpuLease = {
  lease_id: string;
  gpu_indices: number[] | null;
  job_type: string;
  job_id: string;
  pid: number | null;
  phase: string;
  started_at: number;
};

export function useGpuLeases() {
  return useQuery({
    queryKey: ["gpu", "leases"],
    queryFn: ({ signal }) => apiRequest<{ ok: true; leases: GpuLease[] }>("/api/gpu/leases", { signal }),
    refetchInterval: 8000,
    retry: false,
  });
}
