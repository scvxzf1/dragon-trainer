import { useId, useState } from "react";
import { type GpuLease, useGpuLeases } from "../api/gpuLeases";
import "./GpuLeaseBadge.css";

export function GpuLeaseBadge() {
  const { data, isError } = useGpuLeases();
  if (isError || !data?.leases) return null;
  if (!data.leases.length) return <span className="gpu-lease-badge" title="当前 WebUI 无 GPU 租约">GPU 空闲</span>;
  return <ActiveGpuLeases leases={data.leases} />;
}

function ActiveGpuLeases({ leases }: { leases: GpuLease[] }) {
  const [expanded, setExpanded] = useState(false);
  const listId = useId();
  return (
    <div className="gpu-lease-status" onKeyDown={(event) => {
      if (event.key === "Escape") setExpanded(false);
    }} onBlur={(event) => {
      if (!event.currentTarget.contains(event.relatedTarget)) setExpanded(false);
    }}>
      <button type="button" className="gpu-lease-badge" aria-expanded={expanded} aria-controls={listId}
        onClick={() => setExpanded(!expanded)}>
        GPU 占用 · {leases.length}
      </button>
      <ul id={listId} className="gpu-lease-list" aria-label="GPU 租约" hidden={!expanded} tabIndex={0}>
        {leases.map((lease) => (
          <li key={lease.lease_id}>
            <strong>{lease.job_type}</strong> · {lease.job_id}
            <div>{lease.gpu_indices === null ? "全部 GPU" : `GPU ${lease.gpu_indices.join(", ")}`}</div>
            <div>{lease.phase} · PID {lease.pid ?? "—"}</div>
          </li>
        ))}
      </ul>
    </div>
  );
}
