"""Environment integrity routes."""

from __future__ import annotations

import asyncio

from aiohttp import web

from web.services.environment_check_service import run_environment_check
from web.services.gpu_arbiter import get_gpu_arbiter


def setup_environment_routes(app: web.Application) -> None:
    app.router.add_get("/api/environment/check", handle_environment_check)
    app.router.add_get("/api/gpu/leases", handle_gpu_leases)


async def handle_environment_check(request: web.Request) -> web.Response:
    del request
    return web.json_response(await asyncio.to_thread(run_environment_check))


async def handle_gpu_leases(request: web.Request) -> web.Response:
    leases = await get_gpu_arbiter(request.app).snapshot()
    return web.json_response({
        "ok": True,
        "leases": [
            {
                "lease_id": lease.lease_id,
                "gpu_indices": sorted(lease.gpu_indices) if lease.gpu_indices is not None else None,
                "job_type": lease.job_type,
                "job_id": lease.job_id,
                "pid": lease.pid,
                "phase": lease.phase,
                "started_at": lease.started_at,
            }
            for lease in leases
        ],
    })
