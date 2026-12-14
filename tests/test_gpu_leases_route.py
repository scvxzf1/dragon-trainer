"""Read-only WebUI GPU lease snapshots."""

import asyncio
import json
import os
import subprocess
import sys

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
import pytest

from web.routes.environment import setup_environment_routes
from web.services.gpu_arbiter import get_gpu_arbiter


@pytest.fixture
def app():
    application = web.Application()
    setup_environment_routes(application)
    return application


async def _get_leases(app):
    request = make_mocked_request("GET", "/api/gpu/leases", app=app)
    route = await app.router.resolve(request)
    response = await route.handler(request)
    assert response.status == 200
    return json.loads(response.text)


def test_empty_leases(app):
    assert asyncio.run(_get_leases(app)) == {"ok": True, "leases": []}


def test_physical_gpu_leases(app):
    async def check():
        arbiter = get_gpu_arbiter(app)
        lease = await arbiter.acquire("training", "train-1", [3, 0])
        await arbiter.bind_pid(lease.lease_id, os.getpid())
        assert await _get_leases(app) == {
            "ok": True,
            "leases": [{
                "lease_id": lease.lease_id,
                "gpu_indices": [0, 3],
                "job_type": "training",
                "job_id": "train-1",
                "pid": os.getpid(),
                "phase": "running",
                "started_at": lease.started_at,
            }],
        }

    asyncio.run(check())


def test_all_gpu_lease(app):
    async def check():
        await get_gpu_arbiter(app).acquire("image_test", "image-1", None)
        lease, = (await _get_leases(app))["leases"]
        assert lease["gpu_indices"] is None
        assert lease["phase"] == "reserved"
        assert lease["pid"] is None

    asyncio.run(check())


def test_snapshot_reaps_exited_process(app):
    async def check():
        arbiter = get_gpu_arbiter(app)
        lease = await arbiter.acquire("training", "exited", [1])
        with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
            await arbiter.bind_pid(lease.lease_id, process.pid)
            assert process.wait(timeout=5) == 0
        assert await _get_leases(app) == {"ok": True, "leases": []}
        assert not await arbiter.release(lease.lease_id)

    asyncio.run(check())
