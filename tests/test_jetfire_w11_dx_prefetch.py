"""CPU-only stream traces and failure injection for W11 P0-1B."""

import ctypes as ct
import json
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import count
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from bench import jetfire_sm86_dx_aux_stream_bench as bench
from library.quantization.jetfire_dx_prefetch import (
    DxPrefetchScheduler,
    is_dx_prefetch_enabled,
    reset_all_schedulers,
    resolve_device_scheduler,
)


class Device(NamedTuple):
    index: int
    type: str = "cuda"


class Stream:
    def __init__(self, rig, name, handle):
        self.rig, self.name = rig, name
        self.cuda_stream = self.stream_id = handle
        self.device = rig.device

    def wait_event(self, event):
        self.rig.log.append(("wait", self.name, event.number))
        self.rig.check("wait-" + self.name)


class Event:
    def __init__(self, rig):
        self.rig = rig
        self.number = next(rig.ids)

    def record(self, stream):
        self.rig.log.append(("record", stream.name, self.number))
        self.rig.check("record-" + stream.name)


class Tensor:
    is_cuda = True
    shape = (32, 32)
    dtype = "int8"
    _version = 0
    offset = 0

    def __init__(self, rig, name, size):
        self.rig, self.name, self.nbytes = rig, name, size
        self.device = rig.device
        self.ptr = self._cdata = id(self)

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return self.ptr

    def storage_offset(self):
        return self.offset

    def stride(self):
        return self.shape[1], 1

    def record_stream(self, stream):
        self.rig.log.append(("protect", self.name, stream.name))
        self.rig.check("protect-" + stream.name)


class Rig:
    failure = None
    capture = False

    def __init__(self, device=0, **limits):
        self.log, self.ids = [], count()
        self.device = Device(device)
        self.compute, self.aux = Stream(self, "main", 0), Stream(self, "aux", 1)
        self.local = threading.local()
        self.scheduler = DxPrefetchScheduler(
            device, aux_stream=self.aux, event_factory=lambda: Event(self),
            stream_context=self.context, capture_probe=lambda: self.capture, **limits,
        )

    @contextmanager
    def context(self, stream):
        previous = getattr(self.local, "stream", None)
        self.local.stream = stream
        try:
            yield
        finally:
            self.local.stream = previous

    def check(self, point):
        if self.failure == point:
            raise RuntimeError(point)

    def pair(self, key):
        return Tensor(self, f"q{key}", 1024), Tensor(self, f"s{key}", 1)

    def transpose(self, q, s, *, e8m0):
        assert self.local.stream is self.aux
        self.log.append(("tr", q.name, e8m0))
        self.check("tr")
        return Tensor(self, q.name + "T", q.nbytes), Tensor(self, s.name + "T", s.nbytes)

    def prefetch(self, key, pair, **kwargs):
        return self.scheduler.prefetch(
            key, *pair, e8m0=True, transpose_fn=self.transpose, compute_stream=self.compute, **kwargs,
        )

    def take(self, key):
        def fallback():
            assert self.local.stream is self.compute
            self.log.append(("fallback", key))
            return None, None

        return self.scheduler.take(key, self.compute, fallback_fn=fallback)


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    monkeypatch.setenv("JETFIRE_DX_PREFETCH", "1")


@pytest.mark.parametrize("value", [None, "1", "0", "true", " invalid ", " ON ", "False", "yes"])
def test_switch(value, monkeypatch):
    if value is None:
        monkeypatch.delenv("JETFIRE_DX_PREFETCH")
    else:
        monkeypatch.setenv("JETFIRE_DX_PREFETCH", value)
    assert is_dx_prefetch_enabled() is (value in ("1", "true", " ON "))


def test_three_layer_pipeline():
    rig = Rig()
    weights = [rig.pair(i) for i in range(3)]
    assert rig.prefetch(0, weights[0])
    for i in range(3):
        if i < 2:
            assert rig.prefetch(i + 1, weights[i + 1])
        q, s, hit = rig.take(i)
        assert hit and (q.name, s.name) == (f"q{i}T", f"s{i}T")
        rig.log.append(("gemm", i))

    def submit(i):
        return [
            ("record", "main", 2 * i), ("wait", "aux", 2 * i),
            ("protect", f"q{i}", "aux"), ("protect", f"s{i}", "aux"),
            ("tr", f"q{i}", True),
            ("protect", f"q{i}T", "aux"), ("protect", f"s{i}T", "aux"),
            ("record", "aux", 2 * i + 1),
        ]

    def consume(i):
        return [
            ("wait", "main", 2 * i + 1),
            ("protect", f"q{i}T", "main"), ("protect", f"s{i}T", "main"), ("gemm", i),
        ]

    assert rig.log == submit(0) + submit(1) + consume(0) + submit(2) + consume(1) + consume(2)
    assert rig.scheduler.stats() == {
        "hits": 3, "prefetched": 3, "misses": 0, "bypasses": 0, "evictions": 0,
        "bytes_peak": 2050, "bytes_live": 0,
    }
    assert rig.take(2) == (None, None, False)


@pytest.mark.parametrize("reason", ["switch", "explicit", "capture", "cpu", "one", "large", "device", "same"])
def test_no_submission(reason, monkeypatch):
    rig = Rig(num_layers=1 if reason == "one" else 3, max_bytes=1024 if reason == "large" else 2050)
    pair = rig.pair(0)
    if reason == "switch":
        monkeypatch.delenv("JETFIRE_DX_PREFETCH")
    elif reason == "capture":
        rig.capture = True
    elif reason == "cpu":
        pair[0].is_cuda = False
    elif reason == "device":
        pair[1].device = Device(1)
    elif reason == "same":
        rig.aux.cuda_stream = rig.compute.cuda_stream
    assert not rig.prefetch(0, pair, is_capturing=reason == "explicit")
    assert rig.take(0) == (None, None, False)
    assert rig.log == [("fallback", 0)]
    assert rig.scheduler.stats()["bypasses"] == rig.scheduler.stats()["misses"] == 1


@pytest.mark.parametrize("change", ["version", "ptr", "storage", "shape", "offset", "stream", "capture", "off", "dead"])
def test_revalidate_before_wait(change, monkeypatch):
    rig = Rig()
    pair = rig.pair(0)
    assert rig.prefetch(0, pair)
    if change == "version":
        pair[1]._version += 1
    elif change == "ptr":
        pair[0].ptr += 16
    elif change == "storage":
        pair[1]._cdata += 1
    elif change == "shape":
        pair[0].shape = (64, 16)
    elif change == "offset":
        pair[0].offset += 1
    elif change == "stream":
        rig.compute.stream_id += 1
    elif change == "capture":
        rig.capture = True
    elif change == "off":
        monkeypatch.setenv("JETFIRE_DX_PREFETCH", "0")
    else:
        ref = weakref.ref(pair[0])
        del pair
        assert ref() is None
    rig.log.clear()
    assert rig.take(0) == (None, None, False)
    assert rig.log == [("fallback", 0)]
    assert rig.scheduler.stats()["bytes_live"] == 0


@pytest.mark.parametrize("limit", [{"max_inflight": 1}, {"max_bytes": 2049}])
def test_fifo_eviction_and_clear(limit):
    rig = Rig(**limit)
    first, second = rig.pair(0), rig.pair(1)
    assert rig.prefetch(0, first) and rig.prefetch(1, second)
    assert not rig.take(0)[2] and rig.take(1)[2]
    assert rig.scheduler.stats()["evictions"] == 1
    assert rig.scheduler.stats()["bytes_peak"] == 1025
    assert rig.prefetch(0, first)
    rig.scheduler.clear()
    assert not rig.take(0)[2] and rig.scheduler.stats()["bytes_live"] == 0


@pytest.mark.parametrize("failure", [
    "record-main", "wait-aux", "protect-aux", "tr", "record-aux", "wait-main", "protect-main",
])
def test_exception_recovery(failure):
    rig = Rig()
    pair = rig.pair(0)
    rig.failure = failure
    assert rig.prefetch(0, pair) == (failure in ("wait-main", "protect-main"))
    assert rig.take(0) == (None, None, False)
    assert rig.scheduler.stats()["bytes_live"] == 0
    assert rig.local.stream is None
    rig.failure = None
    assert rig.prefetch(0, pair) and rig.take(0)[2]


def test_version_rechecked_on_publish_and_scale_format():
    rig = Rig()
    pair = rig.pair(0)

    def mutate(q, s, *, e8m0):
        q._version += 1
        return rig.transpose(q, s, e8m0=e8m0)

    assert rig.prefetch(0, pair)
    assert not rig.scheduler.prefetch(
        0, *pair, e8m0=False, compute_stream=rig.compute, transpose_fn=mutate,
    )
    assert ("tr", "q0", False) in rig.log
    assert not rig.take(0)[2]


def test_capture_probe_preserves_unrelated_slot():
    rig = Rig(max_inflight=1)
    first, second = rig.pair(0), rig.pair(1)
    assert rig.prefetch(0, first)
    rig.capture = True
    assert not rig.prefetch(1, second)
    rig.capture = False
    assert rig.take(0)[2] and rig.scheduler.stats()["evictions"] == 0


def test_malformed_output_never_published():
    rig = Rig()
    pair = rig.pair(0)

    def malformed(q, s, *, e8m0):
        ct, st = rig.transpose(q, s, e8m0=e8m0)
        st.nbytes += 1
        return ct, st

    assert not rig.scheduler.prefetch(
        0, *pair, e8m0=True, compute_stream=rig.compute, transpose_fn=malformed,
    )
    assert rig.take(0) == (None, None, False)
    assert rig.scheduler.stats()["bytes_live"] == 0


def test_device_isolation_and_reset():
    reset_all_schedulers()
    a, b = resolve_device_scheduler(0), resolve_device_scheduler(1)
    assert a is resolve_device_scheduler(0) and a is not b
    rig = Rig(device=1)
    pair = rig.pair(0)
    original = rig.scheduler
    rig.scheduler = a
    assert not rig.prefetch(0, pair)
    assert b.stats()["bypasses"] == 0
    rig.scheduler = original
    assert rig.prefetch(0, pair) and rig.take(0)[2]
    reset_all_schedulers()
    assert resolve_device_scheduler(0) is not a


def test_parallel_single_use_slots():
    rig = Rig()
    barrier = threading.Barrier(4, timeout=5)

    def run(worker):
        barrier.wait()
        for i in range(32):
            key = worker * 32 + i
            pair = rig.pair(key)
            assert rig.prefetch(key, pair)
            q, _, hit = rig.take(key)
            assert q.name == f"q{key}T" if hit else q is None

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    stats = rig.scheduler.stats()
    assert stats["hits"] + stats["misses"] == stats["prefetched"] == 128
    assert stats["misses"] == stats["evictions"]
    assert stats["bytes_live"] == 0 and stats["bytes_peak"] <= 2050


def test_bench_dry_run_and_layout(monkeypatch, capsys):
    monkeypatch.setattr(bench, "hardware", lambda *_: pytest.fail("unexpected hardware path"))
    bench.main(["--dry-run", "--layers", "42", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "plan_only" and "timings" not in report
    assert report["plans"]["moss"]["matrices"] == 126
    assert report["plans"]["moss"]["ops"]["up"]["tr_grid"] == [48, 256]
    assert report["plans"]["moss"]["ops"]["up"]["gemm_grid"] == [33 * 24, 1]
    assert report["plans"]["anima"]["ops"]["qkv"]["dims"] == [
        4200, 2048, 6144, 4224, 2048, 6144, 132, 64, 192,
    ]
    orders = report["orders"]
    assert len(set(map(tuple, orders))) == len(orders) == 8
    for order in orders:
        assert sorted(order) == sorted(bench.ARMS)
    for arm in bench.ARMS:
        assert sorted(row.index(arm) for row in orders) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_bench_hides_no_misses_or_slowdowns():
    samples = {"A": [110] * 8, "B_default": [104] * 8, "B_high": [112] * 8, "C": [100] * 8}
    arms = bench.summarize(samples, 2)["arms"]
    assert arms["A"]["layer_us"] == 55 and arms["A"]["iqr_pct"] == 0
    assert arms["B_default"]["hidden_pct"] == 60
    assert arms["B_high"]["hidden_pct"] == -20
    samples["A"] = samples["C"]
    assert bench.summarize(samples, 2)["arms"]["B_default"]["hidden_pct"] is None


def test_bench_driver_arguments_and_streams(monkeypatch):
    """Inspect host-side argument cells and launch order without loading a driver."""
    rig = Rig()
    cuda = SimpleNamespace(current_stream=lambda: rig.local.stream)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    calls = []

    def launch(fn, gx, gy, gz, bx, by, bz, smem, stream, argv, extra):
        assert (gz, bx, by, bz, extra) == (1, 256, 1, 1, None)
        types = [ct.c_void_p] * 4 + [ct.c_int] * 4
        if fn == bench.GEMM:
            types = [ct.c_void_p] * 6 + [ct.c_int] * 9 + [ct.c_void_p] * 2 + [ct.c_int]
        values = [kind.from_address(addr).value for kind, addr in zip(types, argv, strict=True)]
        calls.append((fn, stream.value or 0, gx, gy, smem, values))
        return 0

    driver = SimpleNamespace(cuLaunchKernel=launch)
    jobs = []
    dims = bench.layout(4160, 3072, 16384)
    for i in range(3):
        source, scratch, resident = rig.pair(i), rig.pair(i + 10), rig.pair(i + 20)
        dy, sa = rig.pair(i + 30)
        out = Tensor(rig, "out", 1)
        funcs = {bench.TR: bench.TR, bench.GEMM: bench.GEMM}
        jobs.append(bench.bind_job(driver, funcs, (i, "up"), dims, (dy, sa), source, scratch, resident, out))

    with rig.context(rig.compute):
        bench.run_chain(jobs, "B_high", rig.compute, {"B_high": rig.scheduler})
        assert [call[:2] for call in calls] == [
            (bench.TR, 1), (bench.TR, 1), (bench.GEMM, 0),
            (bench.TR, 1), (bench.GEMM, 0), (bench.GEMM, 0),
        ]
        assert calls[0][2:5] == (48, 256, 0)
        assert calls[0][5] == [
            *(t.ptr for t in (*jobs[0].source, *jobs[0].scratch)), 16384, 3072, 512, 96,
        ]
        assert calls[2][2:5] == (792, 1, 49152)
        assert calls[2][5][1:4:2] == [t.ptr for t in jobs[0].scratch]
        assert calls[2][5][6:] == [*dims["dims"], None, None, 0]
        calls.clear()
        bench.run_chain(jobs, "C", rig.compute, {})
        assert len(calls) == 3 and calls[0][5][1:4:2] == [t.ptr for t in jobs[0].resident]
        calls.clear()
        bench.run_chain(jobs, "B_default", rig.compute, {})
        assert [call[:2] for call in calls] == [(bench.TR, 0), (bench.GEMM, 0)] * 3
        rig.failure = "wait-main"
        with pytest.raises(RuntimeError, match="fell back"):
            bench.run_chain(jobs, "B_high", rig.compute, {"B_high": rig.scheduler})
