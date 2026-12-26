"""CPU regressions for daemon state publication, recovery and HTTP boundaries."""

import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.daemon import __main__ as daemon_main
from scripts.daemon import config, jobs, proc, server


@pytest.fixture(params=["pidfile", "job"])
def state_file(request, tmp_path, monkeypatch):
    if request.param == "pidfile":
        path = tmp_path / "state" / "daemon.json"

        def write(port):
            proc.write_pidfile(path, pid=os.getpid(), port=port)

        return path, write, "port"

    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")

    def persist(pid):
        jobs.Job(id="j1", method="lora", preset="default", pid=pid).persist()

    return config.job_dir("j1") / "job.json", persist, "pid"


def test_atomic_publication(state_file, monkeypatch):
    path, write, key = state_file
    assert not path.parent.exists()
    write(1001)
    synced = []
    fsync, replace = os.fsync, os.replace

    def sync(fd):
        assert os.fstat(fd).st_size > 0  # flushed before fsync
        if os.name == "posix":
            assert os.fstat(fd).st_mode & 0o077 == 0
        fsync(fd)
        synced.append(os.fstat(fd).st_ino)

    def publish(src, dst):
        src = Path(src)
        assert dst == path and src.parent == path.parent
        assert src.name.startswith(f".{path.name}.") and src.suffix == ".tmp"
        assert synced == [src.stat().st_ino]
        assert json.loads(path.read_bytes())[key] == 1001
        assert json.loads(src.read_bytes())[key] == 1002
        replace(src, dst)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", publish)
    write(1002)
    assert synced == [path.stat().st_ino]
    assert json.loads(path.read_bytes())[key] == 1002
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("stage", ["write", "fsync", "replace"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_publication_failure_preserves_state(state_file, monkeypatch, failure, stage):
    path, write, _ = state_file
    write(1001)
    before = path.read_bytes()
    error = failure(f"{stage} failed")

    def interrupt_write(data, stream, **kwargs):
        stream.write("{")
        raise error

    if stage == "write":
        monkeypatch.setattr(json, "dump", interrupt_write)
    else:
        monkeypatch.setattr(os, stage, Mock(side_effect=error))
    with pytest.raises(failure, match=f"{stage} failed"):
        write(1002)
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_temp_creation_denied_preserves_state(state_file, monkeypatch):
    path, write, _ = state_file
    write(1001)
    before = path.read_bytes()
    denied = Mock(side_effect=PermissionError("temp creation denied"))
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", denied)
    with pytest.raises(PermissionError, match="temp creation denied"):
        write(1002)
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_cleanup_failure_keeps_original_exception(state_file, monkeypatch):
    path, write, _ = state_file
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", Mock(side_effect=OSError("fsync failed")))
        patch.setattr(Path, "unlink", Mock(side_effect=OSError("cleanup failed")))
        with pytest.raises(OSError, match="fsync failed") as caught:
            write(1001)
    assert "cleanup failed" in caught.value.__notes__[0]
    assert not path.exists()
    # The simulated unlink error deliberately left this test's temp file behind.
    (leftover,) = path.parent.glob(f".{path.name}.*.tmp")
    leftover.unlink()


def test_concurrent_publication(state_file, monkeypatch):
    path, write, key = state_file
    values = range(1001, 1005)
    ready = threading.Barrier(len(values), timeout=5)
    replace = os.replace
    sources = []

    def publish(src, dst):
        sources.append(src)
        ready.wait()  # all writers have finished their temp files
        replace(src, dst)
        assert json.loads(path.read_bytes())[key] in values

    monkeypatch.setattr(os, "replace", publish)
    with ThreadPoolExecutor(max_workers=len(values)) as pool:
        list(pool.map(write, values))
    assert len(set(sources)) == len(values)
    assert json.loads(path.read_bytes())[key] in values
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "raw",
    [
        "", "{", "[1]", "null", "{}", '{"pid": 1, "port": 1234}',
        '{"pid": 1, "create_time": 1}',
        '{"pid": true, "create_time": 1, "port": 1234}',
        '{"pid": "1", "create_time": 1, "port": 1234}',
        '{"pid": 1, "create_time": [], "port": 1234}',
        '{"pid": 1, "create_time": 1e999, "port": 1234}',
        '{"pid": 1, "create_time": 1, "port": -1}',
        '{"pid": 1, "create_time": 1, "port": 65536}',
    ],
)
def test_invalid_pidfile_is_not_alive(raw, tmp_path):
    path = tmp_path / "daemon.json"
    path.write_text(raw, encoding="utf-8")
    assert proc.read_pidfile(path) is None
    assert proc.daemon_alive(path) is None


def test_load_all_skips_invalid_entries(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setattr(config, "JOBS_DIR", root)
    job = jobs.Job(id="j1", method="lora", preset="default")
    job.persist()
    (root / "file").touch()
    for name, raw in {
        "broken": "{",
        "array": "[1]",
        "null": "null",
        "incomplete": '{"id": "incomplete"}',
        "mismatch": '{"id": "..", "method": "lora", "preset": "default"}',
    }.items():
        (root / name).mkdir()
        (root / name / "job.json").write_text(raw, encoding="utf-8")
    assert jobs.load_all() == {"j1": job}
    monkeypatch.setattr(config, "JOBS_DIR", root / "file")
    assert jobs.load_all() == {}


@pytest.mark.parametrize("link", ["directory", "record"])
def test_load_all_skips_symlinked_state(tmp_path, monkeypatch, link):
    root = tmp_path / "jobs"
    monkeypatch.setattr(config, "JOBS_DIR", root)
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    record = outside / "job.json"
    record.write_bytes(b'{"id":"j1","method":"lora","preset":"default"}')
    if link == "directory":
        (root / "j1").symlink_to(outside, target_is_directory=True)
    else:
        (root / "j1").mkdir()
        (root / "j1" / "job.json").symlink_to(record)
    assert jobs.load_all() == {}


@pytest.mark.parametrize(
    "owner", ["self", "other", "reused", "corrupt", "missing", "null_time", "unknown_time"]
)
def test_exit_checks_each_pidfile_owner(owner, tmp_path, monkeypatch):
    local, mirror = tmp_path / "local.json", tmp_path / "mirror.json"
    monkeypatch.setattr(config, "PIDFILE", local)
    monkeypatch.setattr(config, "global_pidfile", lambda: mirror)
    monkeypatch.setattr(daemon_main, "_setup_logging", lambda: None)
    monkeypatch.setattr(daemon_main, "JobManager", Mock())
    srv = Mock(server_address=(config.HOST, 1234))
    monkeypatch.setattr(daemon_main, "serve_with_fallback", Mock(return_value=srv))
    changed = local if owner == "other" else mirror

    def serve_forever(**kwargs):
        info = proc.daemon_alive(changed)
        assert info["pid"] == os.getpid()
        if owner == "other":
            info["pid"] += 1
        elif owner == "reused":
            info["create_time"] += 0.5
        elif owner == "corrupt":
            changed.write_bytes(b"{")
            return
        elif owner == "missing":
            changed.unlink()
            return
        elif owner == "null_time":
            info["create_time"] = None
        elif owner == "unknown_time":
            monkeypatch.setattr(proc, "create_time", lambda pid: None)
            return
        changed.write_text(json.dumps(info), encoding="utf-8")

    srv.serve_forever.side_effect = serve_forever
    assert daemon_main.main() == 0
    if owner == "unknown_time":
        assert local.exists() and mirror.exists()
    elif owner in ("self", "missing"):
        assert not local.exists() and not mirror.exists()
    else:
        assert [path for path in (local, mirror) if path.exists()] == [changed]


@pytest.mark.parametrize("bad", [
    "", ".", "..", "../a", "a/b", "a\\b", "a\0b", "C:job", "%2e%2e", "a%2Fb",
])
def test_job_dir_rejects_unsafe_ids(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path)
    with pytest.raises(ValueError, match="invalid job ID"):
        config.job_dir(bad)


def test_job_dir_accepts_generated_and_custom_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path)
    for job_id in (jobs.new_job_id(), "j1", "dead", "pend", "live", "c1", "custom_job-1.2"):
        assert config.job_dir(job_id) == tmp_path / job_id


def test_persist_rejects_replaced_job_directory(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setattr(config, "JOBS_DIR", root)
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "job.json").write_bytes(b"original")
    (root / "j1").symlink_to(outside, target_is_directory=True)
    job = jobs.Job(id="j1", method="lora", preset="default")
    with pytest.raises(ValueError, match="job directory"):
        job.persist()
    assert (outside / "job.json").read_bytes() == b"original"


@pytest.fixture
def daemon_http():
    manager = Mock()
    manager.get.return_value = None
    return SimpleNamespace(manager=manager, request_shutdown=Mock())


def _status(srv, method, path, headers=None, body=b""):
    # Feed the standard HTTP parser and daemon handler without binding a port.
    head = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    for key, value in (headers or {}).items():
        head += f"{key}: {value}\r\n"
    request = BytesIO((head + "\r\n").encode("ascii") + body)
    response = BytesIO()
    transport = SimpleNamespace(makefile=lambda *args: request, sendall=response.write)
    server._Handler(transport, (config.HOST, 0), srv)
    return int(response.getvalue().split(b" ", 2)[1])


def test_unsafe_routes_do_not_reach_manager(daemon_http):
    for bad in ("..", "%2e%2e", "a%2Fb", "a/b", "a\\b", "%00"):
        assert _status(daemon_http, "GET", f"/jobs/{bad}") == 400
        assert _status(daemon_http, "GET", f"/jobs/{bad}/logs") == 400
        assert _status(daemon_http, "POST", f"/jobs/{bad}/stop") == 400
    daemon_http.manager.get.assert_not_called()
    daemon_http.manager.stop.assert_not_called()
    assert _status(daemon_http, "GET", "/jobs/j1") == 404
    daemon_http.manager.get.assert_called_once_with("j1")


@pytest.mark.parametrize(
    "length",
    ["-1", "bad", "+1", "9" * 5000, str(server._MAX_JSON_BYTES + 1)],
    ids=["negative", "text", "signed", "many-digits", "oversize"],
)
def test_invalid_content_length_rejected_before_dispatch(daemon_http, length):
    for path in ("/jobs", "/shutdown", "/jobs/j1/stop"):
        assert _status(daemon_http, "POST", path, {"Content-Length": length}) == 400
    daemon_http.manager.submit.assert_not_called()
    daemon_http.manager.stop.assert_not_called()
    daemon_http.request_shutdown.assert_not_called()


def test_duplicate_content_length_rejected(daemon_http):
    headers = {"Content-Length": "0", "content-length": "1"}
    assert _status(daemon_http, "POST", "/shutdown", headers) == 400
    daemon_http.request_shutdown.assert_not_called()


def test_invalid_length_closes_connection_before_next_request(daemon_http):
    unread = b"GET /jobs/j1 HTTP/1.1\r\nHost: localhost\r\n\r\n"
    assert _status(daemon_http, "POST", "/jobs", {"Content-Length": "bad"}, unread) == 400
    daemon_http.manager.get.assert_not_called()


def test_truncated_body_cannot_trigger_shutdown(daemon_http):
    assert _status(daemon_http, "POST", "/shutdown", {"Content-Length": "5"}, b"{}") == 400
    daemon_http.request_shutdown.assert_not_called()


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Length": "0\v"},
        {"Transfer-Encoding": "chunked"},
        {"Transfer-Encoding": "chunked", "Content-Length": "0"},
    ],
)
def test_invalid_body_framing_cannot_trigger_shutdown(daemon_http, headers):
    assert _status(daemon_http, "POST", "/shutdown", headers) == 400
    daemon_http.request_shutdown.assert_not_called()


@pytest.mark.parametrize(
    "body", [b"{", b"[]", b"[" * 2000 + b"]" * 2000],
    ids=["broken", "non-object", "deeply-nested"],
)
def test_invalid_json_cannot_trigger_shutdown(daemon_http, body):
    headers = {"Content-Length": str(len(body))}
    assert _status(daemon_http, "POST", "/shutdown", headers, body) == 400
    daemon_http.request_shutdown.assert_not_called()


def test_submit_accepts_valid_body_at_limit(daemon_http):
    body = b'{"method":"lora"}'.ljust(server._MAX_JSON_BYTES)
    daemon_http.manager.submit.return_value = jobs.Job(id="j1", method="lora", preset="default")
    headers = {"Content-Length": f" 0{len(body)}\t"}
    assert _status(daemon_http, "POST", "/jobs", headers, body) == 201
    assert daemon_http.manager.submit.call_args.kwargs["method"] == "lora"
