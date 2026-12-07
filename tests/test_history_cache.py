"""Regression coverage for caching list data across collection moves."""
import json
from unittest.mock import patch

from web.services import config_service, training_service
from web.services.training import history_batch, history_config_chips, history_store


def _task(directory, name, **overrides):
    task = directory / name
    task.mkdir()
    meta = dict(id=name, state="idle", job="training", history_group_key="key", history_group_label="config", history_run_label="run", **overrides)
    (task / 'meta.json').write_text(json.dumps(meta))
    (task / 'config.snapshot.toml').write_text('mixed_precision="fp16"')
    return task


def test_warm_cache_and_file_invalidation(tmp_path, monkeypatch):
    monkeypatch.setattr(training_service, 'HISTORY_DIR', tmp_path)
    task = _task(tmp_path, 'one')
    def read():
        return history_store._list_history_tasks(include_archived=True)[0]
    with patch.object(history_config_chips, 'history_config_chips_from_snapshot_text', wraps=history_config_chips.history_config_chips_from_snapshot_text) as parse:
        first = read()
        assert read() == first
        assert parse.call_count == 1
        history_batch.batch_set_history_group(['one'], 'new')
        assert read()['group'] == 'new'
        (task / 'metrics.jsonl').write_text('{"step":2,"loss":1.3}\n')
        assert read()['last_step'] == 2
        (task / 'config.snapshot.toml').write_text('mixed_precision="bf16"\n')
        assert read()['precision_preference'] == 'bf16'
        assert parse.call_count == 2
    monkeypatch.setattr(training_service, 'ROOT', tmp_path / 'different-root')
    assert read()['project_root_abs'] == str(tmp_path / 'different-root')
    with patch.object(history_store, '_history_summary', wraps=history_store._history_summary) as summarize:
        monkeypatch.setattr(config_service, 'CONFIGS_DIR', tmp_path / 'different-configs')
        read()
        assert summarize.call_count == 1
        meta_path = task / 'meta.json'
        meta = json.loads(meta_path.read_text()); meta['state'] = 'running'; meta_path.write_text(json.dumps(meta))
        read(); read()
        assert summarize.call_count == 3


def test_move_expands_once_and_leaves_matching_sibling_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(training_service, 'HISTORY_DIR', tmp_path)
    _task(tmp_path, 'requested')
    sibling = _task(tmp_path, 'sibling', group='new') / 'meta.json'
    signature = sibling.stat()
    with patch.object(history_batch, '_history_meta_records', wraps=history_batch._history_meta_records) as scan:
        result = history_batch.batch_set_history_group(['requested'], 'new')
    assert scan.call_count == 1
    assert [(task['id'], task['group']) for task in result['tasks']] == [('requested', 'new'), ('sibling', 'new')]
    assert (signature.st_ino, signature.st_mtime_ns) == (sibling.stat().st_ino, sibling.stat().st_mtime_ns)
