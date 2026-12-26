import pickle
import random
from multiprocessing import Value, get_all_start_methods, get_context
from types import SimpleNamespace

import pytest
import torch

from library.datasets.base import BaseDataset
from library.datasets.buckets import BucketBatchIndex, BucketManager
from library.datasets.collator import collator_class
from library.datasets.group import DatasetGroup
from library.training.adaptive_runtime.resume_data import StatefulDatasetView


class _EpochDataset(BaseDataset):
    def __init__(self, count, seed=0, batch_size=1):
        super().__init__(
            network_multiplier=1.0,
            debug_dataset=False,
            resolution=256,
            enable_bucket=False,
        )
        self.seed = seed
        self.bucket_manager = BucketManager((256, 256), 128, 512, 64)
        self.bucket_manager.resos = [(256, 256)]
        self.bucket_manager.reso_to_id = {(256, 256): 0}
        self.bucket_manager.buckets = [[f"sample-{i}" for i in range(count)]]
        self.num_train_images = count
        self.num_reg_images = 0
        self.buckets_indices = [
            BucketBatchIndex(0, batch_size, i)
            for i in range(count // batch_size)
        ]
        if count % batch_size:
            self.buckets_indices.append(
                BucketBatchIndex(0, batch_size, count // batch_size)
            )
        self._length = len(self.buckets_indices)
        self.caching_mode = "epoch-sync-test"
        self.shuffle_count = 0
        self.shuffle_buckets()

    def shuffle_buckets(self):
        self.shuffle_count += 1
        super().shuffle_buckets()

    def get_item_for_caching(self, bucket, bucket_batch_size, image_index):
        return tuple(bucket[image_index : image_index + bucket_batch_size])


class _ReportingDataset(_EpochDataset):
    def get_item_for_caching(self, bucket, bucket_batch_size, image_index):
        return self.current_epoch, self.current_step, bucket[image_index]


def _make_loader(count, seed, *, workers=0, persistent=False, batch_size=1):
    dataset = _EpochDataset(count, seed=seed, batch_size=batch_size)
    group = DatasetGroup([dataset])
    epoch = Value("i", 0)
    step = Value("i", 0)
    collator_dataset = group if workers == 0 else None
    collator = collator_class(epoch, step, collator_dataset)
    loader = torch.utils.data.DataLoader(
        group,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=workers,
        persistent_workers=persistent,
    )
    return dataset, epoch, loader


def _flatten(loader):
    return [sample for batch in loader for sample in batch]


def _order_at(epoch, seed=17):
    reference = _EpochDataset(8, seed=seed)
    reference.set_current_epoch(epoch)
    return [reference[i][0] for i in range(len(reference))]


def test_first_fetch_observes_counters_changed_before_collation():
    dataset, epoch, loader = _make_loader(8, seed=17)
    epoch.value = 2
    loader.collate_fn.current_step.value = 11
    assert next(iter(loader)) == (_order_at(2)[0],)
    assert (dataset.current_epoch, dataset.current_step) == (2, 11)
    assert _flatten(loader) == _order_at(2)


def test_two_groups_keep_independent_counters_before_first_batch():
    left, epoch_a, loader_a = _make_loader(8, seed=17)
    right, epoch_b, loader_b = _make_loader(8, seed=17)
    epoch_a.value, epoch_b.value = 1, 3
    loader_a.collate_fn.current_step.value = 5
    loader_b.collate_fn.current_step.value = 9
    assert _flatten(loader_a) == _order_at(1)
    assert _flatten(loader_b) == _order_at(3)
    assert (left.current_step, right.current_step) == (5, 9)
    epoch_a.value = 2
    assert _flatten(loader_a) == _order_at(2)
    assert _flatten(loader_b) == _order_at(3)


def test_pickle_rebinds_collator_and_group_with_picklable_counters():
    group = DatasetGroup([_ReportingDataset(8, seed=17)])
    collator = collator_class(SimpleNamespace(value=0), SimpleNamespace(value=0), group)
    restored = pickle.loads(pickle.dumps(collator))
    restored.current_epoch.value, restored.current_step.value = 1, 7
    assert restored.dataset[0] == (1, 7, _order_at(1)[0])
    assert group[0] == (0, 0, _order_at(0)[0])


@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("binding", ["leaf", "group", "unbound"])
def test_worker_start_preserves_loader_binding(method, binding):
    if method not in get_all_start_methods():
        pytest.skip(f"{method} unavailable")
    context = get_context(method)
    dataset = _ReportingDataset(8, seed=17)
    target = dataset if binding == "leaf" else DatasetGroup([dataset])
    epoch = context.Value("i", 0)
    step = context.Value("i", 0)
    collator = collator_class(epoch, step, None if binding == "unbound" else target)
    loader = torch.utils.data.DataLoader(
        target, collate_fn=collator, num_workers=1, multiprocessing_context=context,
    )
    # Both collators exist before the first worker inherits the parent process.
    other = collator_class(context.Value("i", 3), context.Value("i", 9), None)
    epoch.value, step.value = 1, 5
    assert pickle.loads(pickle.dumps(target))[0] == (0, 0, _order_at(0)[0])
    assert list(loader) == [(1, 5, sample) for sample in _order_at(1)]
    assert other.current_epoch.value == 3


@pytest.mark.parametrize("pinned", [False, True])
def test_shuffle_preserves_global_rng_and_forward_order(monkeypatch, pinned):
    if pinned:
        monkeypatch.setenv("ANIMA_MULTIGPU_PINNED_ORDER", "1")
    else:
        monkeypatch.delenv("ANIMA_MULTIGPU_PINNED_ORDER", raising=False)
    dataset = _EpochDataset(8, seed=17)
    indices = list(range(8))
    samples = [f"sample-{i}" for i in range(8)]
    state = random.getstate()
    for epoch in range(5):
        rng = random.Random(17 + epoch)
        if not pinned:
            rng.shuffle(indices)
            rng.shuffle(samples)
        dataset.set_current_epoch(epoch)
        assert [dataset[i][0] for i in range(8)] == [samples[i] for i in indices]
        assert random.getstate() == state


def test_loader_rollback_restores_both_permutations():
    dataset, epoch, loader = _make_loader(8, seed=17)
    epoch.value = 4
    _flatten(loader)
    epoch.value = 1
    assert _flatten(loader) == _order_at(1)
    reference = _EpochDataset(8, seed=17)
    reference.set_current_epoch(1)
    assert dataset.buckets_indices == reference.buckets_indices
    assert dataset.bucket_manager.buckets == reference.bucket_manager.buckets
    epoch.value = 2
    assert _flatten(loader) == _order_at(2)


def test_direct_rollback_replays_largest_bucket_first_with_repeats(monkeypatch):
    monkeypatch.delenv("ANIMA_MULTIGPU_PINNED_ORDER", raising=False)

    def build():
        dataset = _EpochDataset(6, seed=31)
        dataset.bucket_manager.resos = [(256, 256), (320, 256)]
        dataset.bucket_manager.buckets = [["a", "a", "b"], ["c", "d", "c"]]
        dataset.buckets_indices = [BucketBatchIndex(b, 1, i) for b in range(2) for i in range(3)]
        dataset._largest_bucket_index = None
        dataset.shuffle_buckets()
        return dataset

    dataset, fresh = build(), build()
    dataset.set_current_epoch(4)
    dataset.set_current_epoch(1)
    fresh.set_current_epoch(1)
    assert dataset.buckets_indices[0].bucket_index == 1
    assert dataset.buckets_indices == fresh.buckets_indices
    assert dataset.bucket_manager.buckets == fresh.bucket_manager.buckets


@pytest.mark.parametrize(
    ("workers", "persistent"), [(0, False), (2, False), (2, True)]
)
def test_epoch_boundary_returns_all_samples(workers, persistent):
    dataset, epoch, loader = _make_loader(
        8, seed=17, workers=workers, persistent=persistent
    )
    try:
        first = _flatten(loader)
        epoch.value = 1
        second = _flatten(loader)
    finally:
        if persistent:
            loader._iterator._shutdown_workers()

    expected = {f"sample-{i}" for i in range(8)}
    assert set(first) == expected and len(first) == 8
    assert set(second) == expected and len(second) == 8
    assert len(set(second)) == 8


def test_seeds_zero_to_thirty_one_have_no_epoch_one_leak():
    for seed in range(32):
        _, epoch, loader = _make_loader(8, seed=seed)
        _flatten(loader)
        epoch.value = 1
        samples = _flatten(loader)
        assert len(samples) == 8
        assert set(samples) == {f"sample-{i}" for i in range(8)}


def test_batch_tail_is_preserved_at_epoch_boundary():
    _, epoch, loader = _make_loader(5, seed=23, batch_size=2)
    _flatten(loader)
    epoch.value = 1
    batches = list(loader)
    samples = [sample for batch in batches for sample in batch]
    assert sorted(len(batch) for batch in batches) == [1, 2, 2]
    assert set(samples) == {f"sample-{i}" for i in range(5)}


def test_same_epoch_does_not_reshuffle_and_rollback_matches_direct_behavior():
    dataset, epoch, loader = _make_loader(8, seed=31)
    _flatten(loader)
    epoch.value = 1
    first_epoch_one = _flatten(loader)
    shuffle_count = dataset.shuffle_count
    second_epoch_one = _flatten(loader)
    assert second_epoch_one == first_epoch_one
    assert dataset.shuffle_count == shuffle_count

    epoch.value = 0
    _flatten(loader)
    assert dataset.current_epoch == 0
    assert dataset.shuffle_count == shuffle_count


def test_spawn_workers_receive_shared_state_after_collator_unpickle():
    context = get_context("spawn")
    dataset = _EpochDataset(8, seed=37)
    group = DatasetGroup([dataset])
    epoch = context.Value("i", 0)
    step = context.Value("i", 0)
    loader = torch.utils.data.DataLoader(
        group,
        batch_size=1,
        shuffle=False,
        collate_fn=collator_class(epoch, step, None),
        num_workers=2,
        multiprocessing_context=context,
        persistent_workers=True,
    )
    try:
        assert _flatten(loader) == _order_at(0, seed=37)
        epoch.value = 1
        assert _flatten(loader) == _order_at(1, seed=37)
        epoch.value = 0
        assert _flatten(loader) == _order_at(0, seed=37)
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()


def test_empty_dataset_returns_without_collator_or_index_access():
    _, _, loader = _make_loader(0, seed=41, workers=2)
    assert list(loader) == []


def test_stateful_resume_view_keeps_its_independent_epoch_state():
    dataset = _EpochDataset(8, seed=43)
    group = DatasetGroup([dataset])
    epoch = Value("i", 0)
    step = Value("i", 0)
    collator_class(epoch, step, group)
    view = StatefulDatasetView(group, seed=47)

    view.set_epoch(0)
    view[0]

    assert dataset.current_epoch == 1
    assert dataset.current_step == 0


def test_epoch_logs_cannot_advance_cursor_rng_even_on_error(monkeypatch):
    dataset = _EpochDataset(8, seed=17)
    state = random.getstate()

    def noisy_log(message):
        random.getrandbits(31)

    def broken_log(message):
        noisy_log(message)
        raise RuntimeError("log failure")

    monkeypatch.setattr("library.datasets.base.logger.info", noisy_log)
    dataset.set_current_epoch(1)
    assert random.getstate() == state
    monkeypatch.setattr("library.datasets.base.logger.warning", broken_log)
    with pytest.raises(RuntimeError, match="log failure"):
        dataset.set_current_epoch(0)
    assert random.getstate() == state
    assert dataset.current_epoch == 1


@pytest.mark.skipif("fork" not in get_all_start_methods(), reason="fork unavailable")
def test_unrelated_fork_loader_ignores_unbound_collator():
    other = collator_class(Value("i", 3), Value("i", 9), None)
    loader = torch.utils.data.DataLoader(
        _ReportingDataset(8, seed=17), batch_size=None,
        num_workers=1, multiprocessing_context=get_context("fork"),
    )
    assert list(loader) == [[0, 0, sample] for sample in _order_at(0)]
    assert other.current_epoch.value == 3


def test_empty_batch_preserves_state_and_noncontiguous_cpu_batch_is_unchanged():
    dataset, epoch, loader = _make_loader(8, seed=17)
    epoch.value = 1
    with pytest.raises(IndexError, match="list index out of range"):
        loader.collate_fn([])
    assert dataset.current_epoch == 0
    tensor = torch.arange(12, dtype=torch.float64, device="cpu").view(3, 4).t()
    assert not tensor.is_contiguous()
    assert loader.collate_fn([tensor]) is tensor
    assert dataset.current_epoch == 1


def test_loader_registration_does_not_retain_dataset_or_counters():
    import gc
    import weakref

    dataset, epoch, loader = _make_loader(8, seed=17)
    refs = [weakref.ref(obj) for obj in (dataset, epoch, loader.collate_fn.current_step)]
    del dataset, epoch, loader
    gc.collect()
    assert all(ref() is None for ref in refs)
