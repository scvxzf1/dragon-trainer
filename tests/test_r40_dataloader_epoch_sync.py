from multiprocessing import Value, get_context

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
    )
    try:
        assert set(_flatten(loader)) == {f"sample-{i}" for i in range(8)}
        epoch.value = 1
        assert set(_flatten(loader)) == {f"sample-{i}" for i in range(8)}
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
