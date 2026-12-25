import torch

from library.datasets.dataset_getitem import (
    register_dataset_dataloader_state,
    register_shared_dataloader_state,
)


class collator_class:
    def __init__(self, epoch, step, dataset):
        self.current_epoch = epoch
        self.current_step = step
        self.dataset = dataset
        register_shared_dataloader_state(epoch, step)

    def __setstate__(self, state):
        self.__dict__.update(state)
        register_shared_dataloader_state(self.current_epoch, self.current_step)

    def __call__(self, examples):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset = worker_info.dataset
        else:
            dataset = self.dataset

        register_dataset_dataloader_state(
            dataset, self.current_epoch, self.current_step
        )
        dataset.set_current_epoch(self.current_epoch.value)
        dataset.set_current_step(self.current_step.value)
        return examples[0]
