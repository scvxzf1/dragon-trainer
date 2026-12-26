import torch

from library.datasets.dataset_getitem import register_dataset_dataloader_state


class collator_class:
    def __init__(self, epoch, step, dataset):
        self.current_epoch = epoch
        self.current_step = step
        self.dataset = dataset
        if dataset is not None:
            register_dataset_dataloader_state(dataset, epoch, step)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.dataset is not None:
            register_dataset_dataloader_state(self.dataset, self.current_epoch, self.current_step)

    def __call__(self, examples):
        example = examples[0]
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            dataset = worker_info.dataset
        else:
            dataset = self.dataset

        dataset.set_current_epoch(self.current_epoch.value)
        dataset.set_current_step(self.current_step.value)
        return example
