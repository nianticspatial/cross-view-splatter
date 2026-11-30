import random

from torch.utils.data import DataLoader


class WeightedRandomDataloader:
    """
    Wraps multiple dataloaders  and samples from them with a given probability. Returns a single batch from a random dataloader.
    """

    def __init__(self, dataloaders: list[DataLoader], weights: list[float], steps_per_epoch: int):
        if not dataloaders:
            raise ValueError("Dataloaders list cannot be empty.")
        if not weights or len(dataloaders) != len(weights):
            raise ValueError("A weight must be provided for each dataloader.")
        if not abs(sum(weights) - 1.0) < 1e-6:
            raise ValueError("Weights must sum to 1.")

        self.dataloaders = dataloaders
        self.weights = weights
        self.steps_per_epoch = steps_per_epoch
        self._iterators = []
        self._step_count = 0
        self._dataloader_indices = list(range(len(self.dataloaders)))

    def __iter__(self):
        self._iterators = [iter(dl) for dl in self.dataloaders]
        self._step_count = 0
        return self

    def __next__(self):
        if self._step_count >= self.steps_per_epoch:
            raise StopIteration

        chosen_dl_idx = random.choices(self._dataloader_indices, weights=self.weights, k=1)[0]
        chosen_iterator = self._iterators[chosen_dl_idx]

        try:
            batch = next(chosen_iterator)
        except StopIteration:
            self._iterators[chosen_dl_idx] = iter(self.dataloaders[chosen_dl_idx])
            chosen_iterator = self._iterators[chosen_dl_idx]
            batch = next(chosen_iterator)

        if isinstance(batch, dict):
            batch["dataloader_idx"] = chosen_dl_idx
        else:
            batch = (*batch, chosen_dl_idx)

        self._step_count += 1
        return batch

    def __len__(self):
        return self.steps_per_epoch
