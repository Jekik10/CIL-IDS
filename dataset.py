import math
from torch.utils.data import Dataset as TorchDataset
import numpy as np

class Dataset(TorchDataset):
    def __init__(self, data, labels, task_classes, max_samples_per_class=75000, min_samples_per_class=1000):
        self.data = data
        self.labels = labels
        # benign (class 0) traffic is always present
        self.classes_in_task = [0] + task_classes
        self.indices = []
        for c in self.classes_in_task:
            c_indices = [i for i, label in enumerate(labels) if label == c]
            count = len(c_indices)
            if count > max_samples_per_class:
                # undersample to max_samples_per_class
                c_indices = np.random.choice(c_indices, max_samples_per_class, replace=False).tolist()
            elif count < min_samples_per_class and count > 0:
                multiplier = math.ceil(min_samples_per_class / count)
                # oversample to reach at least min_samples_per_class
                c_indices = c_indices * multiplier
                c_indices = c_indices[:min_samples_per_class]
            self.indices.extend(c_indices)

        np.random.shuffle(self.indices)

    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        return self.data[original_idx], self.labels[original_idx]

    def __len__(self):
        return len(self.indices)
