from itertools import cycle
from torch.utils.data import TensorDataset, DataLoader
import torch
import numpy as np
from .base_strategy import BaseStrategy

class ER(BaseStrategy):
    def __init__(self, model, criterion, batch_size, lr, new_task_lr, buffer_size, device, **kwargs):
        super().__init__(model, criterion, batch_size, lr, new_task_lr)
        self.buffer_size = buffer_size
        self.device = device
        self.replay_buffer = []
        self.exemplars = {}
        self.seen_count = {}

    def _get_replay_loader(self, task_id):
        if task_id == 0 or not self.replay_buffer:
            return None

        # stack the data and labels from the memory buffer into tensors
        memory_data = torch.stack([item[0] for item in self.replay_buffer])
        memory_labels = torch.stack([item[1] for item in self.replay_buffer])

        replay_dataset = TensorDataset(memory_data, memory_labels)

        return DataLoader(
            dataset=replay_dataset, batch_size=self.batch_size, shuffle=True)

    def _train_one_epoch(self, train_loader, task_id, epoch, epochs):
        # parallel iteration over train and replay loaders
        train_iter = iter(train_loader)

        replay_loader = self._get_replay_loader(task_id)
        if replay_loader is not None:
            replay_iter = cycle(replay_loader)
        else:
            replay_iter = None

        # loop until the training data is exhausted
        for i in range(len(train_loader)):
            self.optimizer.zero_grad()
            loss = 0.0

            # training on new data
            try:
                features, labels = next(train_iter)
                outputs = self.model(features)
                loss += self.criterion(outputs, labels)
            except StopIteration:
                pass

            if replay_iter is not None:
                # training on replay data
                try:
                    replay_features, replay_labels = next(replay_iter)

                    logits = self.model(replay_features)
                    loss += self.criterion(logits, replay_labels)

                except StopIteration:
                    pass

            if loss != 0.0:
                loss.backward()
                self.optimizer.step()

            if (i + 1) % 200 == 0:
                print(
                    f"Task [{task_id + 1}], Epoch [{epoch + 1}/{epochs}], "
                    f"Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}"
                )


    def after_task_training(self, train_dataset, X_train_tensor, y_train_tensor, new_classes):
        super().after_task_training(
            train_dataset, X_train_tensor, y_train_tensor, new_classes
        )
        self._update_memory(X_train_tensor, y_train_tensor, new_classes)


    def _update_memory(self, X_train_tensor, y_train_tensor, new_classes):
        num_total_classes = len(self.seen_classes)
        exemplars_per_class = self.buffer_size // num_total_classes

        # reduce exemplars for old classes if necessary
        for cls in self.exemplars:
            current_len = len(self.exemplars[cls])
            if current_len > exemplars_per_class:
                keep_indices = np.random.choice(
                    current_len,
                    size=exemplars_per_class,
                    replace=False
                )
                self.exemplars[cls] = [self.exemplars[cls][i] for i in keep_indices]

        # initialize exemplar lists for new classes
        for cls in new_classes:
            if cls not in self.exemplars:
                self.exemplars[cls] = []

        # add new exemplars using reservoir sampling
        for idx in range(len(X_train_tensor)):
            cur_features = X_train_tensor[idx]
            cur_label_value = y_train_tensor[idx].item()
            cur_label = y_train_tensor[idx]

            if cur_label_value not in self.seen_count:
                self.seen_count[cur_label_value] = 0
            self.seen_count[cur_label_value] += 1

            # if there's still space, add the exemplar directly
            if len(self.exemplars[cur_label_value]) < exemplars_per_class:
                self.exemplars[cur_label_value].append((cur_features, cur_label))
            else:
                # reservoir sampling to decide whether to replace an existing exemplar
                r = np.random.random_sample()
                if r < exemplars_per_class / self.seen_count[cur_label_value]:
                    victim_id = np.random.randint(0, len(self.exemplars[cur_label_value]))
                    self.exemplars[cur_label_value][victim_id] = (cur_features, cur_label)

        self.replay_buffer = []
        with torch.no_grad():
            for cls in self.exemplars:
                for (features, label) in self.exemplars[cls]:
                    self.replay_buffer.append((features, label))

    def classify(self, X_eval_tensor):
        with torch.no_grad():
            outputs = self.model(X_eval_tensor)
            # apply softmax to get probabilities
            probs = torch.nn.functional.softmax(outputs, dim=1)
            # get the predicted class (index of max probability)
            _, preds = torch.max(probs, dim=1)
        return preds.to(self.device)
