from itertools import cycle
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from .base_strategy import BaseStrategy

class DER(BaseStrategy):
    def __init__(self, model, criterion, batch_size, lr, new_task_lr, buffer_size, device, distillation_lambda):
        super().__init__(model, criterion, batch_size, lr, new_task_lr)
        self.buffer_size = buffer_size
        self.device = device
        self.distillation_lambda = distillation_lambda
        self.replay_buffer = []
        self.exemplars = {}
        self.seen_count = {}

    def _get_replay_loader(self, task_id):
        if task_id == 0:
            return None

        memory_data = torch.stack([item[0] for item in self.replay_buffer])
        memory_labels = torch.stack([item[1] for item in self.replay_buffer])
        memory_logits_dark = torch.stack([item[2] for item in self.replay_buffer])

        replay_dataset = TensorDataset(
            memory_data, memory_labels, memory_logits_dark)
        return DataLoader(dataset=replay_dataset, batch_size=self.batch_size, shuffle=True)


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
                # training on replay data with distillation
                try:
                    replay_features, replay_labels, teacher_logits = next(replay_iter)

                    student_logits = self.model(replay_features)
                    loss += self.criterion(student_logits, replay_labels)

                    # distillation loss should only be calculated on the logits of old classes
                    loss += self.distillation_lambda * self._distillation_loss(
                        student_logits, teacher_logits
                    )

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

        # add new classes to exemplars dictionary
        for cls in new_classes:
            if cls not in self.exemplars:
                self.exemplars[cls] = []

        # add new exemplars using reservoir sampling
        for idx in range(len(X_train_tensor)):
            cur_features = X_train_tensor[idx]
            cur_label_value = y_train_tensor[idx].item() # this is an integer
            cur_label = y_train_tensor[idx] # this is a tensor

            if cur_label_value not in self.seen_count:
                self.seen_count[cur_label_value] = 0
            self.seen_count[cur_label_value] += 1

            # reservoir sampling
            if len(self.exemplars[cur_label_value]) < exemplars_per_class:
                self.exemplars[cur_label_value].append((cur_features, cur_label))
            else:
                r = np.random.random_sample()
                if r < exemplars_per_class / self.seen_count[cur_label_value]:
                    victim_id = np.random.randint(0, len(self.exemplars[cur_label_value]))
                    self.exemplars[cur_label_value][victim_id] = (cur_features, cur_label)

        self.replay_buffer = []
        with torch.no_grad():
            for cls in self.exemplars:
                for (features, label) in self.exemplars[cls]:
                    logits = self.model(features.unsqueeze(0)).squeeze(0)
                    self.replay_buffer.append((features, label, logits))

    def classify(self, X_eval_tensor):
        with torch.no_grad():
            outputs = self.model(X_eval_tensor)
            # apply softmax to get probabilities
            probs = torch.nn.functional.softmax(outputs, dim=1)
            # get the predicted class (index of max probability)
            _, preds = torch.max(probs, dim=1)
        return preds.to(self.device)

    def _distillation_loss(self, student_logits, teacher_logits):
        num_teacher_cls = teacher_logits.shape[1]
        return torch.nn.functional.mse_loss(student_logits[:, :num_teacher_cls], teacher_logits)
