from itertools import cycle
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .base_strategy import BaseStrategy


class iCaRL(BaseStrategy):
    def __init__(
        self,
        model,
        criterion,
        batch_size,
        lr,
        new_task_lr,
        buffer_size,
        device,
        distillation_lambda,
    ):
        super().__init__(model, criterion, batch_size, lr, new_task_lr)
        self.buffer_size = buffer_size
        self.device = device
        self.distillation_lambda = distillation_lambda

        self.replay_buffer = []
        self.exemplars = {}
        self.exemplar_means = {}

    def _get_replay_loader(self, task_id):
        if task_id == 0 or not self.replay_buffer:
            return None

        # stack the data and labels from the memory buffer into tensors
        replay_features = torch.stack([item[0] for item in self.replay_buffer])
        replay_labels = torch.stack([item[1] for item in self.replay_buffer])
        replay_logits = torch.stack([item[2] for item in self.replay_buffer])

        replay_dataset = TensorDataset(replay_features, replay_labels, replay_logits)

        return DataLoader(
            dataset=replay_dataset, batch_size=self.batch_size, shuffle=True
        )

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

    def classify(self, X_eval_tensor):
        preds = []

        with torch.no_grad():
            eval_features = self.model.feature_extractor(X_eval_tensor)
            for feature in eval_features:
                closest_class = None
                closest_distance = float("inf")

                for c in self.exemplar_means:
                    # find the closest class mean
                    dist = torch.norm(feature - self.exemplar_means[c])
                    if dist < closest_distance:
                        closest_distance = dist
                        closest_class = c
                preds.append(closest_class)

        return torch.tensor(preds).to(self.device)

    def after_task_training(
        self, train_dataset, X_train_tensor, y_train_tensor, new_classes
    ):
        super().after_task_training(
            train_dataset, X_train_tensor, y_train_tensor, new_classes
        )
        self._update_memory(X_train_tensor, y_train_tensor, new_classes)
        self._compute_class_means()

    def _update_memory(self, X_train_tensor, y_train_tensor, new_classes):
        num_total_classes = len(self.seen_classes)
        exemplars_per_class = self.buffer_size // num_total_classes

        # trim exemplars for old classes if necessary
        for c in self.exemplars:
            if c not in new_classes:
                self.exemplars[c] = self.exemplars[c][:exemplars_per_class]

        self.model.eval()

        for c in new_classes:
            indices = (y_train_tensor == c).nonzero(as_tuple=True)[0]
            current_features = X_train_tensor[indices]
            current_labels = y_train_tensor[indices]

            # if we have old exemplars for this class, combine them with the new data
            if c in self.exemplars and len(self.exemplars[c]) > 0:
                old_features = torch.stack([item[0] for item in self.exemplars[c]])
                old_labels = torch.stack([item[1] for item in self.exemplars[c]])

                candidate_features = torch.cat((old_features, current_features), dim=0)
                candidate_labels = torch.cat((old_labels, current_labels), dim=0)
            else:
                candidate_features = current_features
                candidate_labels = current_labels

            if len(candidate_features) == 0:
                continue

            with torch.no_grad():
                feature = self.model.feature_extractor(candidate_features)

            # normalize features
            feature = torch.nn.functional.normalize(feature, p=2, dim=1)

            # compute class mean
            class_mean = torch.mean(feature, dim=0)

            # herding
            selected_indices = []
            current_sum = torch.zeros_like(class_mean)

            current_k = min(exemplars_per_class, len(feature))

            for k in range(current_k):
                # we want to select the exemplar that, when added to the current sum,
                # brings the average closest to the class mean
                target = class_mean * (k + 1) - current_sum

                distances = torch.norm(feature - target, dim=1)

                if len(selected_indices) > 0:
                    # avoid selecting the same exemplar again
                    distances[selected_indices] = float("inf")

                # select the best exemplar
                best_idx = int(torch.argmin(distances).item())

                selected_indices.append(best_idx)
                current_sum += feature[best_idx]

            self.exemplars[c] = [
                (candidate_features[idx], candidate_labels[idx])
                for idx in selected_indices
            ]

        # update replay buffer
        self.replay_buffer = []
        with torch.no_grad():
            for c in self.exemplars:
                for feature, label in self.exemplars[c]:
                    logits = self.model(feature.unsqueeze(0)).squeeze(0)
                    self.replay_buffer.append((feature, label, logits))

    def _distillation_loss(self, student_logits, teacher_logits, T=2.0):
        num_teacher_cls = teacher_logits.shape[1]

        student_dist = F.log_softmax(student_logits[:, :num_teacher_cls] / T, dim=1)
        teacher_dist = F.softmax(teacher_logits / T, dim=1)

        return nn.KLDivLoss(reduction="batchmean")(student_dist, teacher_dist) * (T**2)

    def _compute_class_means(self):
        self.model.eval()

        for c in self.exemplars:
            class_features = []
            # extract and normalize features
            for feature, _ in self.exemplars[c]:
                with torch.no_grad():
                    feat = self.model.feature_extractor(feature.unsqueeze(0))
                    feat = torch.nn.functional.normalize(feat, p=2, dim=1)
                    class_features.append(feat)

            # compute mean of class features
            class_features = torch.cat(class_features, dim=0)
            class_mean = torch.mean(class_features, dim=0)
            class_mean = torch.nn.functional.normalize(class_mean, p=2, dim=0)

            self.exemplar_means[c] = class_mean
