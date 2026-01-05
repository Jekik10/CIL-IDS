import copy
from abc import ABC, abstractmethod
import torch

from .common import create_optimizer


class BaseStrategy(ABC):
    def __init__(self, model, criterion, batch_size, lr, new_task_lr):
        self.model = model
        self.criterion = criterion
        self.batch_size = batch_size
        self.lr = lr
        self.new_task_lr = new_task_lr
        self.optimizer = create_optimizer(self.model, self.lr)
        self.seen_classes = set()

    def train(self, train_loader, task_id, val_loader, epochs, patience):
        """
        Main training loop with validation and early stopping.
        """
        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = copy.deepcopy(self.model.state_dict())

        for epoch in range(epochs):
            self._train_one_epoch(train_loader, task_id, epoch, epochs)

            val_loss = self._validate_one_epoch(val_loader)
            print(f"Epoch [{epoch + 1}/{epochs}], Validation Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        self.model.load_state_dict(best_model_state)

    @abstractmethod
    def classify(self, X_eval_tensor):
        """
        Classifies the given inputs using the current model.
        """
        raise NotImplementedError

    @abstractmethod
    def _get_replay_loader(self, task_id):
        """
        Returns the replay loader for the strategy.
        """
        raise NotImplementedError

    @abstractmethod
    def _train_one_epoch(self, train_loader, task_id, epoch, epochs):
        """
        Trains the model for one epoch on the provided training data.
        """
        raise NotImplementedError

    def _validate_one_epoch(self, val_loader):
        """
        Performs one epoch of validation.
        """
        self.model.eval()
        total_val_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for features, labels in val_loader:
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                batch_size = features.shape[0]
                total_val_loss += loss.item() * batch_size
                total_samples += batch_size

        return total_val_loss / total_samples

    def after_task_training(
        self, train_dataset, X_train_tensor, y_train_tensor, new_classes
    ):
        """
        Hook called after training on a task is completed.
        """
        self.model.eval()
        self.seen_classes.update(new_classes)

    def after_task_model_update(self, **kwargs):
        """
        Hook called after the model is updated for a new task.
        """
        self.optimizer = create_optimizer(self.model, self.new_task_lr)
