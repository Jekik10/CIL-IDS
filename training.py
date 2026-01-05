import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from dataset import Dataset


def get_task_accuracy(strategy, X_test_tensor, y_test_tensor, classes_in_task):
    """Evaluate the model on the test set for the given task classes."""
    test_indices = [
        i for i, label in enumerate(y_test_tensor.cpu()) if label in classes_in_task
    ]

    X_test_task = X_test_tensor[test_indices]
    y_test_task = y_test_tensor[test_indices]

    predicted = strategy.classify(X_test_task)

    total = y_test_task.size(0)
    correct = (predicted == y_test_task).sum().item()
    return 100 * correct / total, y_test_task, predicted


def get_attack_accuracy(y_test_task, predicted):
    """Compute accuracy considering only attack classes (non-zero labels)."""
    attack_only_indices = [i for i, label in enumerate(y_test_task) if label != 0]

    if len(attack_only_indices) > 0:
        y_test_task_attacks = y_test_task[attack_only_indices]
        predicted_attacks = predicted[attack_only_indices]

        total_attacks = y_test_task_attacks.size(0)
        correct_attacks = (predicted_attacks == y_test_task_attacks).sum().item()
        return 100 * correct_attacks / total_attacks
    return np.nan


def evaluate_after_task(
    model, strategy, task_id, task_map, data, accuracy_matrix, attack_accuracy_matrix
):
    """Evaluate the model after training on a task."""
    num_tasks = len(task_map)
    all_y_true_test = []
    all_y_pred_test = []

    with torch.no_grad():
        model.eval()

        if task_id == num_tasks - 1:
            all_seen_classes = [0] + [cls for task in task_map for cls in task]
            final_accuracy, y_true_final, y_pred_final = get_task_accuracy(
                strategy, data["X_test_tensor"], data["y_test_tensor"], all_seen_classes
            )
            all_y_true_test.extend(y_true_final.cpu().numpy())
            all_y_pred_test.extend(y_pred_final.cpu().numpy())

        # evaluate on all tasks defined in the scenario to track
        # knowledge retention and catastrophic forgetting
        for k in range(num_tasks):
            classes_in_k = [0] + task_map[k]
            task_accuracy, y_test_task_k, predicted_k = get_task_accuracy(
                strategy, data["X_test_tensor"], data["y_test_tensor"], classes_in_k
            )
            accuracy_matrix[task_id, k] = task_accuracy
            attack_accuracy_matrix[task_id, k] = get_attack_accuracy(
                y_test_task_k, predicted_k
            )

    return accuracy_matrix, attack_accuracy_matrix, all_y_true_test, all_y_pred_test


def train_one_task(
    strategy,
    model,
    criterion,
    task_id,
    task_classes,
    class_weights,
    data,
    args,
    device,
    task_map,
):
    """Train the model on a single task."""
    print(
        f"--- Training on Task {task_id + 1}/{len(task_map)} with strategy: {args.strategy} ---"
    )
    print(f"Attack classes in this task: {task_classes}")

    train_dataset = Dataset(
        data["X_train_tensor"], data["y_train_tensor"], task_classes
    )

    train_labels_in_task = data["y_train_tensor"][train_dataset.indices]

    class_counts = torch.bincount(train_labels_in_task)
    class_weights_task = 1.0 / class_counts.float()

    weights = []
    for label in train_labels_in_task:
        if label == 0:
            weights.append(2*class_weights_task[label])  # increase weight for benign class
        else:
            weights.append(class_weights_task[label])

    sample_weights = torch.tensor(weights)

    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=args.batch_size, sampler=sampler, shuffle=False
    )

    # collect validation samples for all classes seen so far to ensure the model
    # retains performance across the entire knowledge base
    val_indices = [
        i
        for i, label in enumerate(data["y_val_tensor"].cpu())
        if label in ([0] + [cls for task in task_map[: task_id + 1] for cls in task])
    ]
    val_dataset = TensorDataset(
        data["X_val_tensor"][val_indices], data["y_val_tensor"][val_indices]
    )
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=args.batch_size, shuffle=False
    )

    current_task_indices = train_dataset.indices

    # execute strategy-specific training procedure for the current task
    strategy.train(
        train_loader,
        task_id,
        val_loader=val_loader,
        epochs=args.epochs,
        patience=args.patience,
    )

    # perform any strategy-specific operations after training on the current task
    strategy.after_task_training(
        train_dataset,
        data["X_train_tensor"][current_task_indices],
        data["y_train_tensor"][current_task_indices],
        task_map[task_id] + [0],
    )


def run_training_loop(
    strategy, model, criterion, task_map, class_weights, data, args, device
):
    """Run the CIL training loop."""
    num_tasks = len(task_map)
    accuracy_matrix = np.zeros((num_tasks, num_tasks))
    attack_accuracy_matrix = np.zeros((num_tasks, num_tasks))
    all_y_true_test = []
    all_y_pred_test = []

    # training loop over all tasks
    for task_id, task_classes in enumerate(task_map):
        train_one_task(
            strategy,
            model,
            criterion,
            task_id,
            task_classes,
            class_weights,
            data,
            args,
            device,
            task_map,
        )

        accuracy_matrix, attack_accuracy_matrix, y_true, y_pred = evaluate_after_task(
            model,
            strategy,
            task_id,
            task_map,
            data,
            accuracy_matrix,
            attack_accuracy_matrix,
        )

        if task_id == num_tasks - 1:
            all_y_true_test.extend(y_true)
            all_y_pred_test.extend(y_pred)

        if task_id < num_tasks - 1:
            num_new_classes = len(task_map[task_id + 1])
            model.increment_classifier(num_new_classes)
            strategy.after_task_model_update()
            print(
                f"Classifier expanded for {
                    num_new_classes
                } new classes. Strategy and Optimizer updated."
            )

    return {
        "accuracy_matrix": accuracy_matrix,
        "attack_accuracy_matrix": attack_accuracy_matrix,
        "all_y_true": all_y_true_test,
        "all_y_pred": all_y_pred_test,
    }
