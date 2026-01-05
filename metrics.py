import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import torch
import copy
from reporting import generate_confusion_matrix_heatmap, generate_accuracy_plot, generate_matrix_heatmap, generate_classification_report_table, generate_report


def calculate_accuracy(model, dataloader, device):
    """
    Calculates the accuracy of a model on a given dataloader.
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total * 100


def backward_transfer(R):
    """
    Calculates the Backward Transfer (BWT).
    R is the accuracy matrix of shape (T, T) where T is the number of tasks.
    R[i, j] is the accuracy on task j after training on task i.
    """
    T = R.shape[0]
    if T <= 1:
        return 0

    bwt = 0
    for i in range(T - 1):
        bwt += R[T - 1, i] - R[i, i]

    return bwt / (T - 1)


def forward_transfer(R, b):
    """
    Calculates the Forward Transfer (FWT).
    R is the accuracy matrix of shape (T, T) where T is the number of tasks.
    R[i, j] is the accuracy on task j after training on task i.
    b is a vector of accuracies for each task with a random initialization.
    """
    T = R.shape[0]
    if T <= 1:
        return 0

    fwt = 0
    for i in range(1, T):
        fwt += R[i - 1, i] - b[i]

    return fwt / (T - 1)


def calculate_baseline_accuracy(model, task_map, X_test_tensor, y_test_tensor, args, device):
    """Calculates the baseline 'random' accuracy for each task for FWT."""
    num_tasks = len(task_map)
    b_accuracies = np.zeros(num_tasks)
    random_model = copy.deepcopy(model)
    for task_id in range(num_tasks):
        classes_in_task = [0] + task_map[task_id]
        test_indices = [i for i, label in enumerate(
            y_test_tensor.cpu()) if label in classes_in_task]

        X_test_task = X_test_tensor[test_indices]
        y_test_task = y_test_tensor[test_indices]

        task_test_dataset = TensorDataset(X_test_task, y_test_task)
        task_test_loader = DataLoader(
            dataset=task_test_dataset, batch_size=args.batch_size, shuffle=False)

        b_accuracies[task_id] = calculate_accuracy(
            random_model, task_test_loader, device)
    return b_accuracies


def calculate_and_print_metrics(accuracy_matrix, attack_accuracy_matrix, b_accuracies, num_tasks):
    """Calculates and prints the summary CIL metrics."""
    print("\n--- Final CIL Metrics ---")

    average_accuracy = np.mean(
        [accuracy_matrix[num_tasks-1, k] for k in range(num_tasks)])
    print(f"Average Accuracy: {average_accuracy:.2f} %")

    bwt = backward_transfer(accuracy_matrix)
    fwt = forward_transfer(accuracy_matrix, b_accuracies)
    print(f"Backward Transfer: {bwt:.2f} %")
    print(f"Forward Transfer: {fwt:.2f} %")

    forgetting_per_task = []
    for k in range(num_tasks):
        max_accuracy_on_k = np.max(accuracy_matrix[:, k])
        final_accuracy_on_k = accuracy_matrix[num_tasks-1, k]
        forgetting_per_task.append(max_accuracy_on_k - final_accuracy_on_k)
    average_forgetting = np.mean(forgetting_per_task)
    print(f"Average Forgetting: {average_forgetting:.2f} %")

    attack_forgetting_per_task = []
    for k in range(num_tasks):
        if not np.isnan(attack_accuracy_matrix[:, k]).all():
            max_attack_accuracy_on_k = np.nanmax(attack_accuracy_matrix[:, k])
            final_attack_accuracy_on_k = attack_accuracy_matrix[num_tasks-1, k]
            attack_forgetting_per_task.append(
                max_attack_accuracy_on_k - final_attack_accuracy_on_k)

    average_attack_forgetting = np.nanmean(attack_forgetting_per_task)
    print(f"Average Attack Forgetting: {average_attack_forgetting:.2f} %")

    print("\nAccuracy Matrix:")
    print(accuracy_matrix)
    print("\nAttack Accuracy Matrix:")
    print(attack_accuracy_matrix)

    return {
        'average_accuracy': average_accuracy,
        'average_forgetting': average_forgetting,
        'bwt': bwt,
        'fwt': fwt,
        'average_attack_forgetting': average_attack_forgetting
    }


def generate_full_report(report_data, metrics, results, class_names, output_dir):
    """Generates the final HTML report with plots and tables."""
    report_data['metrics'] = metrics
    report_data['metrics']['accuracy_matrix'] = results['accuracy_matrix'].tolist()
    report_data['metrics']['attack_accuracy_matrix'] = results['attack_accuracy_matrix'].tolist()

    report_data['plots']['confusion_matrix'] = generate_confusion_matrix_heatmap(
        results['all_y_true'], results['all_y_pred'], class_names)
    report_data['plots']['average_accuracy'] = generate_accuracy_plot(
        results['accuracy_matrix'])
    report_data['plots']['accuracy_matrix_heatmap'] = generate_matrix_heatmap(
        results['accuracy_matrix'], 'Overall Accuracy Matrix')
    report_data['plots']['attack_accuracy_matrix_heatmap'] = generate_matrix_heatmap(
        results['attack_accuracy_matrix'], 'Attack-Only Accuracy Matrix')

    report_data['tables'] = {
        'classification_report': generate_classification_report_table(results['all_y_true'], results['all_y_pred'], class_names)
    }

    generate_report(report_data, output_dir)
