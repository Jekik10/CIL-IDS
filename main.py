import argparse
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import os
import datetime

from model import CILModel
from strategies.icarl import iCaRL
from strategies.der import DER
from strategies.er import ER
from training import run_training_loop
from metrics import calculate_baseline_accuracy, calculate_and_print_metrics, generate_full_report

RANDOM_SEED = 42

def get_strategy(strategy_name, model, criterion, **strategy_kwargs):
    if strategy_name == 'er':
        return ER(model=model, criterion=criterion, **strategy_kwargs)
    elif strategy_name == 'icarl':
        return iCaRL(model=model, criterion=criterion, **strategy_kwargs)
    elif strategy_name == 'der':
        return DER(model=model, criterion=criterion, **strategy_kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


def setup_experiment(args):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{args.strategy}_{args.scenario}_{timestamp}"
    output_dir = os.path.join("experiments", experiment_name)
    os.makedirs(output_dir, exist_ok=True)

    report_data = {
        "config": vars(args),
        "metrics": {},
        "plots": {}
    }
    report_data['config']['output_dir'] = output_dir
    return output_dir, report_data


def prepare_data(device, scenario_name):
    dataset = 'CIC-IDS-2017'
    try:
        X = np.load(f"data/{dataset}/X_unscaled.npy")
        y = np.load(f"data/{dataset}/y_encoded.npy")
    except FileNotFoundError:
        print("Processed data not found. Please run the previous scripts first.")
        return None

    unique_labels = np.unique(y)
    class_names = [f'Class {i}' for i in unique_labels]
    num_attack_classes = len(unique_labels) - 1
    attack_classes = list(range(1, num_attack_classes + 1))

    scenarios = {
        "7+7": [attack_classes[:7], attack_classes[7:14]],
        "2+3+4+5": [attack_classes[:2], attack_classes[2:5],
                    attack_classes[5:9], attack_classes[9:14]],
        "1+1+1": [[c] for c in attack_classes[:14]]
    }
    task_map = scenarios[scenario_name]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=RANDOM_SEED, stratify=y_train_val
    )

    data_tensors = {
        "X_train_tensor": torch.from_numpy(X_train).float().to(device),
        "y_train_tensor": torch.from_numpy(y_train).long().to(device),
        "X_val_tensor": torch.from_numpy(X_val).float().to(device),
        "y_val_tensor": torch.from_numpy(y_val).long().to(device),
        "X_test_tensor": torch.from_numpy(X_test).float().to(device),
        "y_test_tensor": torch.from_numpy(y_test).long().to(device),
    }

    class_weights = compute_class_weight(
        'balanced', classes=np.unique(y_train), y=y_train)

    return data_tensors, task_map, class_names, class_weights

def main(args):
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


    output_dir, report_data = setup_experiment(args)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data, task_map, class_names, class_weights = prepare_data(device, args.scenario)
    if data is None:
        return

    input_size = data['X_train_tensor'].shape[1]
    initial_classes = [0] + task_map[0]
    model = CILModel(input_size, len(initial_classes)).to(device)

    criterion = nn.CrossEntropyLoss().to(device)

    num_tasks = len(task_map)

    b_accuracies = calculate_baseline_accuracy(
        model, task_map, data['X_test_tensor'], data['y_test_tensor'], args, device)

    strategy_kwargs = {
        'buffer_size': args.buffer_size,
        'device': device,
        'batch_size': args.batch_size,
        'distillation_lambda': args.distillation_lambda,
        'lr': args.lr,
        'new_task_lr': args.new_task_lr
    }
    strategy = get_strategy(args.strategy, model, criterion, **strategy_kwargs)

    results = run_training_loop(
        strategy, model, criterion, task_map, class_weights, data, args, device)

    final_metrics = calculate_and_print_metrics(
        results['accuracy_matrix'], results['attack_accuracy_matrix'], b_accuracies, num_tasks)

    generate_full_report(report_data, final_metrics,
                         results, class_names, output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CIL for IDS')
    parser.add_argument('--strategy', type=str, default='er', choices=['er', 'icarl', 'der'],
                        help='CIL strategy to use (e.g., er, icarl, der)')
    parser.add_argument('--scenario', type=str, default='7+7', choices=['7+7', '2+3+4+5', '1+1+1'],
                        help='CIL scenario to use (e.g., 7+7, 2+3+4+5, 1+1+1)')
    parser.add_argument('--buffer-size', type=int, default=5000,
                        help='Buffer size for replay strategies')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs for training')
    parser.add_argument('--patience', type=int, default=5,
                        help='Patience for early stopping')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size for training')
    parser.add_argument('--distillation-lambda', type=float,
                        default=1.0, help='Weight for the distillation loss')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--new-task-lr', type=float,
                        default=0.005, help='Learning rate for new tasks')
    args = parser.parse_args()
    main(args)
