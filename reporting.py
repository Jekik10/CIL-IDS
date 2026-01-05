import base64
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def generate_confusion_matrix_heatmap(y_true, y_pred, class_names):
    """
    Generates a confusion matrix heatmap, encodes it to base64, and returns the string.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Final Confusion Matrix")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_accuracy_plot(accuracy_matrix):
    """
    Generates a line plot of average accuracy over tasks.
    """
    num_tasks = accuracy_matrix.shape[0]
    avg_accs = [accuracy_matrix[i, : i + 1].mean() for i in range(num_tasks)]

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_tasks + 1), avg_accs, marker="o", linestyle="-")
    plt.xlabel("Task ID")
    plt.ylabel("Average Accuracy (%)")
    plt.title("Average Accuracy Over Time")
    plt.grid(True)
    plt.xticks(range(1, num_tasks + 1))

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_matrix_heatmap(matrix, title):
    """
    Generates a heatmap for a given matrix (e.g., accuracy matrix).
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="viridis")
    plt.xlabel("Task ID (Test)")
    plt.ylabel("Task ID (Train)")
    plt.title(title)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_classification_report_table(y_true, y_pred, class_names):
    """
    Generates a classification report as a Markdown table.
    """
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    # header
    table = "| Class | Precision | Recall | F1-Score | Support |\n"
    table += "|:---|:---:|:---:|:---:|:---:|\n"

    # rows
    for class_name, metrics in report.items():
        if isinstance(metrics, dict):
            if "support" in metrics:
                table += f"| {class_name} | {metrics['precision']:.2f} | {metrics['recall']:.2f} | {metrics['f1-score']:.2f} | {metrics['support']} |\n"

    return table


def generate_report(report_data, output_dir="."):
    """
    Generates a Markdown report from a dictionary of data.
    """
    report_path = os.path.join(output_dir, "report.md")

    with open(report_path, "w") as f:
        f.write("# CIL Experiment Report\n\n")
        f.write("## 1. Experiment Configuration\n\n")
        f.write("```json\n")
        f.write(json.dumps(report_data["config"], indent=4))
        f.write("\n```\n\n")

        f.write("## 2. Final Metrics\n\n")
        f.write(
            f"- **Average Accuracy:** {report_data['metrics']['average_accuracy']:.2f} %\n"
        )
        f.write(
            f"- **Average Forgetting:** {report_data['metrics']['average_forgetting']:.2f} %\n\n"
        )

        f.write("### Accuracy Matrix\n\n")
        f.write(
            "The accuracy matrix `A` has `A[i, j]` representing the accuracy on task `j` after training on task `i`.\n\n"
        )
        f.write("```\n")
        f.write(
            np.array2string(
                np.array(report_data["metrics"]["accuracy_matrix"]),
                precision=2,
                floatmode="fixed",
            )
        )
        f.write("\n```\n\n")

        f.write("### Classification Report\n\n")
        f.write(report_data["tables"]["classification_report"])
        f.write("\n")

        f.write("## 3. Visualizations\n\n")
        f.write("### Average Accuracy Over Time\n\n")
        f.write(
            f"![Average Accuracy Plot](data:image/png;base64,{report_data['plots']['average_accuracy']})\n\n"
        )

        if "accuracy_matrix_heatmap" in report_data["plots"]:
            f.write("### Accuracy Matrix Heatmap\n\n")
            f.write(
                f"![Accuracy Matrix Heatmap](data:image/png;base64,{report_data['plots']['accuracy_matrix_heatmap']})\n\n"
            )

        if "attack_accuracy_matrix_heatmap" in report_data["plots"]:
            f.write("### Attack-Only Accuracy Matrix Heatmap\n\n")
            f.write(
                f"![Attack Accuracy Matrix Heatmap](data:image/png;base64,{report_data['plots']['attack_accuracy_matrix_heatmap']})\n\n"
            )

        f.write("### Final Confusion Matrix\n\n")
        f.write(
            "This confusion matrix shows the final performance on the test set across all classes seen during training.\n\n"
        )
        f.write(
            f"![Confusion Matrix](data:image/png;base64,{report_data['plots']['confusion_matrix']})\n"
        )

    print(f"Report generated at: {report_path}")
