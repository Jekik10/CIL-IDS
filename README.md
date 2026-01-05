# An Adaptive IDS Based on CIL for Continuously Evolving Threats

> [!NOTE]
> This branch is configured for the **UNSW-NB15** dataset. A version of the project for the **CIC-IDS-2017** dataset can be found on the [CIC-IDS-2017 branch](https://github.com/Jekik10/CIL-IDS/tree/CIC-IDS-2017).

Artificial Intelligence-based Intrusion Detection Systems (IDS) represent the state-of-the-art for identifying cyber threats. However, their real-world efficacy is limited by an inherently static operational paradigm: models are trained offline on a dataset that captures the threat landscape at a specific moment in time and are then deployed into production.

This approach fails in a real-world context, which is by nature dynamic. The threat landscape is subject to constant evolution (concept drift) and, most importantly, the continuous emergence of new attack types (0-day threats). A static model cannot recognize these new threats and quickly becomes obsolete, requiring costly and time-consuming complete retraining cycles.

The objective of this project is to overcome the limitations of static IDS by designing and implementing an adaptive Intrusion Detection System based on Class-Incremental Learning (CIL). CIL, a scenario of Continual Learning (CL), allows a model to be sequentially updated from new data streams and, crucially, to increase the number of classes (attack types) it can identify over time. A central challenge in this scenario is catastrophic forgetting, the tendency of the model to drastically degrade performance on previously learned classes after being trained on new ones.

## Features

*   **Strategies:** Implementation of state-of-the-art strategies to mitigate catastrophic forgetting:
    *   **ER (Experience Replay):** Rehearsal of old samples.
    *   **iCaRL (Incremental Classifier and Representation Learning):** Prototype-based classification with knowledge distillation.
    *   **DER (Dark Experience Replay):** Distillation of logits (dark knowledge) combined with replay.
*   **Scenarios:** Configurable incremental scenarios for the UNSW-NB15 dataset:
    *   `7+7`: Two steps (half of the attacks introduced at each step).
    *   `2+3+4+5`: Incremental introduction of attacks (two then three then four).
    *   `1+1+1`: Granular scenario (one new attack at each step).
*   **Metrics:** Comprehensive evaluation including Accuracy, Forgetting, Recall, and F1-Score.
*   **Reporting:** Automatic generation of reports with Confusion Matrices and Performance Plots.

## Setup & Installation

### Installation
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install torch numpy scikit-learn matplotlib seaborn pandas
    ```
    *(Note: Make sure to install the appropriate version of PyTorch for your system from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### Data Preparation
1.  Download the dataset from [UNSW-NB15 official sharepoint](https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS) (both training and testing CSVs).
2.  Place the CSV files in `./data/UNSW-NB15/raw/`.
3.  Run `./scripts/preprocess.py` to preprocess the data.

## Usage

Run the `main.py` script to start an experiment.

### Basic Command
```bash
python3 main.py --strategy icarl --scenario 7+7
```

### Arguments

| Argument | Description | Default | Choices |
| :--- | :--- | :--- | :--- |
| `--strategy` | CIL Strategy to use | `er` | `er`, `icarl`, `der` |
| `--scenario` | Class split scenario | `7+7` | `7+7`, `2+3+4+5`, `1+1+1` |
| `--epochs` | Training epochs per task | `20` | Integer |
| `--batch-size` | Batch size | `64` | Integer |
| `--buffer-size` | Memory size for replay | `5000` | Integer |
| `--lr` | Initial learning rate | `0.001` | Float |
| `--new-task-lr`| Learning rate for new tasks | `0.005` | Float |
| `--distillation-lambda` | Weight for distillation loss | `1.0` | Float |

### Examples

**Run Dark Experience Replay (DER) on a granular 10-step scenario:**
```bash
python3 main.py --strategy der --scenario 1+1+1 --buffer-size 2000 --epochs 30
```

## Results & Reporting

After every run, a new folder is created in `experiments/` named with the strategy, scenario, and timestamp (e.g., `icarl_7+7_20260103_120000`).

Inside you will find:
*   `report.md`: A summary of the run including config, metrics tables, and embedded plots.
*   **Plots:** Accuracy matrices, Average Accuracy over time, Confusion Matrices.
