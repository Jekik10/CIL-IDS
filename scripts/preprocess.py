import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import glob

def analyze_scaling_needs(df, threshold_max=10, threshold_std=5):
    scaling_candidates = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        col_data = df[col]

        if 'label' in col.lower() or 'class' in col.lower():
            continue

        max_val = col_data.max()
        std_val = col_data.std()

        if max_val > threshold_max or std_val > threshold_std:
            scaling_candidates.append(col)


    return scaling_candidates


def clean_dataset(df):
    # standardize column names
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace(" ", "_")
    df.columns = df.columns.str.replace("/", "_")
    df.columns = df.columns.str.lower()

    # remove fwd_header_length.1 col
    if 'fwd_header_length.1' in df.columns:
        df.drop(labels=['fwd_header_length.1'], axis=1, inplace=True)

    return df

def main():
    cicids_path = "data/CIC-IDS-2017"
    csv_paths = glob.glob(f"{cicids_path}/raw/*.csv")
    datasets = [pd.read_csv(path) for path in csv_paths]

    for i in range(len(datasets)):
        dataset = datasets[i]
        dataset.columns = dataset.columns.str.strip()
        dataset.columns = dataset.columns.str.replace(" ", "_")
        dataset.columns = dataset.columns.str.replace("/", "_")
        dataset.columns = dataset.columns.str.lower()
        datasets[i] = dataset

    df = pd.concat(datasets, axis=0, ignore_index=True)
    df = clean_dataset(df)

    # remove duplicate rows
    pre_dup_shape = df.shape
    df.drop_duplicates(inplace=True, keep=False, ignore_index=True)
    post_dup_shape = df.shape
    print(f"Removed {pre_dup_shape[0] - post_dup_shape[0]} duplicate rows.")

    # remove rows with missing values
    pre_na_shape = df.shape
    df.dropna(inplace=True, ignore_index=True)
    post_na_shape = df.shape
    print(f"Removed {pre_na_shape[0] - post_na_shape[0]} rows with missing values.")

    # remove rows with infinite values
    pre_inf_shape = df.shape
    df.replace([-np.inf, np.inf], np.nan, inplace=True)
    df.dropna(inplace=True, ignore_index=True)
    post_inf_shape = df.shape
    print(f"Removed {pre_inf_shape[0] - post_inf_shape[0]} rows with infinite values.")

    # remove columns with constant values
    pre_const_shape = df.shape
    constant_features = [column for column,
                         std in df.std(numeric_only=True).items() if std < 0.01]
    df.drop(labels=constant_features, axis=1, inplace=True)
    post_const_shape = df.shape
    print(f"Removed {pre_const_shape[1] - post_const_shape[1]} constant columns.")

    X = df.drop(columns=['label'])
    y = df['label']

    # analyze which columns need scaling
    cols_to_scale  = analyze_scaling_needs(X)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), cols_to_scale)
        ],
        remainder='passthrough'
    )

    X = preprocessor.fit_transform(X)

    # sort labels by frequency before encoding
    counts = y.value_counts()
    labels_sorted_by_freq = counts.index.tolist()

    if 'BENIGN' in labels_sorted_by_freq:
        labels_sorted_by_freq.remove('BENIGN')
    ordered_labels = ['BENIGN'] + labels_sorted_by_freq
    mapping = {label: i for i, label in enumerate(ordered_labels)}

    print("Label mapping:")
    for label in ordered_labels:
        cnt = counts.get(label, 0)
        print(f"  {mapping[label]}: {label.replace("�", "-")} [{cnt}]")

    y_encoded = y.map(mapping).astype(int)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(ordered_labels)

    joblib.dump(label_encoder, f"{cicids_path}/label_encoder.joblib")

    np.save(f"{cicids_path}/X_unscaled.npy", X)
    np.save(f"{cicids_path}/y_encoded.npy", y_encoded)


if __name__ == "__main__":
    main()
