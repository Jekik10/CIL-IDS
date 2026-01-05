import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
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

    # remove id col
    if 'id' in df.columns:
        df.drop(labels=['id'], axis=1, inplace=True)

    # remove label col
    if 'label' in df.columns:
        df.drop(labels=['label'], axis=1, inplace=True)

    df['service'] = df['service'].replace('-', 'unknown')

    return df

def main():
    base_path = "data/UNSW-NB15"

    try:
        path_train = glob.glob(f"{base_path}/raw/UNSW_NB15_training-set.csv")[0]
        path_test = glob.glob(f"{base_path}/raw/UNSW_NB15_testing-set.csv")[0]
    except IndexError:
        print("Error: input file not found")
        return

    df_train = pd.read_csv(path_train)
    df_test = pd.read_csv(path_test)

    df_train = clean_dataset(df_train)
    df_test = clean_dataset(df_test)

    proto_encoder = OneHotEncoder(
        min_frequency=0.01, # group rare categories
        sparse_output=False,
        handle_unknown='ignore' # ignore unseen categories in test set
    )
    proto_encoder.fit(df_train[['proto']])

    proto_train_encoded = proto_encoder.transform(df_train[['proto']])
    proto_test_encoded = proto_encoder.transform(df_test[['proto']])
    proto_feature_names = [f"proto_{cat}" for cat in proto_encoder.get_feature_names_out(['proto'])]

    df_proto_train = pd.DataFrame(proto_train_encoded, columns=proto_feature_names, index=df_train.index)
    df_proto_test = pd.DataFrame(proto_test_encoded, columns=proto_feature_names, index=df_test.index)

    service_encoder = OneHotEncoder(
        min_frequency=0.01,
        sparse_output=False,
        handle_unknown='ignore'
    )
    service_encoder.fit(df_train[['service']])

    service_train_encoded = service_encoder.transform(df_train[['service']])
    service_test_encoded = service_encoder.transform(df_test[['service']])
    service_feature_names = [f"service_{cat}" for cat in service_encoder.get_feature_names_out(['service'])]

    df_service_train = pd.DataFrame(service_train_encoded, columns=service_feature_names, index=df_train.index)
    df_service_test = pd.DataFrame(service_test_encoded, columns=service_feature_names, index=df_test.index)

    state_encoder = OneHotEncoder(
        min_frequency=0.01,
        sparse_output=False,
        handle_unknown='ignore'
    )
    state_encoder.fit(df_train[['state']])

    state_train_encoded = state_encoder.transform(df_train[['state']])
    state_test_encoded = state_encoder.transform(df_test[['state']])
    state_feature_names = [f"state_{cat}" for cat in state_encoder.get_feature_names_out(['state'])]

    df_state_train = pd.DataFrame(state_train_encoded, columns=state_feature_names, index=df_train.index)
    df_state_test = pd.DataFrame(state_test_encoded, columns=state_feature_names, index=df_test.index)

    df_train = pd.concat([df_train.drop(columns=['proto', 'service', 'state']), df_proto_train, df_service_train, df_state_train], axis=1)
    df_test = pd.concat([df_test.drop(columns=['proto', 'service', 'state']), df_proto_test, df_service_test, df_state_test], axis=1)



    target_col = 'attack_cat'
    if target_col not in df_train.columns:
        print(f"Column '{target_col}' not found.")
        return

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    cols_to_scale  = analyze_scaling_needs(X_train)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), cols_to_scale)
        ],
        remainder='passthrough'
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    counts = y_train.value_counts()
    labels_sorted_by_freq = counts.index.tolist()

    if 'Normal' in labels_sorted_by_freq:
        labels_sorted_by_freq.remove('Normal')
    ordered_labels = ['Normal'] + labels_sorted_by_freq
    mapping = {label: i for i, label in enumerate(ordered_labels)}

    print("Label mapping:")
    for label in ordered_labels:
        cnt = counts.get(label, 0)
        print(f"  {mapping[label]}: {label} [{cnt}]")

    y_train_encoded = y_train.map(mapping).astype(int)

    y_test_encoded = y_test.map(mapping)
    if y_test_encoded.isnull().any():
        print("Attenzione: Trovate label nel Test non presenti nel Train! Assegno -1.")
        y_test_encoded = y_test_encoded.fillna(-1)
    y_test_encoded = y_test_encoded.astype(int)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(ordered_labels)
    joblib.dump(label_encoder, f"{base_path}/label_encoder.joblib")

    np.save(f"{base_path}/X_train.npy", X_train)
    np.save(f"{base_path}/y_train.npy", y_train_encoded)
    np.save(f"{base_path}/X_test.npy", X_test)
    np.save(f"{base_path}/y_test.npy", y_test_encoded)

if __name__ == "__main__":
    main()
