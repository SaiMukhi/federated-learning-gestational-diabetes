"""Prepare the gestational diabetes dataset for federated learning.

This script:
1. Loads the public PhysioNet CSV.
2. Cleans column names and gestational-age values.
3. Handles missing values.
4. Separates predictors from the GDM target.
5. Splits the data into a train and test set.
6. Scales features using statistics from the training set.
7. Splits the training data into three simulated clients.
8. Creates a class-distribution plot.

The client files are the locally held data used by the simulated clients.
In a real federated system, each hospital/device would perform preprocessing
locally instead of sending its raw data to a central preprocessing script.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "results"
RAW_FILE = DATA_DIR / "visceral_fat.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
NUM_CLIENTS = 3

# These are measurements available by the early-pregnancy assessment.
# We deliberately exclude delivery/outcome information to avoid target leakage.
FEATURE_COLUMNS = [
    "age",
    "ethnicity",
    "previous_diabetes",
    "mean_diastolic_bp",
    "mean_systolic_bp",
    "visceral_fat",
    "gestational_age_at_assessment",
    "pregnancies",
    "first_fasting_glucose",
    "pregestational_bmi",
]
TARGET_COLUMN = "gdm"


def parse_gestational_age(value: object) -> float:
    """Convert values such as '12,1' into a numeric value such as 12.1."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().replace(",", ".")
    return float(text)


def load_and_clean_data() -> pd.DataFrame:
    """Load the raw CSV and return a clean dataframe."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_FILE}. "
            "Download visceral_fat.csv from the PhysioNet source and place it there."
        )

    df = pd.read_csv(RAW_FILE)

    # Rename long source column names to beginner-friendly names.
    df = df.rename(
        columns={
            "age (years)": "age",
            "ethnicity": "ethnicity",
            "diabetes mellitus": "previous_diabetes",
            "mean diastolic bp (mmhg)": "mean_diastolic_bp",
            "mean systolic bp (mmhg)": "mean_systolic_bp",
            "central armellini fat (mm)": "visceral_fat",
            "current gestational age": "gestational_age_at_assessment",
            "pregnancies (number)": "pregnancies",
            "first fasting glucose (mg/dl)": "first_fasting_glucose",
            "bmi pregestational (kg/m)": "pregestational_bmi",
            "gestational dm": "gdm",
        }
    )

    # Convert the source's decimal-comma gestational-age format to numbers.
    df["gestational_age_at_assessment"] = df[
        "gestational_age_at_assessment"
    ].apply(parse_gestational_age)

    # Keep only predictors available for the prediction task and the target.
    # 'number' is an identifier; delivery variables are post-outcome information.
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # Convert every predictor to numeric where possible.
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Fill categorical/binary missing data with the mode.
    for column in ["ethnicity"]:
        if df[column].isna().any():
            df[column] = df[column].fillna(df[column].mode(dropna=True).iloc[0])

    # Fill numeric missing values with training-safe medians later.
    # Here we only ensure binary previous_diabetes has no missing values.
    if df["previous_diabetes"].isna().any():
        df["previous_diabetes"] = df["previous_diabetes"].fillna(
            df["previous_diabetes"].mode(dropna=True).iloc[0]
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Drop rows without a target; a supervised model cannot train on them.
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    return df


def split_and_scale(df: pd.DataFrame):
    """Create train/test sets and scale numeric features using train statistics."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Missing numeric values are imputed using the training medians.
    train_medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    # The dataset's ethnicity field is already binary (0/1), so no one-hot
    # encoding is required. Standardization makes the features comparable.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    train_scaled = pd.DataFrame(X_train_scaled, columns=FEATURE_COLUMNS)
    train_scaled[TARGET_COLUMN] = y_train.to_numpy()

    test_scaled = pd.DataFrame(X_test_scaled, columns=FEATURE_COLUMNS)
    test_scaled[TARGET_COLUMN] = y_test.to_numpy()

    return train_scaled, test_scaled, train_medians.to_dict()


def make_client_partitions(train_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split the training data deterministically while preserving class balance."""
    clients = [list() for _ in range(NUM_CLIENTS)]

    # Shuffle positive and negative rows independently, then distribute them
    # round-robin so every simulated client receives both classes.
    positive = train_df[train_df[TARGET_COLUMN] == 1].sample(
        frac=1, random_state=RANDOM_STATE
    )
    negative = train_df[train_df[TARGET_COLUMN] == 0].sample(
        frac=1, random_state=RANDOM_STATE
    )

    for index, (_, row) in enumerate(positive.iterrows()):
        clients[index % NUM_CLIENTS].append(row)

    for index, (_, row) in enumerate(negative.iterrows()):
        clients[index % NUM_CLIENTS].append(row)

    client_dfs = []
    for rows in clients:
        client_df = pd.DataFrame(rows).reset_index(drop=True)
        client_df = client_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        client_dfs.append(client_df)

    return client_dfs


def save_outputs(train_df: pd.DataFrame, test_df: pd.DataFrame, medians: dict) -> None:
    """Save the prepared data and metadata used by the Flower clients/server."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    clients = make_client_partitions(train_df)
    client_metadata = {}
    for client_id, client_df in enumerate(clients):
        path = PROCESSED_DIR / f"client_{client_id}.csv"
        client_df.to_csv(path, index=False)
        client_metadata[str(client_id)] = {
            "rows": int(len(client_df)),
            "class_counts": client_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        }

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "num_clients": NUM_CLIENTS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_class_counts": train_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        "test_class_counts": test_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        "training_medians_before_scaling": medians,
        "clients": client_metadata,
    }

    with open(PROCESSED_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def save_class_distribution_plot(df: pd.DataFrame) -> None:
    """Save the target class distribution chart."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 4))
    plot_data = df[TARGET_COLUMN].value_counts().sort_index().rename_axis(TARGET_COLUMN).reset_index(name='count')
    ax = sns.barplot(data=plot_data, x=TARGET_COLUMN, y='count', color='steelblue')
    ax.set_title("Gestational Diabetes Class Distribution")
    ax.set_xlabel("GDM class (0 = No, 1 = Yes)")
    ax.set_ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=160)
    plt.close()


def main() -> None:
    df = load_and_clean_data()
    train_df, test_df, medians = split_and_scale(df)
    save_outputs(train_df, test_df, medians)
    save_class_distribution_plot(df)

    print("Preprocessing completed successfully.")
    print(f"Total records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Test records: {len(test_df)}")
    print(f"Training class counts: {train_df[TARGET_COLUMN].value_counts().sort_index().to_dict()}")
    for client_id in range(NUM_CLIENTS):
        client_df = pd.read_csv(PROCESSED_DIR / f"client_{client_id}.csv")
        print(
            f"Client {client_id}: rows={len(client_df)}, "
            f"classes={client_df[TARGET_COLUMN].value_counts().sort_index().to_dict()}"
        )
    print(f"Prepared files: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
