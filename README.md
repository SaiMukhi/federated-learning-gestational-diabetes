# Federated Learning for Gestational Diabetes Prediction Using Machine Learning

## Overview

This is a beginner-to-intermediate Python educational/research project that demonstrates how a machine-learning model can be trained with **Federated Learning (FL)** instead of pooling all client training records into one central dataset.

The project uses **Logistic Regression** because its coefficients are easy to understand and explain in a technical interview. Flower (`flwr`) is used to simulate three clients and perform **Federated Averaging (FedAvg)** across several communication rounds.

**Important:** This project is for learning and research only. It is **not a medical diagnostic tool** and must not be used to make clinical decisions.

## Problem statement

Gestational diabetes mellitus (GDM) is a pregnancy-related condition. Hospitals or healthcare organizations may have useful local datasets, but privacy and governance requirements can make it undesirable to centralize patient-level records.

This project demonstrates the basic FL idea:

1. Each client keeps its local training records.
2. The Flower server sends the current model parameters to the clients.
3. Each client trains Logistic Regression locally.
4. Clients send back model parameters/updates and sample counts, not raw rows.
5. The server aggregates the client parameters with FedAvg.
6. The resulting global model is sent back for the next round.
7. The final global model is evaluated on a held-out test set.

## Objective

Build an understandable end-to-end pipeline:

`Dataset -> Cleaning -> Missing values -> EDA -> Feature/target split -> Encoding -> Scaling -> Train/test split -> Client partitions -> Local training -> FedAvg -> Global model -> Evaluation`

## Dataset and source

The project uses the public **PhysioNet “Visceral adipose tissue measurements during pregnancy” dataset, version 1.0.0**.

Source:
https://physionet.org/content/maternal-visceral-adipose/1.0.0/

Direct CSV:
https://physionet.org/files/maternal-visceral-adipose/1.0.0/visceral_fat.csv

DOI:
https://doi.org/10.13026/p729-7p53

The PhysioNet page describes the study as a cohort of pregnant women assessed by 20 weeks and followed until delivery. The released CSV contains 133 final records. The dataset page documents missing values and identifies the GDM outcome. The source page also states that the released files are under the Open Data Commons Attribution License v1.0.

**Why this dataset?** It is a direct GDM prediction dataset, public/open access, small enough for a fresher-friendly project, contains missing values for preprocessing practice, and has meaningful early-pregnancy predictors.

### Features used

The model uses:

- `age`
- `ethnicity`
- `previous_diabetes`
- `mean_diastolic_bp`
- `mean_systolic_bp`
- `visceral_fat`
- `gestational_age_at_assessment`
- `pregnancies`
- `first_fasting_glucose`
- `pregestational_bmi`

Target:

- `gdm` — 0 = no gestational diabetes, 1 = gestational diabetes

### Leakage prevention

The raw dataset also contains delivery/outcome columns. These are deliberately **not used** as predictors:

- gestational age at birth
- type of delivery
- child birth weight
- the GDM target itself

Using post-outcome information would make the model look better than it really is and would not represent a prediction task at early pregnancy.

## Technologies

- Python 3.11 or 3.12
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- Flower (`flwr`)
- Jupyter Notebook

The project pins Flower to `1.32.1` because that is a current released version at the time this project was prepared. The simple gRPC `start_server` API used here is documented by Flower but is marked deprecated in favor of the newer SuperLink architecture. It is intentionally used here because it makes the beginner project easy to understand and run as separate server/client processes.

## Project architecture

```text
federated-learning-gestational-diabetes/
|
├── README.md
├── requirements.txt
├── .gitignore
|
├── data/
│   ├── README.md
│   └── visceral_fat.csv              # local download; ignored by Git
|
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── model.py
│   ├── client.py
│   ├── server.py
│   └── evaluate.py
|
├── notebooks/
│   └── data_analysis.ipynb
|
└── results/
    └── generated after execution
```

Generated files under `data/processed/` contain scaled client partitions and are ignored by Git.

## Federated Learning explanation

### What is shared?

The Flower server shares model parameters such as:

- Logistic Regression coefficients
- Logistic Regression intercept

The clients do **not** send the CSV rows to the server.

### FedAvg formula

For client model parameters `w_i` and client sample counts `n_i`, the classical FedAvg update is:

```text
w_global = sum(n_i * w_i) / sum(n_i)
```

This means larger clients contribute proportionally more to the next global model.

### One communication round

```text
                    Global model
                         |
               +---------+---------+
               |         |         |
             Client 0  Client 1  Client 2
               |         |         |
            local ML  local ML  local ML
               |         |         |
               +---------+---------+
                         |
                 FedAvg aggregation
                         |
                    New global model
```

The project runs 5 rounds by default.

## Machine-learning methodology

### 1. Data loading

`preprocess.py` reads `data/visceral_fat.csv`.

### 2. Data cleaning

Long source column names are renamed to beginner-friendly names. The gestational-age value stored with a comma decimal separator is converted to a float.

### 3. Missing values

- Binary/category missing values are filled with the training-data mode.
- Numeric missing values are filled with training-set medians.
- The target is never imputed; rows without a target are unusable for supervised learning.

### 4. Encoding

The source `ethnicity` variable is already binary (`0`/`1`), so one-hot encoding is not needed for this dataset.

### 5. Scaling

`StandardScaler` is fitted on the training portion and applied to the test portion. This is important for Logistic Regression because features can have very different numeric ranges.

### 6. Train/test split

A stratified 80/20 split is used so the minority GDM class is represented in both train and test partitions.

### 7. Client partitioning

The training data is distributed to **3 deterministic simulated clients**. Positive and negative examples are distributed separately in a round-robin manner to keep both classes present on all three clients.

### 8. Local training

Each client trains `LogisticRegression(class_weight="balanced")` on only its own local data.

### 9. Federated aggregation

Flower's `FedAvg` strategy combines client model parameters after each round.

### 10. Final evaluation

`evaluate.py` loads the final global Logistic Regression coefficients and evaluates them against `data/processed/test.csv`.

## Installation

### Windows PowerShell

```powershell
cd federated-learning-gestational-diabetes
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows CMD

```cmd
cd federated-learning-gestational-diabetes
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux/macOS

```bash
cd federated-learning-gestational-diabetes
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to get the dataset

Download:

`https://physionet.org/files/maternal-visceral-adipose/1.0.0/visceral_fat.csv`

Place it here:

```text
data/visceral_fat.csv
```

### Linux/macOS download command

```bash
curl -L "https://physionet.org/files/maternal-visceral-adipose/1.0.0/visceral_fat.csv" -o data/visceral_fat.csv
```

### Windows PowerShell download command

```powershell
Invoke-WebRequest "https://physionet.org/files/maternal-visceral-adipose/1.0.0/visceral_fat.csv" -OutFile "data/visceral_fat.csv"
```

## How to run

### Step 1: preprocess the dataset

Run from the project root:

```bash
python src/preprocess.py
```

This creates:

```text
data/processed/train.csv
data/processed/test.csv
data/processed/client_0.csv
data/processed/client_1.csv
data/processed/client_2.csv
data/processed/metadata.json
results/class_distribution.png
```

### Step 2: start the federated server

Open **Terminal 1**:

```bash
python src/server.py
```

The server waits for all 3 clients.

### Step 3: start client 0

Open **Terminal 2**:

```bash
python src/client.py --client-id 0
```

### Step 4: start client 1

Open **Terminal 3**:

```bash
python src/client.py --client-id 1
```

### Step 5: start client 2

Open **Terminal 4**:

```bash
python src/client.py --client-id 2
```

Once all three clients connect, the server runs 5 federated communication rounds.

### Step 6: evaluate the final global model

After the server finishes:

```bash
python src/evaluate.py
```

## Expected output format

Do not copy exact metric values into a report before actually running the project. The values below are only the **format** of the output.

Preprocessing:

```text
Preprocessing completed successfully.
Total records: ...
Training records: ...
Test records: ...
Training class counts: {...}
Client 0: rows=..., classes={...}
Client 1: rows=..., classes={...}
Client 2: rows=..., classes={...}
Prepared files: .../data/processed
```

Client training:

```text
Client 0 | local rows=... | accuracy=.... | loss=....
Client 1 | local rows=... | accuracy=.... | loss=....
Client 2 | local rows=... | accuracy=.... | loss=....
```

Server:

```text
Starting Flower FedAvg server...
Clients required: 3
Federated rounds: 5
Waiting for all clients to connect...
Saved global model after round 1.
Saved global model after round 2.
Saved global model after round 3.
Saved global model after round 4.
Saved global model after round 5.
Federated training finished.
```

Final evaluation:

```text
Final Global Model Evaluation
===================================
Accuracy  : 0.xxxx
Precision : 0.xxxx
Recall    : 0.xxxx
F1 Score  : 0.xxxx

Classification report:
...
Confusion matrix:
[[... ...]
 [... ...]]
```

## Results

The program calculates the actual results at runtime. It creates:

```text
results/
├── class_distribution.png
├── confusion_matrix.png
├── final_metrics.png
├── federated_performance.png
├── confusion_matrix.csv
├── federated_history.csv
├── federated_history.json
├── final_metrics.json
└── global_model.npz
```

These files are ignored by Git so you can choose which final plots/results to commit later.

## Notebook

`notebooks/data_analysis.ipynb` reproduces the basic exploratory analysis with pandas, matplotlib and seaborn.

Start Jupyter with:

```bash
jupyter notebook
```

Then open:

`notebooks/data_analysis.ipynb`

## Limitations

1. The dataset is small (133 final records), so results can vary substantially with the train/test split.
2. The data comes from a specific clinical cohort and is not representative of all populations.
3. This is a simulated federated setup: the preprocessing script initially prepares all partitions centrally. In a real deployment, every site would preprocess locally.
4. The project protects raw records during the Flower training exchange, but it does not implement formal differential privacy, secure aggregation, encryption-at-rest, or cryptographic protections.
5. The final global model is evaluated on a centralized held-out test set for educational convenience.
6. Logistic Regression is intentionally simple and may not capture complex relationships.
7. Class balancing is used because the GDM class is much smaller than the non-GDM class.
8. The output should never be interpreted as clinical advice or a medical diagnosis.

## Future improvements

- Use a real multi-site federated deployment with independent local preprocessing.
- Add secure aggregation.
- Add differential privacy.
- Compare Logistic Regression with tree-based models.
- Add cross-validation and confidence intervals.
- Evaluate AUROC and PR-AUC.
- Test non-IID client distributions.
- Add model/version tracking.
- Move to Flower's current SuperLink/SuperNode architecture for production-style experiments.
- Perform external validation on another GDM cohort.

## Likely TCS interview questions

### Python / pandas

1. Why did you use pandas in this project?
2. How did you identify and handle missing values?
3. Why did you convert gestational age from `12,1` to `12.1`?
4. Why did you rename the dataset columns?
5. What is the difference between `loc` and `iloc`?

### Machine learning

6. Why is Logistic Regression suitable for this project?
7. What does `class_weight="balanced"` do?
8. Why do we split into train and test data?
9. Why is the split stratified?
10. Why is feature scaling important here?
11. What is target leakage? Give one example from this dataset.
12. Explain precision, recall and F1-score.
13. What does the confusion matrix tell us?
14. What happens if the model predicts every record as class 0?
15. Why should we not invent the final accuracy before running the program?

### Federated Learning

16. What problem does Federated Learning solve?
17. Why is raw data not sent to the Flower server in this project?
18. What is a client in this implementation?
19. What is a federated communication round?
20. Explain FedAvg with the formula used in the README.
21. Why are client sample counts used by FedAvg?
22. What is the difference between centralized ML and federated ML?
23. What is a non-IID client distribution?
24. Does Federated Learning automatically guarantee privacy?
25. What additional privacy technologies could be added?

### Flower / implementation

26. What is `NumPyClient`?
27. What does `fit()` return to Flower?
28. Why do clients send model parameters instead of CSV rows?
29. What does the server strategy do?
30. Why do we save the global coefficients after each round?
31. How would you increase the number of clients from 3 to 5?
32. How would you change the number of federated rounds?
33. How would you deploy this across real hospitals?
34. Why is the old `start_server()` API used here instead of the newer Flower architecture?
35. What would you change before calling this production-ready?

## Interview answer: explain the whole project in 60 seconds

> “I built a Python-based educational Federated Learning system for gestational diabetes prediction. I used a public de-identified PhysioNet pregnancy dataset, cleaned missing values, converted gestational-age values, removed post-delivery leakage, scaled the predictors, and split the data into training and test sets. The training set is divided into three simulated clients. Each client trains an explainable Logistic Regression model locally and sends only model parameters and sample counts to the Flower server. The server uses FedAvg to create a new global model for five rounds. Finally, I evaluate the global model on a held-out test set using accuracy, precision, recall, F1-score and a confusion matrix. The project is educational and not a medical diagnostic system.”

## Responsible-use note

This repository is intended for education, software engineering practice, and research experimentation. It must not be used to diagnose, treat, triage, or make decisions about real patients.
