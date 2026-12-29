from pathlib import Path

import numpy as np
import pandas as pd
import librosa

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\medin\Downloads\generated_balanced_mixed_final"
)

LABELS_FILE = DATASET_DIR / "labels.csv"

SAMPLE_RATE = 22050

N_MFCC = 20

INSTRUMENTS = [
    "violin",
    "viola",
    "cello",
    "double_bass"
]

PIECES = [
    "beethoven",
    "bruckner",
    "mahler",
    "mozart"
]


# ============================================================
# LOAD LABELS
# ============================================================

print("Loading labels...")

labels = pd.read_csv(
    LABELS_FILE
)

print(
    f"Found {len(labels)} recordings."
)

print()


# ============================================================
# EXTRACT MFCC FEATURES
# ============================================================

def extract_features(filename):

    filepath = DATASET_DIR / filename

    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Mean and standard deviation
    # across time
    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    mfcc_std = np.std(
        mfcc,
        axis=1
    )

    features = np.concatenate(
        [
            mfcc_mean,
            mfcc_std
        ]
    )

    return features


# ============================================================
# EXTRACT ALL FEATURES ONCE
# ============================================================

print("Extracting MFCC features...")
print()

X = []

for i, filename in enumerate(
    labels["filename"]
):

    if (i + 1) % 50 == 0:

        print(
            f"Processed "
            f"{i + 1}/{len(labels)}"
        )

    X.append(
        extract_features(filename)
    )


X = np.array(X)


print()
print(
    "Feature matrix shape:",
    X.shape
)

print()


# ============================================================
# TARGET LABELS
# ============================================================

Y = labels[
    INSTRUMENTS
].values


# ============================================================
# FUNCTION TO RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    test_piece
):

    print()
    print()
    print("============================================")
    print(
        f"TEST PIECE: {test_piece.upper()}"
    )
    print("============================================")


    # --------------------------------------------------------
    # CREATE TRAIN / TEST MASKS
    # --------------------------------------------------------

    test_mask = (
        labels["piece"]
        == test_piece
    )

    train_mask = (
        labels["piece"]
        != test_piece
    )


    X_train = X[train_mask]
    X_test = X[test_mask]

    Y_train = Y[train_mask]
    Y_test = Y[test_mask]


    print()
    print(
        f"Training samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples:  "
        f"{len(X_test)}"
    )


    # --------------------------------------------------------
    # STANDARDIZE FEATURES
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )


    # ========================================================
    # SVM
    # ========================================================

    print()
    print("--------------------------------------------")
    print("SVM")
    print("--------------------------------------------")


    svm_predictions = np.zeros_like(
        Y_test
    )


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        model = SVC(
            kernel="rbf",
            random_state=42
        )

        model.fit(
            X_train_scaled,
            Y_train[:, i]
        )

        svm_predictions[:, i] = (
            model.predict(
                X_test_scaled
            )
        )


    # --------------------------------------------------------
    # SVM METRICS
    # --------------------------------------------------------

    svm_f1 = []


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        score = f1_score(
            Y_test[:, i],
            svm_predictions[:, i],
            zero_division=0
        )

        svm_f1.append(score)


    svm_micro_f1 = f1_score(
        Y_test,
        svm_predictions,
        average="micro",
        zero_division=0
    )


    svm_exact = np.mean(
        np.all(
            svm_predictions == Y_test,
            axis=1
        )
    )


    print(
        f"Micro F1: "
        f"{svm_micro_f1:.3f}"
    )

    print(
        f"Exact combination accuracy: "
        f"{svm_exact:.3f}"
    )


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        print(
            f"{instrument:12s} "
            f"F1: {svm_f1[i]:.3f}"
        )


    # ========================================================
    # DECISION TREE
    # ========================================================

    print()
    print("--------------------------------------------")
    print("DECISION TREE")
    print("--------------------------------------------")


    tree_predictions = np.zeros_like(
        Y_test
    )


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        model = DecisionTreeClassifier(
            max_depth=10,
            random_state=42
        )

        model.fit(
            X_train,
            Y_train[:, i]
        )

        tree_predictions[:, i] = (
            model.predict(
                X_test
            )
        )


    # --------------------------------------------------------
    # TREE METRICS
    # --------------------------------------------------------

    tree_f1 = []


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        score = f1_score(
            Y_test[:, i],
            tree_predictions[:, i],
            zero_division=0
        )

        tree_f1.append(score)


    tree_micro_f1 = f1_score(
        Y_test,
        tree_predictions,
        average="micro",
        zero_division=0
    )


    tree_exact = np.mean(
        np.all(
            tree_predictions == Y_test,
            axis=1
        )
    )


    print(
        f"Micro F1: "
        f"{tree_micro_f1:.3f}"
    )

    print(
        f"Exact combination accuracy: "
        f"{tree_exact:.3f}"
    )


    for i, instrument in enumerate(
        INSTRUMENTS
    ):

        print(
            f"{instrument:12s} "
            f"F1: {tree_f1[i]:.3f}"
        )


    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return {

        "test_piece": test_piece,

        "svm_micro_f1":
            svm_micro_f1,

        "svm_exact":
            svm_exact,

        "tree_micro_f1":
            tree_micro_f1,

        "tree_exact":
            tree_exact
    }


# ============================================================
# RUN ALL FOUR EXPERIMENTS
# ============================================================

results = []


for test_piece in PIECES:

    result = run_experiment(
        test_piece
    )

    results.append(
        result
    )


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


print()
print()
print("============================================")
print("FINAL UNSEEN-PIECE RESULTS")
print("============================================")

print()

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# ============================================================
# AVERAGES
# ============================================================

print()
print("============================================")
print("AVERAGE PERFORMANCE")
print("============================================")


print()

print(
    f"SVM average micro F1: "
    f"{results_df['svm_micro_f1'].mean():.3f}"
)

print(
    f"SVM average exact accuracy: "
    f"{results_df['svm_exact'].mean():.3f}"
)

print()

print(
    f"Decision Tree average micro F1: "
    f"{results_df['tree_micro_f1'].mean():.3f}"
)

print(
    f"Decision Tree average exact accuracy: "
    f"{results_df['tree_exact'].mean():.3f}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_file = (
    DATASET_DIR
    / "unseen_piece_results.csv"
)

results_df.to_csv(
    results_file,
    index=False
)


print()
print(
    "Results saved to:"
)

print(
    results_file
)

print()
print("Experiment complete.")
