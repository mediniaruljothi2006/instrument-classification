from pathlib import Path
import pandas as pd


DATASET_DIR = Path(
    r"C:\Users\medin\Downloads\generated_balanced_mixed_final"
)

LABELS_FILE = DATASET_DIR / "labels.csv"


print("Checking dataset...")
print()


# Check labels
if not LABELS_FILE.exists():

    raise RuntimeError(
        f"Could not find:\n{LABELS_FILE}"
    )


labels = pd.read_csv(
    LABELS_FILE
)


print("Number of mixtures:")
print(len(labels))
print()


print("Columns:")
print(list(labels.columns))
print()


print("Instrument counts:")
print("--------------------------------")

for instrument in [
    "violin",
    "viola",
    "cello",
    "double_bass"
]:

    print(
        f"{instrument:12s}: "
        f"{labels[instrument].sum()}"
    )


print()
print("Piece distribution:")
print("--------------------------------")

print(
    labels["piece"].value_counts()
)


print()
print("First five labels:")
print("--------------------------------")

print(
    labels.head()
)


print()
print("Checking audio files...")
print("--------------------------------")

missing = 0

for filename in labels["filename"]:

    audio_file = DATASET_DIR / filename

    if not audio_file.exists():

        missing += 1


print(
    f"Audio files found: "
    f"{len(labels) - missing}"
)

print(
    f"Audio files missing: "
    f"{missing}"
)


print()
print("Dataset check complete.")
