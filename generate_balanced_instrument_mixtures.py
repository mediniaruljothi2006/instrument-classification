from pathlib import Path
import random

import numpy as np
import soundfile as sf
import librosa
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\medin\Downloads\PHENICX-Anechoic_1\PHENICX-Anechoic\audio"
)


OUTPUT_DIR = Path(
    r"C:\Users\medin\Downloads\generated_balanced_mixed_final"
)


# 15 combinations x 50 = 750 mixtures
EXAMPLES_PER_COMBINATION = 50

SAMPLE_RATE = 22050
DURATION = 5  # seconds

# ------------------------------------------------------------
# DATASET MIX
# ------------------------------------------------------------

# 70% of examples will deliberately avoid mostly-silent
# excerpts.
#
# 30% will use completely random excerpts, allowing natural
# rests and silence.

ACTIVE_PROBABILITY = 0.70

# Minimum RMS energy for an "active" excerpt
SILENCE_THRESHOLD = 0.01

# Maximum attempts to find an active excerpt
MAX_ATTEMPTS = 20

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# INSTRUMENTS
# ============================================================

INSTRUMENTS = [
    "violin",
    "viola",
    "cello",
    "double_bass"
]

INSTRUMENT_KEYWORDS = {
    "violin": ["violin"],
    "viola": ["viola"],
    "cello": ["cello"],
    "double_bass": [
        "doublebass",
        "double_bass",
        "double-bass"
    ]
}


# ============================================================
# FIND SOURCE FILES
# ============================================================

print("Searching dataset...")
print()

piece_files = {}


for piece_dir in DATASET_DIR.rglob("*"):

    if not piece_dir.is_dir():
        continue

    audio_files = []

    for file in piece_dir.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in [
            ".wav",
            ".flac",
            ".mp3"
        ]:
            continue

        audio_files.append(file)


    if not audio_files:
        continue


    # Find the musical piece
    parts = [
        part.lower()
        for part in piece_dir.parts
    ]

    piece_name = None

    for possible_piece in [
        "beethoven",
        "mahler",
        "bruckner",
        "mozart"
    ]:

        if possible_piece in parts:
            piece_name = possible_piece
            break


    if piece_name is None:
        continue


    if piece_name not in piece_files:

        piece_files[piece_name] = {
            instrument: []
            for instrument in INSTRUMENTS
        }


    # Identify instrument from filename
    for file in audio_files:

        filename = file.name.lower()

        for instrument, keywords in INSTRUMENT_KEYWORDS.items():

            if any(
                keyword in filename
                for keyword in keywords
            ):

                piece_files[piece_name][instrument].append(file)

                break


# ============================================================
# DISPLAY FILES FOUND
# ============================================================

print("Files found:")
print("--------------------------------")

for piece, instruments in piece_files.items():

    print(f"\n{piece.upper()}")

    for instrument, files in instruments.items():

        print(
            f"  {instrument:12s}: "
            f"{len(files)} files"
        )

print()


# ============================================================
# CHECK THAT INSTRUMENTS EXIST
# ============================================================

for instrument in INSTRUMENTS:

    total = sum(
        len(piece_files[piece][instrument])
        for piece in piece_files
    )

    if total == 0:

        raise RuntimeError(
            f"No files found for {instrument}."
        )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# ALL 15 POSSIBLE COMBINATIONS
# ============================================================

combinations = [

    # Single instruments
    ("violin",),
    ("viola",),
    ("cello",),
    ("double_bass",),

    # Duos
    ("violin", "viola"),
    ("violin", "cello"),
    ("violin", "double_bass"),
    ("viola", "cello"),
    ("viola", "double_bass"),
    ("cello", "double_bass"),

    # Trios
    ("violin", "viola", "cello"),
    ("violin", "viola", "double_bass"),
    ("violin", "cello", "double_bass"),
    ("viola", "cello", "double_bass"),

    # Quartet
    ("violin", "viola", "cello", "double_bass")
]


print(
    f"Number of combinations: "
    f"{len(combinations)}"
)

print()

for i, combination in enumerate(
    combinations,
    start=1
):

    print(
        f"{i:2d}. "
        + " + ".join(combination)
    )

print()


# ============================================================
# CHECK AUDIO ENERGY
# ============================================================

def has_enough_sound(audio):

    rms = np.sqrt(
        np.mean(
            audio ** 2
        )
    )

    return rms >= SILENCE_THRESHOLD


# ============================================================
# LOAD RANDOM EXCERPT
# ============================================================

def load_random_excerpt(filename):

    audio, sr = librosa.load(
        filename,
        sr=SAMPLE_RATE,
        mono=True
    )

    required_samples = int(
        DURATION * SAMPLE_RATE
    )


    # If recording is too short, pad it
    if len(audio) < required_samples:

        audio = np.pad(
            audio,
            (
                0,
                required_samples - len(audio)
            )
        )

        return audio


    max_start = (
        len(audio)
        - required_samples
    )

    start = random.randint(
        0,
        max_start
    )

    return audio[
        start:start + required_samples
    ]


# ============================================================
# LOAD ACTIVE EXCERPT
# ============================================================

def load_active_excerpt(filename):

    audio, sr = librosa.load(
        filename,
        sr=SAMPLE_RATE,
        mono=True
    )

    required_samples = int(
        DURATION * SAMPLE_RATE
    )


    # If recording is too short
    if len(audio) < required_samples:

        audio = np.pad(
            audio,
            (
                0,
                required_samples - len(audio)
            )
        )

        if has_enough_sound(audio):

            return audio

        return None


    max_start = (
        len(audio)
        - required_samples
    )


    # Try several random positions
    for attempt in range(
        MAX_ATTEMPTS
    ):

        start = random.randint(
            0,
            max_start
        )

        excerpt = audio[
            start:start + required_samples
        ]


        if has_enough_sound(excerpt):

            return excerpt


    return None


# ============================================================
# LOAD EXCERPT
# ============================================================

def load_excerpt(filename):

    # --------------------------------------------------------
    # 70% ACTIVE
    # --------------------------------------------------------

    if random.random() < ACTIVE_PROBABILITY:

        excerpt = load_active_excerpt(
            filename
        )

        # If an active excerpt could not be found,
        # fall back to a random excerpt.
        if excerpt is not None:

            return excerpt


    # --------------------------------------------------------
    # 30% NATURAL / RANDOM
    # --------------------------------------------------------

    return load_random_excerpt(
        filename
    )


# ============================================================
# NORMALIZE AUDIO
# ============================================================

def normalize(audio):

    peak = np.max(
        np.abs(audio)
    )

    if peak > 0:

        audio = audio / peak

    return audio


# ============================================================
# GENERATE DATASET
# ============================================================

labels = []

mixture_number = 0


print("Generating balanced dataset...")
print()

print(
    "70% active excerpts / "
    "30% natural random excerpts"
)

print()


for combination_number, combination in enumerate(
    combinations,
    start=1
):

    print(
        f"Combination {combination_number}/15: "
        f"{' + '.join(combination)}"
    )


    for example in range(
        EXAMPLES_PER_COMBINATION
    ):

        mixture_number += 1


        # ----------------------------------------------------
        # FIND PIECES CONTAINING ALL REQUIRED INSTRUMENTS
        # ----------------------------------------------------

        valid_pieces = []

        for piece in piece_files:

            contains_all = all(
                len(
                    piece_files[piece][instrument]
                ) > 0
                for instrument in combination
            )

            if contains_all:

                valid_pieces.append(piece)


        if not valid_pieces:

            raise RuntimeError(
                "No piece contains all instruments "
                f"needed for {combination}"
            )


        # ----------------------------------------------------
        # CHOOSE MUSICAL PIECE
        # ----------------------------------------------------

        piece = random.choice(
            valid_pieces
        )


        # ----------------------------------------------------
        # CREATE EMPTY MIXTURE
        # ----------------------------------------------------

        mixture = np.zeros(
            int(
                DURATION * SAMPLE_RATE
            ),
            dtype=np.float32
        )


        # ----------------------------------------------------
        # ADD INSTRUMENTS
        # ----------------------------------------------------

        for instrument in combination:

            available_files = (
                piece_files[piece][instrument]
            )


            source_file = random.choice(
                available_files
            )


            audio = load_excerpt(
                source_file
            )


            # Random volume between -6 and 0 dB
            gain_db = random.uniform(
                -6,
                0
            )

            gain = 10 ** (
                gain_db / 20
            )

            audio *= gain

            mixture += audio


        # ----------------------------------------------------
        # NORMALIZE
        # ----------------------------------------------------

        mixture = normalize(
            mixture
        )


        # ----------------------------------------------------
        # SAVE AUDIO
        # ----------------------------------------------------

        filename = (
            f"mixture_{mixture_number:05d}.wav"
        )

        output_path = (
            OUTPUT_DIR / filename
        )

        sf.write(
            output_path,
            mixture,
            SAMPLE_RATE
        )


        # ----------------------------------------------------
        # CREATE LABEL
        # ----------------------------------------------------

        label = {

            "filename": filename,

            "piece": piece,

            "violin":
                int(
                    "violin"
                    in combination
                ),

            "viola":
                int(
                    "viola"
                    in combination
                ),

            "cello":
                int(
                    "cello"
                    in combination
                ),

            "double_bass":
                int(
                    "double_bass"
                    in combination
                )
        }


        labels.append(label)


# ============================================================
# SAVE LABELS
# ============================================================

labels_df = pd.DataFrame(
    labels
)

labels_path = (
    OUTPUT_DIR / "labels.csv"
)

labels_df.to_csv(
    labels_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("============================================")
print("DATASET GENERATION COMPLETE")
print("============================================")

print(
    f"Total mixtures: "
    f"{len(labels_df)}"
)

print(
    f"Examples per combination: "
    f"{EXAMPLES_PER_COMBINATION}"
)

print(
    f"Output directory:\n"
    f"{OUTPUT_DIR}"
)

print(
    f"\nLabels:\n"
    f"{labels_path}"
)

print()
print("Combination counts:")
print("--------------------------------")

for combination in combinations:

    mask = np.ones(
        len(labels_df),
        dtype=bool
    )

    for instrument in INSTRUMENTS:

        expected = int(
            instrument in combination
        )

        mask &= (
            labels_df[instrument]
            == expected
        )

    count = mask.sum()

    print(
        f"{' + '.join(combination):35s}"
        f"{count}"
    )

print()
print("Done!")
