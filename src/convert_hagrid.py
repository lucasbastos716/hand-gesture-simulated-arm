
import json
import csv
from pathlib import Path

# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate the extracted HaGRID annotations
ANNOTATIONS_DIR = (
    PROJECT_DIR / "data" / "hagrid" /
    "annotations" / "annotations"
)

# Location where the converted dataset will be saved
OUTPUT_FILE = PROJECT_DIR / "data" / "gesture_data.csv"

# Map HaGRID labels to our gesture names
GESTURES = {
    "fist": "FIST",
    "palm": "OPEN PALM",
    "point": "POINT",
    "peace": "VICTORY",
    "like": "THUMBS UP"
}

# Define the original dataset splits
SPLITS = ["train", "val", "test"]

# Generate CSV column names for 21 landmarks
# Each landmark has an X and Y coordinate
feature_columns = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ("x", "y")
]

# Include metadata columns
columns = ["split", "image_id", "label"] + feature_columns

# Store all extracted samples
samples = []

# Process each dataset split
for split in SPLITS:

    split_dir = ANNOTATIONS_DIR / split

    print(f"\nProcessing {split} data...")

    # Process each gesture JSON file
    for json_file in split_dir.glob("*.json"):

        # Skip gesture classes we don't need
        if json_file.stem not in GESTURES:
            continue

        # Load the JSON annotation file
        with open(json_file, "r", encoding="utf-8") as file:
            records = json.load(file)

        # Process every image record
        for image_id, record in records.items():

            # Retrieve gesture labels and hand landmarks
            labels = record.get("labels", [])
            hands = record.get("hand_landmarks", [])

            # Match each label with its corresponding hand
            for label, hand in zip(labels, hands):

                # Keep only our five selected gestures
                if label not in GESTURES:
                    continue

                # Ensure the hand contains 21 landmarks
                if len(hand) != 21:
                    continue

                # Ensure every landmark has X and Y coordinates
                if any(len(point) < 2 for point in hand):
                    continue

                # Flatten the 21 coordinate pairs into 42 values
                features = [
                    coordinate
                    for landmark in hand
                    for coordinate in landmark[:2]
                ]

                # Create one labeled training sample
                sample = [
                    split,
                    image_id,
                    GESTURES[label]
                ] + features

                samples.append(sample)

    print(f"Finished processing {split} data.")

# Create the output directory if necessary
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Write the extracted samples to a CSV file
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    # Write the column headers
    writer.writerow(columns)

    # Write all extracted samples
    writer.writerows(samples)

# Display dataset statistics
print("\nDataset conversion complete!")
print(f"Total samples: {len(samples)}")
print(f"Output file: {OUTPUT_FILE}")

# Count samples belonging to each gesture
print("\nGesture distribution:")

for gesture in GESTURES.values():

    count = sum(
        1 for sample in samples
        if sample[2] == gesture
    )

    print(f"{gesture}: {count}")
