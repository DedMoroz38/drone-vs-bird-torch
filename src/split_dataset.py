from pathlib import Path
import shutil
import random


RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


def find_images(data_dir: Path):
    images = []

    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return images


def infer_label(path: Path):
    parts = [part.lower() for part in path.parts]

    if "drone" in parts or "drones" in parts:
        return "drone"

    if "bird" in parts or "birds" in parts:
        return "bird"

    return "unknown"


def create_output_dirs():
    for split in ["train", "val", "test"]:
        for label in ["drone", "bird"]:
            output_dir = PROCESSED_DATA_DIR / split / label
            output_dir.mkdir(parents=True, exist_ok=True)


def clear_processed_dir():
    if PROCESSED_DATA_DIR.exists():
        shutil.rmtree(PROCESSED_DATA_DIR)


def split_class_images(images):
    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    return {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }


def copy_images(split_name: str, label: str, images):
    output_dir = PROCESSED_DATA_DIR / split_name / label

    for index, image_path in enumerate(images):
        new_filename = f"{label}_{index}{image_path.suffix.lower()}"
        destination = output_dir / new_filename

        shutil.copy2(image_path, destination)


def print_summary():
    print("\nDataset split summary:")

    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()}")

        for label in ["drone", "bird"]:
            folder = PROCESSED_DATA_DIR / split / label
            count = len(list(folder.glob("*")))
            print(f"{label}: {count}")


def main():
    random.seed(RANDOM_SEED)

    clear_processed_dir()
    create_output_dirs()

    all_images = find_images(RAW_DATA_DIR)

    class_images = {
        "drone": [],
        "bird": [],
        "unknown": [],
    }

    for image_path in all_images:
        label = infer_label(image_path)
        class_images[label].append(image_path)

    print("Found images:")
    print("Drone:", len(class_images["drone"]))
    print("Bird:", len(class_images["bird"]))
    print("Unknown:", len(class_images["unknown"]))

    if class_images["unknown"]:
        print("\nWarning: some images have unknown labels.")
        print("First unknown examples:")

        for path in class_images["unknown"][:10]:
            print(path)

        print("\nFix the folder names or update infer_label() before training.")
        return

    for label in ["drone", "bird"]:
        splits = split_class_images(class_images[label])

        for split_name, images in splits.items():
            copy_images(split_name, label, images)

    print_summary()


if __name__ == "__main__":
    main()