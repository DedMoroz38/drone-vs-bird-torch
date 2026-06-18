from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random


DATA_DIR = Path("data/raw")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_images(data_dir: Path):
    images = []

    for path in data_dir.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return images


def infer_label(path: Path):
    parts = [part.lower() for part in path.parts]

    if "drone" in parts:
        return "drone"

    if "bird" in parts or "birds" in parts:
        return "bird"

    return "unknown"


def inspect_images(images):
    label_counts = {
        "drone": 0,
        "bird": 0,
        "unknown": 0,
    }

    image_sizes = []
    broken_images = []

    for image_path in images:
        label = infer_label(image_path)
        label_counts[label] += 1

        try:
            with Image.open(image_path) as img:
                image_sizes.append(img.size)
        except Exception:
            broken_images.append(image_path)

    print("Total images:", len(images))
    print("Drone images:", label_counts["drone"])
    print("Bird images:", label_counts["bird"])
    print("Unknown images:", label_counts["unknown"])
    print("Broken images:", len(broken_images))

    if image_sizes:
        widths = [size[0] for size in image_sizes]
        heights = [size[1] for size in image_sizes]

        print("Min width:", min(widths))
        print("Max width:", max(widths))
        print("Min height:", min(heights))
        print("Max height:", max(heights))

    if broken_images:
        print("\nBroken image paths:")
        for path in broken_images[:10]:
            print(path)


def show_samples(images, sample_count=12):
    sample_images = random.sample(images, min(sample_count, len(images)))

    plt.figure(figsize=(12, 8))

    for index, image_path in enumerate(sample_images):
        label = infer_label(image_path)

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            resized_img = img.resize((224, 224))

        plt.subplot(3, 4, index + 1)
        plt.imshow(resized_img)
        plt.title(label)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    images = find_images(DATA_DIR)

    if not images:
        print("No images found. Check your data/raw folder.")
        return

    inspect_images(images)
    show_samples(images)


if __name__ == "__main__":
    main()