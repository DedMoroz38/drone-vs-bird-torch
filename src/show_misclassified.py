from pathlib import Path

import torch
import matplotlib.pyplot as plt

from dataloaders import create_dataloaders
from model import create_model


CHECKPOINT_PATH = Path("checkpoints/best_model.pth")
MAX_IMAGES_TO_SHOW = 20


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_model(checkpoint_path: Path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    class_names = checkpoint["class_names"]

    model = create_model(
        num_classes=len(class_names),
        freeze_backbone=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, class_names


def unnormalize_image(image: torch.Tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image * std + mean
    image = image.clamp(0, 1)

    return image


def collect_misclassified_images(model, test_loader, class_names, device):
    misclassified = []

    sample_index = 0
    test_dataset = test_loader.dataset

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            batch_size = images.size(0)

            for index in range(batch_size):
                true_label = labels[index].item()
                predicted_label = predictions[index].item()

                if true_label != predicted_label:
                    image_path = test_dataset.samples[sample_index + index][0]
                    confidence = probabilities[index][predicted_label].item()

                    misclassified.append({
                        "image": images[index].cpu(),
                        "true_label": class_names[true_label],
                        "predicted_label": class_names[predicted_label],
                        "confidence": confidence,
                        "path": image_path,
                    })

            sample_index += batch_size

    return misclassified


def show_misclassified_images(misclassified):
    if not misclassified:
        print("No misclassified images found.")
        return

    images_to_show = misclassified[:MAX_IMAGES_TO_SHOW]

    columns = 4
    rows = (len(images_to_show) + columns - 1) // columns

    plt.figure(figsize=(16, 4 * rows))

    for index, item in enumerate(images_to_show):
        image = unnormalize_image(item["image"])
        image = image.permute(1, 2, 0)

        title = (
            f"True: {item['true_label']}\n"
            f"Pred: {item['predicted_label']}\n"
            f"Conf: {item['confidence']:.2%}"
        )

        plt.subplot(rows, columns, index + 1)
        plt.imshow(image)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def print_misclassified_summary(misclassified):
    print(f"Total misclassified images: {len(misclassified)}")
    print()

    for index, item in enumerate(misclassified, start=1):
        print(f"{index}. True: {item['true_label']}")
        print(f"   Predicted: {item['predicted_label']}")
        print(f"   Confidence: {item['confidence']:.2%}")
        print(f"   Path: {item['path']}")
        print()


def main():
    device = get_device()

    if not CHECKPOINT_PATH.exists():
        print(f"Checkpoint not found: {CHECKPOINT_PATH}")
        print("Run training first: python src/train.py")
        return

    train_loader, val_loader, test_loader, _ = create_dataloaders()

    model, class_names = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    print("Device:", device)
    print("Classes:", class_names)
    print()

    misclassified = collect_misclassified_images(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
    )

    print_misclassified_summary(misclassified)
    show_misclassified_images(misclassified)


if __name__ == "__main__":
    main()