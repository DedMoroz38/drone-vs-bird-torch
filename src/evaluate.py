from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from dataloaders import create_dataloaders
from model import create_model


CHECKPOINT_PATH = Path("checkpoints/best_model.pth")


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

    return model, class_names, checkpoint


def evaluate_on_test_set(model, test_loader, device):
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return all_labels, all_predictions


def plot_confusion_matrix(labels, predictions, class_names):
    matrix = confusion_matrix(labels, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot()
    plt.title("Test Set Confusion Matrix")
    plt.show()


def main():
    device = get_device()

    if not CHECKPOINT_PATH.exists():
        print(f"Checkpoint not found: {CHECKPOINT_PATH}")
        print("Run training first: python src/train.py")
        return

    train_loader, val_loader, test_loader, _ = create_dataloaders()

    model, class_names, checkpoint = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    print("Device:", device)
    print("Classes:", class_names)
    print("Loaded checkpoint from epoch:", checkpoint["epoch"])
    print("Best validation accuracy:", checkpoint["val_accuracy"])
    print()

    labels, predictions = evaluate_on_test_set(
        model=model,
        test_loader=test_loader,
        device=device,
    )

    print("Classification report:")
    print(
        classification_report(
            labels,
            predictions,
            target_names=class_names,
        )
    )

    plot_confusion_matrix(
        labels=labels,
        predictions=predictions,
        class_names=class_names,
    )


if __name__ == "__main__":
    main()