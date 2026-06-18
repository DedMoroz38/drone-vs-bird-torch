import torch

from dataloaders import create_dataloaders
from model import create_model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main():
    device = get_device()

    train_loader, val_loader, test_loader, class_names = create_dataloaders()

    model = create_model(
        num_classes=len(class_names),
        freeze_backbone=True,
    )

    model = model.to(device)

    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    outputs = model(images)

    print("Device:", device)
    print("Classes:", class_names)
    print("Input batch shape:", images.shape)
    print("Output shape:", outputs.shape)
    print("Labels shape:", labels.shape)

    print("\nExample raw output/logits for first image:")
    print(outputs[0])

    probabilities = torch.softmax(outputs, dim=1)

    print("\nExample probabilities for first image:")
    print(probabilities[0])

    predicted_class_index = probabilities[0].argmax().item()
    predicted_class_name = class_names[predicted_class_index]

    print("\nPredicted class for first image:", predicted_class_name)


if __name__ == "__main__":
    main()