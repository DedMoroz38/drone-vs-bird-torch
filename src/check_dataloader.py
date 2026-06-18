import torch
import matplotlib.pyplot as plt

from dataloaders import create_dataloaders


def unnormalize_image(image: torch.Tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image * std + mean
    image = image.clamp(0, 1)

    return image


def show_batch(images, labels, class_names):
    plt.figure(figsize=(12, 8))

    count = min(8, len(images))

    for index in range(count):
        image = unnormalize_image(images[index])
        image = image.permute(1, 2, 0)

        label_index = labels[index].item()
        label_name = class_names[label_index]

        plt.subplot(2, 4, index + 1)
        plt.imshow(image)
        plt.title(label_name)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    train_loader, val_loader, test_loader, class_names = create_dataloaders()

    print("Classes:", class_names)

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Labels:", labels)

    show_batch(images, labels, class_names)


if __name__ == "__main__":
    main()