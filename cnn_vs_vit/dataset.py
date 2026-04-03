from torchvision import transforms, datasets

def get_dataset():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.Flowers102(
        root="./data",
        split="test",
        download=True,
        transform=train_transform
    )
    val_dataset = datasets.Flowers102(
        root="./data",
        split="val",
        download=True,
        transform=eval_transform
    )
    test_dataset = datasets.Flowers102(
        root="./data",
        split="train",
        download=True,
        transform=eval_transform
    )
    return train_dataset, val_dataset, test_dataset