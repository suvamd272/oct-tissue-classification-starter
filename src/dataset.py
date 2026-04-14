import medmnist
from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader


def get_dataloaders(batch_size=32, image_size=224):
    data_flag = "octmnist"
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info["python_class"])

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1))
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1))
    ])

    train_dataset = DataClass(split="train", transform=train_transform, download=True)
    val_dataset = DataClass(split="val", transform=eval_transform, download=True)
    test_dataset = DataClass(split="test", transform=eval_transform, download=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    class_names = list(info["label"].values())

    return train_loader, val_loader, test_loader, class_names
