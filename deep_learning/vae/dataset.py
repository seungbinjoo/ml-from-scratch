import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def load_vae_dataset(
        dataset: str,
        data_path: str,
        batch_size: int
    ):
    if dataset == "MNIST":
        train_dataloader, test_dataloader = load_mnist(data_path, batch_size)
    else:
        raise NoDatasetError("Dataset not implemented.")
    return train_dataloader, test_dataloader

def load_mnist(
        data_path: str,
        batch_size: int,
    ):

    from torchvision.datasets import MNIST

    img_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_dataset = MNIST(root=data_path, download=True, train=True, transform=img_transform)
    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True)

    test_dataset = MNIST(root=data_path, download=True, train=False, transform=img_transform)
    test_dataloader = DataLoader(test_dataset, batch_size, shuffle=True)

    return train_dataloader, test_dataloader

class NoDatasetError(Exception):
    pass