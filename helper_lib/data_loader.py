import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_cifar10_loader(
    data_dir: str,
    batch_size: int = 32,
    train: bool = True,
    shuffle: bool = True,
    num_workers: int = 0, 
    pin_memory: bool = True,
    normalize_to_minus1_1: bool = True,
):
    
    if normalize_to_minus1_1:
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # → [-1,1]
        ])
    else:
        tfm = transforms.Compose([transforms.ToTensor()])            # → [0,1]

    dataset = datasets.CIFAR10(root=data_dir, train=train, download=True, transform=tfm)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if train else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=train,   
    )
    return loader


def get_mnist_loader(
    data_dir: str,
    batch_size: int = 128,
    train: bool = True,
    shuffle: bool = True,
    num_workers: int = 0,  
    pin_memory: bool = True,
    normalize_to_minus1_1: bool = True,
):
    
    if normalize_to_minus1_1:
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # → [-1,1]
        ])
    else:
        tfm = transforms.Compose([transforms.ToTensor()])            # → [0,1]

    dataset = datasets.MNIST(root=data_dir, train=train, download=True, transform=tfm)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if train else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=train,
    )
    return loader


def get_data_loader(
    data_dir: str,
    batch_size: int = 32,
    train: bool = True,
    dataset_name: str = "cifar10",
    **kwargs
):
   
    name = dataset_name.lower()
    if name == "cifar10":
        return get_cifar10_loader(data_dir, batch_size=batch_size, train=train, **kwargs)
    elif name == "mnist":
        return get_mnist_loader(data_dir, batch_size=batch_size, train=train, **kwargs)
    else:
        raise ValueError(f"Unsupported dataset_name={dataset_name}. Use 'cifar10' or 'mnist'.")
