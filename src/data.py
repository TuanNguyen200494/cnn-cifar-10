from src import config

import torch
from torchvision import transforms
from torchvision.datasets.cifar import CIFAR10
from torch.utils.data import random_split, Subset
from torch.utils.data.dataloader import DataLoader


def get_dataloadersV1():
    #not use anymore
    full_train_ds = CIFAR10(config.DATA_DIR, train=True, download=True, transform=transforms.ToTensor())
    test_ds = CIFAR10(config.DATA_DIR, train=False, download=False, transform=transforms.ToTensor())
    generator1 = torch.Generator().manual_seed(config.SEED)
    train_ds, val_ds = random_split(full_train_ds, [1 - config.VAL_RATIO,  config.VAL_RATIO], generator1)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader

def get_dataloadersV2(use_aug = False):
    generator1 = torch.Generator().manual_seed(config.SEED)
    trans_eval = transforms.ToTensor()
    trans_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding = 4),
            transforms.ToTensor()
    ]) if use_aug else transforms.ToTensor() 

    
    ds_aug = CIFAR10(config.DATA_DIR, train=True, download=True, transform=trans_train)
    ds_eval = CIFAR10(config.DATA_DIR, train=True, download=True, transform=trans_eval)
    ds_test = CIFAR10(config.DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    rand_idx = torch.randperm(len(ds_aug), generator = generator1)
    split_at_idx = int(len(rand_idx) * (1 - config.VAL_RATIO))
    
    train_idx = rand_idx[:split_at_idx]
    val_idx = rand_idx[split_at_idx:]

    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0, "There is a duplicate index"
    assert len(train_idx) + len(val_idx) == len(rand_idx), "Missing some indexes"

    train_ds = Subset(ds_aug, train_idx)
    val_ds = Subset(ds_eval, val_idx)

    train_loader = DataLoader(train_ds, batch_size = config.BATCH_SIZE, shuffle = True)
    eval_loader = DataLoader(val_ds, batch_size = config.BATCH_SIZE, shuffle = False)
    test_loader = DataLoader(ds_test, batch_size = config.BATCH_SIZE, shuffle = False)

    # a = train_ds[0][0]
    # b = train_ds[0][0]

    #torch.bincount(torch.tensor(ds_val.targets)[val_idx])
    return train_loader, eval_loader, test_loader





if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloadersV2()
    X, y = next(iter(train_loader))
    print(len(train_loader.dataset), len(test_loader.dataset), len(val_loader.dataset))
    print(X.shape, y.shape, y.dtype)