"""Seeded 45k/5k/10k CIFAR splits and on-device preprocessing."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

NORM = {
    "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "CIFAR100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def build_loaders(dataset, data_dir, seed, download=False, pin_memory=False):
    ds = {"CIFAR10": datasets.CIFAR10, "CIFAR100": datasets.CIFAR100}[dataset.upper()]
    batch_size, eval_batch_size, val_size, num_workers = 128, 500, 5000, 0
    tf = transforms.ToTensor()
    full_train = ds(str(data_dir), train=True, download=download, transform=tf)
    test_ds = ds(str(data_dir), train=False, download=download, transform=tf)
    indices = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(seed)).tolist()
    train_idx, val_idx = indices[val_size:], indices[:val_size]
    train_gen = torch.Generator().manual_seed(seed + 1)
    return {
        "train": DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True,
                            drop_last=True, num_workers=num_workers, pin_memory=pin_memory,
                            generator=train_gen),
        "val": DataLoader(Subset(full_train, val_idx), batch_size=eval_batch_size, shuffle=False,
                          drop_last=False, num_workers=num_workers, pin_memory=pin_memory),
        "test": DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False,
                           num_workers=num_workers, pin_memory=pin_memory),
    }


class Prep:
    """GPU-side per-channel normalization and train-time augmentation
    (random crop with 4-pixel zero padding; horizontal flip for RGB only)."""

    def __init__(self, dataset: str, device, augment: bool, seed: int):
        name = dataset.upper()
        mean, std = NORM[name]
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)
        self.augment, self.flip = augment, len(mean) == 3
        self.gen = torch.Generator(device=device).manual_seed(seed + 2)

    def __call__(self, x: torch.Tensor, train: bool) -> torch.Tensor:
        x = (x - self.mean) / self.std
        if not (train and self.augment):
            return x
        n, c, h, w = x.shape
        p = F.pad(x, (4, 4, 4, 4))
        i = torch.randint(0, 9, (n,), device=x.device, generator=self.gen)
        j = torch.randint(0, 9, (n,), device=x.device, generator=self.gen)
        rows = (i[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
        cols = (j[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
        x = p[torch.arange(n, device=x.device)[:, None, None, None],
              torch.arange(c, device=x.device)[None, :, None, None], rows, cols]
        if self.flip:
            f = torch.rand(n, device=x.device, generator=self.gen) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(-1), x)
        return x
