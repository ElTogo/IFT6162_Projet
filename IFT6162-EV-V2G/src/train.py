"""Train and reload a supervised imitation policy on CPU."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import dummy_dataset, load_datasets
from observations import SLOTS
from policy import Policy, load_policy


PROJECT = Path(__file__).resolve().parents[1]


def epoch_loss(model, batches, criterion, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    for obs, actions in batches:
        with torch.set_grad_enabled(optimizer is not None):
            loss = criterion(model(obs), actions)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item() * len(obs)
    return total / len(batches.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Training NPZ. Omit for dummy mode.")
    parser.add_argument("--validation", type=Path, help="Validation NPZ.")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if (args.train is None) != (args.validation is None) or args.epochs < 1:
        parser.error("Provide both dataset paths or neither, and use at least one epoch.")

    torch.manual_seed(42)
    torch.set_num_threads(1)
    if args.train is None:
        train, validation = dummy_dataset(24, 42), dummy_dataset(6, 43)
        checkpoint = PROJECT / "models" / "dummy_policy.pt"
        log = PROJECT / "results" / "dummy_training_log.csv"
    else:
        train, validation = load_datasets(args.train, args.validation)
        checkpoint = PROJECT / "models" / "policy.pt"
        log = PROJECT / "results" / "training_log.csv"

    train_batches = DataLoader(train, batch_size=256, shuffle=True)
    validation_batches = DataLoader(validation, batch_size=256)
    model = Policy()
    model.fit_normalization(train.tensors[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    with log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "validation_mse"])
        for epoch in range(1, args.epochs + 1):
            train_mse = epoch_loss(model, train_batches, criterion, optimizer)
            val_mse = epoch_loss(model, validation_batches, criterion)
            writer.writerow([epoch, train_mse, val_mse])

    torch.save(model.state_dict(), checkpoint)
    reloaded = load_policy(checkpoint)
    with torch.inference_mode():
        sample = validation[0][0]
        actions = reloaded(sample)
        torch.testing.assert_close(actions, model(sample))
    if actions.shape != (SLOTS,) or not torch.all(torch.abs(actions) <= 1):
        raise RuntimeError("Reloaded policy produced an invalid action.")
    print(f"Validation MSE: {val_mse:.6f}")
    print(f"Reloaded {checkpoint.name}: shape={tuple(actions.shape)}, "
          f"range=[{actions.min():.3f}, {actions.max():.3f}]")


if __name__ == "__main__":
    main()
