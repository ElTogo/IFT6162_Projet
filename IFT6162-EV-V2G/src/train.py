"""Train and reload a supervised imitation policy on CPU."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import dummy_dataset, load_datasets
from commute import commute_directory
from home import home_directory
from observations import HORIZON, SLOT_WIDTH, grid_peak_observation_size
from policy import HIDDEN_LAYERS, Policy, load_policy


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


@torch.inference_mode()
def action_errors(model, dataset):
    model.eval()
    observations, labels = dataset.tensors
    errors = model(observations) - labels
    return errors.square().mean().item(), errors.abs().mean(dim=0).tolist()


def dataset_metadata(path):
    with np.load(path) as data:
        return dict(path=str(path), sha256=file_hash(path), rows=len(data["obs"]),
                    episode_ids=np.unique(data["episode_id"]).tolist(),
                    scenarios=np.unique(data["scenario_id"]).tolist() if "scenario_id" in data else [],
                    seeds=np.unique(data["seed"]).tolist())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def save_training_report(config, history, best_epoch, best_mae, models, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.update(epochs_run=len(history), best_epoch=best_epoch,
                  best_validation_mse=history[best_epoch - 1]["validation_mse"])
    (models / "training_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots()
    for key, label in (("train_mse", "Training"), ("validation_mse", "Validation")):
        ax.plot([row["epoch"] for row in history], [row[key] for row in history], label=label)
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best validation epoch ({best_epoch})")
    ax.set(xlabel="Epoch", ylabel="MSE (normalized action squared)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "training_curve.png", dpi=150)
    plt.close(fig)

    train, validation = config["train"], config["validation"]
    best = config["best_validation_mse"]
    lines = [
        "# B-T1 MPC imitation training",
        "",
        f"Trained the {config['observation_size']} → {config['hidden_layers'][0]} → "
        f"{config['hidden_layers'][1]} → {config['action_size']} Tanh MLP on the MPC teacher’s first normalized action.",
        f"The observation contract uses one transformer and a {HORIZON}-step horizon.",
        "",
        f"- Training used {train['rows']:,} rows from {len(train['seeds'])} seeds ({', '.join(map(str, train['seeds']))}).",
        f"- Validation used {validation['rows']:,} rows from unseen seeds {', '.join(map(str, validation['seeds']))}.",
        "- Adam used a learning rate of 0.001 and batch size 256. Normalization was fit on the training split only.",
        f"- Ran {len(history)} epochs. The best validation MSE was **{best:.6f}** at epoch **{best_epoch}**.",
        f"- Mean validation MAE across chargers was **{np.mean(best_mae):.4f}** in normalized action units.",
        "",
        "| Charger index | Validation MAE |",
        "|---:|---:|",
        *(f"| {i} | {mae:.4f} |" for i, mae in enumerate(best_mae)),
        "",
        "Validation measures action imitation on unseen EV seeds.",
        "",
        "See the [epoch log](training_log.csv), [training curve](training_curve.png), "
        "and [configuration and hashes](../models/training_config.json).",
        "",
    ]
    (results / "train_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Training NPZ. Omit for dummy mode.")
    parser.add_argument("--validation", type=Path, help="Validation NPZ.")
    parser.add_argument("--min-soc", type=int, choices=(50, 60, 70, 80))
    parser.add_argument("--epochs", type=int, help="Maximum epochs (15 for dummy mode, 100 for imitation).")
    parser.add_argument("--patience", type=int, default=12, help="Stop after this many epochs without validation improvement.")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "data" / "manifest.md")
    args = parser.parse_args()
    if (args.train is None) != (args.validation is None):
        parser.error("Provide both dataset paths or neither.")
    real_data = args.train is not None
    if args.min_soc is not None and not real_data:
        parser.error("--min-soc requires home demonstrations.")
    max_epochs = args.epochs if args.epochs is not None else (100 if real_data else 15)
    if not 1 <= max_epochs <= 100 or args.patience < 1:
        parser.error("Use 1–100 epochs and positive patience.")

    torch.manual_seed(42)
    torch.set_num_threads(1)
    models, results = PROJECT / "models", PROJECT / "results"
    if not real_data:
        train, validation = dummy_dataset(24, 42), dummy_dataset(6, 43)
        checkpoint = PROJECT / "models" / "dummy_policy.pt"
        log = PROJECT / "results" / "dummy_training_log.csv"
    else:
        train, validation = load_datasets(args.train, args.validation)
        train_meta = dataset_metadata(args.train)
        validation_meta = dataset_metadata(args.validation)
        observation_size = train.tensors[0].shape[1]
        action_size = train.tensors[1].shape[1]
        if observation_size == grid_peak_observation_size(action_size):
            scenarios = train_meta["scenarios"] + validation_meta["scenarios"]
            modes = {name.removeprefix("hydro_quebec_grid_peak_").rsplit("_", 1)[0]
                     for name in scenarios}
            if "home" in modes:
                if modes != {"home"} or not train_meta["scenarios"] or not validation_meta["scenarios"]:
                    parser.error("Use home labels in both splits.")
                clock = action_size * SLOT_WIDTH
                durations = {round(float(split.tensors[0][0, clock + 1] *
                                         split.tensors[0][0, clock + 2]) / 24)
                             for split in (train, validation)}
                if len(durations) != 1 or min(durations) < 1:
                    parser.error("Use matching whole-day home episodes in both splits.")
                mode = home_directory(action_size, durations.pop())
            elif "commute" in modes:
                if modes != {"commute"}:
                    parser.error("Use commute labels in both splits, or in neither split.")
                mode = commute_directory(action_size)
            else:
                mode = "grid_peak"
            if args.min_soc is not None:
                reserve_mode = f"{mode}_{args.min_soc}soc"
                if "home" not in modes or any(path.parent.parent.name != reserve_mode
                                              for path in (args.train, args.validation)):
                    parser.error("--min-soc must match both home demonstration folders.")
                mode = reserve_mode
            models /= mode
            results /= mode
            models.mkdir(parents=True, exist_ok=True)
            results.mkdir(parents=True, exist_ok=True)
        elif args.min_soc is not None:
            parser.error("--min-soc requires home demonstrations.")
        checkpoint = models / "policy_best.pt"
        log = results / "training_log.csv"
        config = dict(
            seed=42, max_epochs=max_epochs, patience=args.patience, optimizer="Adam",
            loss="MSE", learning_rate=1e-3, batch_size=256, hidden_layers=list(HIDDEN_LAYERS),
            hidden_activation="ReLU", output_activation="Tanh", observation_size=observation_size,
            action_size=action_size, horizon_steps=HORIZON, device="cpu", torch_version=str(torch.__version__),
            manifest=dict(path=str(args.manifest), sha256=file_hash(args.manifest)),
            feature_schema_sha256=file_hash(PROJECT / "docs" / "feature_schema.md"),
            train=train_meta, validation=validation_meta,
        )

        if args.min_soc is not None:
            config["min_soc"] = args.min_soc / 100

    train_batches = DataLoader(train, batch_size=256, shuffle=True)
    action_size = train.tensors[1].shape[1]
    model = Policy(train.tensors[0].shape[1], action_size)
    model.fit_normalization(train.tensors[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    history = []
    best_mse, best_epoch = float("inf"), 0
    for epoch in range(1, max_epochs + 1):
        batch_mse = epoch_loss(model, train_batches, criterion, optimizer)
        val_mse, val_mae = action_errors(model, validation)
        row = dict(epoch=epoch, train_mse=batch_mse, validation_mse=val_mse)
        if real_data:
            row["train_mse"], train_mae = action_errors(model, train)
            for split, mae in (("train", train_mae), ("validation", val_mae)):
                row.update({f"{split}_mae_charger_{i}": error for i, error in enumerate(mae)})
        history.append(row)
        if not np.isfinite(val_mse):
            raise RuntimeError("Validation MSE became non-finite.")
        if val_mse < best_mse:
            best_epoch, best_mse, best_mae = epoch, val_mse, val_mae
            if real_data:
                torch.save(model.state_dict(), checkpoint)
        if real_data and epoch - best_epoch >= args.patience:
            break

    with log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    if not real_data:
        torch.save(model.state_dict(), checkpoint)

    reloaded = load_policy(checkpoint)
    with torch.inference_mode():
        sample = validation[0][0]
        actions = reloaded(sample)
        if not real_data:
            torch.testing.assert_close(actions, model(sample))
    if actions.shape != (action_size,) or not torch.isfinite(actions).all() or not torch.all(torch.abs(actions) <= 1):
        raise RuntimeError("Reloaded policy produced an invalid action.")
    if real_data:
        reloaded_mse, _ = action_errors(reloaded, validation)
        if reloaded_mse != best_mse:
            raise RuntimeError("Reloaded checkpoint does not match the best validation epoch.")
        np.savez(checkpoint.with_name("normalizer.npz"), mean=reloaded.mean.numpy(), scale=reloaded.scale.numpy())
        save_training_report(config, history, best_epoch, best_mae, models, results)
    print(f"Validation MSE: {best_mse if real_data else val_mse:.6f}")
    print(f"Reloaded {checkpoint.name}: shape={tuple(actions.shape)}, "
          f"range=[{actions.min():.3f}, {actions.max():.3f}]")


if __name__ == "__main__":
    main()
