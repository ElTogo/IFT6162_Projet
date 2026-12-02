"""Fit a home-charging forest on the same demonstrations as the neural policy."""

import json
from argparse import ArgumentParser

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

from dataset import load_datasets
from home import home_directory
from train import PROJECT, dataset_metadata


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=int, default=20)
    parser.add_argument("--min-soc", type=int, choices=(50, 60, 70, 80))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if min(args.stations, args.days) < 1:
        parser.error("Stations and days must be positive.")
    folder = home_directory(args.stations, args.days)
    if args.min_soc is not None:
        folder = f"{folder}_{args.min_soc}soc"
    data = PROJECT / "data" / folder
    models = PROJECT / "models" / folder
    paths = (data / "train/mpc.npz", data / "val/mpc.npz")
    neural_config = json.loads((models / "training_config.json").read_text(encoding="utf-8"))
    metadata = dict(zip(("train", "validation"), map(dataset_metadata, paths), strict=True))
    if any(metadata[split]["sha256"] != neural_config[split]["sha256"] for split in metadata):
        parser.error("Use the same training and validation demonstrations as the neural checkpoint.")
    train, valid = load_datasets(*paths)
    x_train, y_train = (tensor.numpy() for tensor in train.tensors)
    x_valid, y_valid = (tensor.numpy() for tensor in valid.tensors)
    best, best_error = None, float("inf")
    candidates = []
    for depth in (6, 12, None):
        forest = RandomForestRegressor(n_estimators=100, max_depth=depth, min_samples_leaf=3,
                                       max_features=0.5, random_state=42, n_jobs=-1)
        forest.fit(x_train, y_train)
        error = float(np.mean(np.square(forest.predict(x_valid).reshape(y_valid.shape) - y_valid)))
        candidates.append(dict(max_depth=depth, validation_mse=error))
        if error < best_error:
            best, best_error = forest, error
    # Replay inference uses one CPU thread, like the neural baseline.
    best.set_params(n_jobs=1)
    checkpoint = models / "forest_best.joblib"
    joblib.dump(best, checkpoint, compress=3)
    config = dict(model="random_forest", sklearn_version=sklearn.__version__,
                  observation_size=x_train.shape[1], action_size=y_train.shape[1],
                  parameters=best.get_params(), candidates=candidates,
                  best_validation_mse=best_error, **metadata)
    (models / "forest_training_config.json").write_text(json.dumps(config, indent=2) + "\n",
                                                       encoding="utf-8")
    print(f"Validation MSE: {best_error:.6f}. Saved {checkpoint}.")


if __name__ == "__main__":
    main()
