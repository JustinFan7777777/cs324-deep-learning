"""Compare final-epoch palindrome accuracy at matched widths and model sizes."""

import argparse
import csv
import math
import statistics
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lstm import LSTM
from train import evaluate, make_loaders, train
from vanilla_rnn import VanillaRNN


LENGTHS = (5, 10, 20)
SEEDS = (42, 43, 44)
EPOCHS = 100
# The wider RNN has 68,095 parameters, within 0.4% of the LSTM's 67,850.
MODELS = {"LSTM": (LSTM, 128), "RNN": (VanillaRNN, 128), "WideRNN": (VanillaRNN, 255)}


@torch.inference_mode()
def first_digit_probe(model, name, seed, dataset):
    """Change only the first observed digit of an otherwise fixed T=20 input."""
    # A palindrome has the form [d, u, reverse(u), d], with nine digits in u.
    # Hold u fixed across models, seeds and all ten possible values of d.
    contexts = np.random.default_rng(2026).choice(10**9, 512, replace=False)
    if dataset.seq_length != 20 or np.intersect1d(contexts, dataset.data % 10**9).size:
        raise ValueError("The probe requires unseen nine-digit contexts at T=20.")
    digits = torch.tensor([[int(c) for c in f"{u:09d}"] for u in contexts])
    suffix = torch.cat([digits, digits.flip(1)], dim=1).repeat_interleave(10, dim=0)
    first = torch.arange(10).repeat(len(contexts)).unsqueeze(1)
    raw = torch.cat([first, suffix], dim=1)
    # Use the same input encoding as the training dataset. Targets stay in 0..9.
    inputs = torch.as_tensor(dataset.mapping, dtype=torch.float32)[raw]
    model.eval()
    predictions = torch.cat([model(x).argmax(1) for x in inputs.split(128)])
    return [
        {"model": name, "seed": seed, "context": f"{u:09d}",
         **{f"pred_{d}": value for d, value in enumerate(row)}}
        for u, row in zip(contexts, predictions.view(-1, 10).tolist(), strict=True)
    ]


def run_experiment(name, length, seed, epochs=EPOCHS, *, probe_rows=None,
                   reverse_encoding=False):
    """Train a fresh model. The last digit is withheld for classification."""
    model_cls, hidden = MODELS[name]
    cfg = SimpleNamespace(
        input_length=length - 1, input_dim=1, num_classes=10, batch_size=128,
        data_size=1000, portion_train=0.8, max_norm=10.0, seed=seed,
    )
    # Recreate the split and the shuffle generator for each paired run.
    # Model initialization consumes a different number of random draws.
    torch.manual_seed(seed)
    train_loader, val_loader = make_loaders(cfg)
    if reverse_encoding:
        # Both subsets refer to this dataset. Its mapping only affects inputs.
        dataset = train_loader.dataset.dataset
        assert dataset is val_loader.dataset.dataset
        dataset.mapping = dataset.mapping[::-1].copy()
        name = "Reversed" + name
    args = (cfg.input_length, cfg.input_dim, hidden, cfg.num_classes)
    if model_cls is VanillaRNN:
        model = VanillaRNN(*args, batch_size=cfg.batch_size)
    else:
        model = LSTM(*args)

    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    parameters = sum(p.numel() for p in model.parameters())
    rows = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, "cpu", cfg)
        val_loss, val_acc = evaluate(model, val_loader, criterion, "cpu", cfg)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise FloatingPointError(f"Invalid loss for {name}, T={length}, seed={seed}, epoch={epoch}")
        rows.append({
            "T": length, "seed": seed, "model": name, "hidden": hidden,
            "parameters": parameters, "epoch": epoch, "updates": epoch * len(train_loader),
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })
    if length == 20 and probe_rows is not None:
        probe_rows.extend(first_digit_probe(model, name, seed, train_loader.dataset.dataset))
    return rows


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(history):
    """Keep seed-level endpoints and compute sample SD across paired runs."""
    by_key = {(r["T"], r["model"], r["seed"], r["epoch"]): r for r in history}
    summary = []
    curves = []
    for length in LENGTHS:
        for name in MODELS:
            # The primary endpoint is fixed before looking at the learning curves.
            final = [by_key[length, name, seed, EPOCHS] for seed in SEEDS]
            scores = [100 * row["val_acc"] for row in final]
            summary.append({
                "T": length, "model": name, "parameters": final[0]["parameters"],
                **{f"seed{seed}": score for seed, score in zip(SEEDS, scores)},
                "mean_pct": statistics.mean(scores), "sd_pp": statistics.stdev(scores),
                "mean_loss": statistics.mean(row["val_loss"] for row in final),
            })
        for epoch in range(1, EPOCHS + 1):
            point = {"T": length, "epoch": epoch}
            for name in MODELS:
                point[name] = statistics.mean(
                    100 * by_key[length, name, seed, epoch]["val_acc"] for seed in SEEDS
                )
            curves.append(point)
    return summary, curves


def main(output_dir):
    torch.set_num_threads(1)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new directory to preserve earlier runs: {output_dir}")
    history = []
    probe_rows = []
    for length in LENGTHS:
        for seed in SEEDS:
            for name in MODELS:
                rows = run_experiment(name, length, seed, probe_rows=probe_rows)
                history.extend(rows)
                print(f"T={length:2d}  seed={seed}  {name:7s}  "
                      f"validation at epoch {EPOCHS}: {rows[-1]['val_acc']:.2%}", flush=True)

    summary, curves = summarize(history)
    # Retain this exploratory control separately from the 27 original runs.
    reversed_rows = []
    for seed in SEEDS:
        rows = run_experiment("LSTM", 20, seed, probe_rows=probe_rows,
                              reverse_encoding=True)
        reversed_rows.extend(rows)
        print(f"Reversed input, seed={seed}: {rows[-1]['val_acc']:.2%}", flush=True)
    # Publish the three related logs together only after all runs finish.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staging = Path(tmp) / "comparison"
        staging.mkdir()
        write_csv(staging / "history.csv", history)
        write_csv(staging / "summary.csv", summary)
        write_csv(staging / "curves.csv", curves)
        write_csv(staging / "first_digit.csv", probe_rows)
        write_csv(staging / "reversed.csv", reversed_rows)
        staging.rename(output_dir)
    print(f"Saved {len(history)} epoch records to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/task2"))
    main(parser.parse_args().output_dir)
