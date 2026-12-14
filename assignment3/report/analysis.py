"""Reproduce the additional analyses using the saved CS324 experiments on CPU."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Part 2"))
from my_gan import Generator

INK, BLUE, RUST, TEAL = "#172D40", "#29639B", "#AD471E", "#006C70"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", pad_inches=0.02, dpi=150,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def memory_analysis(folder, out):
    """A 10-by-10 confusion matrix for each model, pooled over matched contexts."""
    with (folder / "first_digit.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("recall", ["#f0f5f5", "#72c8c2", "#004b54"])
    summary = {}
    reference = None
    for ax, key, title in zip((*axes, None), ("LSTM", "RNN", "WideRNN", "ReversedLSTM"),
                              ("LSTM 128", "RNN 128", "RNN 255", None), strict=True):
        picked = [r for r in rows if r["model"] == key]
        contexts = [(int(r["seed"]), r["context"]) for r in picked]
        if reference is None:
            reference = contexts
        assert contexts == reference and len(set(contexts)) == len(picked) == 3 * 512
        assert all([s for s, _ in contexts].count(seed) == 512 for seed in (42, 43, 44))
        assert len({u for _, u in contexts}) == 512
        pred = np.array([[int(r[f"pred_{d}"]) for d in range(10)] for r in picked])
        assert np.all((0 <= pred) & (pred < 10))
        correct = pred == np.arange(10)
        matrix = np.stack([np.bincount(col, minlength=10) for col in pred.T])
        rates = matrix / len(pred)
        distinct = 1 + (np.diff(np.sort(pred, axis=1), axis=1) != 0).sum(1)
        errors = np.abs(pred - np.arange(10))
        summary[key] = {
            "accuracy_pct": 100 * correct.mean(),
            "seed_pct": {str(seed): 100 * correct[[s == seed for s, _ in contexts]].mean()
                         for seed in (42, 43, 44)},
            "all_ten_pct": 100 * correct.all(1).mean(),
            "distinct_mean": distinct.mean(),
            "constant_pct": 100 * (distinct == 1).mean(),
            "n_wrong": int((errors != 0).sum()),
            "n_off_by_one": int((errors == 1).sum()),
            "errors_by_digit": (errors != 0).sum(0).tolist(),
            "all_ten_counts": [int(correct[[s == seed for s, _ in contexts]].all(1).sum())
                               for seed in (42, 43, 44)],
            "confusion_counts": matrix.tolist(),
            "first_context": contexts[0][1],
            "first_predictions": pred[0].tolist(),
        }
        if ax is None:
            continue
        ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit")
        ax.set_title(title, fontsize=10, weight="bold")
        ax.tick_params(length=0, labelsize=8)
        if ax is axes[0]:
            ax.set_ylabel("First digit")
        for i in range(10):
            for j in range(10):
                if rates[i, j] >= .05:
                    ax.text(j, i, f"{rates[i, j]*100:.0f}", va="center", ha="center",
                            fontsize=6.5, color="white" if rates[i, j] >= .65 else INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, out, "memory.pdf")
    return summary


def nearest_distances(bank, test):
    """Return exact nearest-neighbor pixel RMSE in both directions, in blocks."""
    minimum = torch.full((len(test),), torch.inf)
    closest = []
    for block in bank.split(256):
        distances = torch.cdist(block, test) / 28
        minimum = torch.minimum(minimum, distances.amin(0))
        closest.append(distances.amin(1))
    return torch.cat(closest), minimum


def digit_distances(banks, test, labels, out):
    summary = {}
    for name, bank in banks.items():
        to_test, from_test = nearest_distances(bank.flatten(1), test.flatten(1))
        summary[name] = {
            "bank_to_test": to_test.mean().item(),
            "test_to_bank": from_test.mean().item(),
            "by_digit": [from_test[labels == i].mean().item() for i in range(10)],
            "digit_counts": torch.bincount(labels).tolist(),
        }
    fig, ax = plt.subplots(figsize=(7.1, 2.4), layout="constrained")
    positions = np.arange(10)
    for offset, key, color, title, mark in [
            (-.18, "real", TEAL, "Real training subset", "s"),
            (0, "halfway", RUST, "Epoch 15", "^"),
            (.18, "final", BLUE, "Epoch 30", "o")]:
        ax.scatter(positions + offset, summary[key]["by_digit"], s=30,
                   color=color, marker=mark, label=title, zorder=3)
    ax.set(xticks=positions, xlabel="True digit of the test image",
           ylabel="Mean nearest RMSE", xlim=(-.5, 9.5))
    ax.grid(axis="y", color="#d2dfe4", lw=.6)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    save(fig, out, "distances.pdf")
    return summary


def image_strip(ax, batch):
    """Preserve a common absolute grayscale mapping, including at initialization."""
    width = 28 * len(batch) + 2 * (len(batch) - 1)
    canvas = np.ones((28, width))
    for i, x in enumerate(batch):
        canvas[:, i*30:i*30+28] = x.numpy().reshape(28, 28)
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="none")
    ax.set_axis_off()


def grid_figure(panels, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), layout="constrained")
    for ax, images, title in zip(axes, panels, ("Start", "Epoch 15", "Epoch 30"), strict=True):
        canvas = np.ones((148, 148))
        for i, x in enumerate(images):
            r, c = divmod(i, 5)
            canvas[30*r:30*r+28, 30*c:30*c+28] = x.numpy().reshape(28, 28)
        ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="none")
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_axis_off()
    save(fig, out, "grids.pdf")

def generate(model, z):
    images = torch.cat([model(x) for x in z.split(256)])
    assert images.shape == (len(z), 1, 28, 28)
    assert torch.isfinite(images).all() and images.abs().max() <= 1
    return (images + 1) / 2


def rmse(a, b):
    return (a - b).square().flatten(1).mean(1).sqrt()


def interpolation(model, noise, panel, ids, out):
    a, b = [i - 1 for i in ids]
    assert a != b and 0 <= a < len(panel) and 0 <= b < len(panel)
    t = torch.linspace(0, 1, 9)[:, None]
    z = (1 - t) * noise[a] + t * noise[b]
    # For independent normal endpoints, this normalization keeps unit coordinate variance.
    adjusted = z / ((1 - t).square() + t.square()).sqrt()
    raw = generate(model, z)
    scaled = generate(model, adjusted)
    mix = (1 - t[..., None, None]) * panel[a] + t[..., None, None] * panel[b]
    for images in (raw, scaled, mix):
        torch.testing.assert_close(images[[0, -1]], panel[[a, b]], atol=1e-5, rtol=1e-5)

    fig, axes = plt.subplots(3, 1, figsize=(7.1, 2.77))
    fig.subplots_adjust(left=.177, right=.997, top=.90, bottom=.01, hspace=.18)
    for ax, images, label in zip(axes, (raw, scaled, mix),
                                 ("Linear latent", "Rescaled latent", "Pixel blend"), strict=True):
        image_strip(ax, images)
        ax.text(-.02, .5, label, va="center", ha="right", transform=ax.transAxes, weight="bold")
    for i in range(9):
        axes[0].text(13.5 + 30*i, -4, f"{i}/8", ha="center", va="bottom", fontsize=8)
    save(fig, out, "paths.pdf")

    # The displayed pair was chosen by eye. Repeat the midpoint comparison without selection.
    pair = torch.randn(2, 512, z.shape[1], generator=torch.Generator().manual_seed(327))
    midpoint = pair.mean(0)
    linear_mid = generate(model, midpoint)
    scaled_mid = generate(model, midpoint * 2**.5)
    pixel_mid = (generate(model, pair[0]) + generate(model, pair[1])) / 2
    return {
        "ids": ids, "latent_norms": z.norm(dim=1).tolist(),
        "step_l2": (z[1:] - z[:-1]).norm(dim=1).tolist(),
        "step_rmse": rmse(raw[1:], raw[:-1]).tolist(),
        "scaled_step_rmse": rmse(scaled[1:], scaled[:-1]).tolist(),
        "pixel_step_rmse": rmse(mix[1:], mix[:-1]).tolist(),
        "midpoint_to_blend": rmse(raw, mix)[4].item(),
        "midpoint_to_scaled": rmse(raw, scaled)[4].item(),
        "pairs_mean_to_blend": rmse(linear_mid, pixel_mid).mean().item(),
        "pairs_mean_to_scaled": rmse(linear_mid, scaled_mid).mean().item(),
        "pairs_mean_norm": midpoint.norm(dim=1).mean().item(),
        "pairs_scaled_mean_norm": (midpoint * 2**.5).norm(dim=1).mean().item(),
    }


@torch.inference_mode()
def analyze(args):
    from torchvision.datasets import MNIST

    torch.set_num_threads(1)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    memory = memory_analysis(args.task2, out)
    config = json.loads((args.checkpoints / "config.json").read_text())
    width = config["latent_dim"]
    model = Generator(width).eval()
    train = MNIST(args.data_dir, train=True, download=True)
    test = MNIST(args.data_dir, train=False, download=True)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(325))
    # The restricted bank tests whether the forward distance can reward a single class.
    ones = order[train.targets[order] == 1][:4096]
    assert len(ones) == 4096
    banks = {"real": train.data[order[:4096]].float() / 255,
             "ones": train.data[ones].float() / 255}
    z = torch.randn(4096, width, generator=torch.Generator().manual_seed(326))
    panel_z = torch.randn(25, width, generator=torch.Generator().manual_seed(324))
    panels = []
    for stage in ("start", "halfway", "final"):
        state = torch.load(args.checkpoints / f"{stage}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        assert all(int(m.num_batches_tracked) == config["checkpoint_steps"][stage]
                   for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d))
        banks[stage] = generate(model, z)
        panels.append(generate(model, panel_z))
    grid_figure(panels, out)
    distances = digit_distances(banks, test.data.float() / 255, test.targets, out)
    endpoints = list(map(int, args.endpoints.read_text().split()))
    paths = interpolation(model, panel_z, panels[-1], endpoints, out)
    metrics = {"memory": memory, "distances": distances, "path": paths}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Saved four figures and the underlying measurements in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task2", type=Path, default=ROOT / "results/part1/task2")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "Part 2/checkpoints")
    parser.add_argument("--endpoints", type=Path, default=ROOT / "results/part2/endpoint_ids.txt")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "Part 2/data/mnist")
    parser.add_argument("--output_dir", type=Path, default=Path("runs/analysis"))
    analyze(parser.parse_args())
