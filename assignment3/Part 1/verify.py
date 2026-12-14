"""Check the explicit LSTM equations, saved metrics and optional CPU replay."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import torch

from dataset import PalindromeDataset
from lstm import LSTM
from train import evaluate, main, make_loaders


def reference_logits(model, x):
    """Apply each gate's individual weight rows at each time step."""
    h = x.new_zeros(len(x), model.hidden_dim)
    c = torch.zeros_like(h)
    for xt in x.unbind(dim=1):
        terms = []
        for gate in range(4):
            rows = slice(gate * model.hidden_dim, (gate + 1) * model.hidden_dim)
            terms.append(
                xt @ model.x_to_gates.weight[rows].T
                + h @ model.h_to_gates.weight[rows].T
                + model.x_to_gates.bias[rows]
            )
        g, i, f, o = terms
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
    return h @ model.readout.weight.T + model.readout.bias


def check_dataset():
    """Cover both parities, leading zeros and the two supported input encodings."""
    for length in (5, 6):
        scalar = PalindromeDataset(length - 1, 1000, seed=42)
        one_hot = PalindromeDataset(length - 1, 1000, one_hot=True, seed=42)
        assert sorted(scalar.data.tolist()) == list(range(1000))
        for i, prefix in enumerate(scalar.data):
            left = f"{prefix:03d}"
            full = left + (left[-2::-1] if length == 5 else left[::-1])
            x, label = scalar[i]
            encoded, target = one_hot[i]
            assert x.shape == (length - 1, 1) and encoded.shape == (length - 1, 10)
            assert x[:, 0].tolist() == [int(c) for c in full[:-1]]
            assert label == target == int(full[-1])
            expected = torch.nn.functional.one_hot(torch.tensor(x[:, 0]).long(), 10)
            assert torch.equal(torch.from_numpy(encoded), expected.float())
    print("All length-5 and length-6 palindromes and their targets passed.")


def check_recurrence():
    torch.manual_seed(324)
    for batch, steps, features, hidden in [(1, 1, 1, 3), (8, 5, 1, 16), (2, 7, 10, 4)]:
        model = LSTM(steps, features, hidden, 10).double()
        x = torch.randn(batch, steps, features, dtype=torch.float64, requires_grad=True)
        actual = model(x)
        expected = reference_logits(model, x)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        # One shared upstream gradient probes the input and every parameter.
        upstream = torch.randn_like(actual)
        variables = (x, *model.parameters())
        grads = torch.autograd.grad(actual, variables, upstream)
        reference = torch.autograd.grad(expected, variables, upstream)
        for grad, target in zip(grads, reference):
            torch.testing.assert_close(grad, target, atol=1e-12, rtol=1e-12)
    print("Three float64 forward and gradient comparisons passed.")

    # Central differences provide a second check independent of the reference
    # recurrence. A tiny network keeps testing every weight inexpensive.
    tiny = LSTM(3, 1, 2, 10).double()
    x = torch.randn(1, 3, 1, dtype=torch.float64, requires_grad=True)
    params = dict(tiny.named_parameters())

    def loss(inputs, *weights):
        logits = torch.func.functional_call(tiny, dict(zip(params, weights)), (inputs,))
        return torch.nn.functional.cross_entropy(logits, torch.tensor([3]))

    torch.autograd.gradcheck(loss, (x, *params.values()), eps=1e-6, atol=1e-5, rtol=1e-3)
    print("Finite differences passed for the input and every learnable scalar.")


def check_run(run_dir, config):
    train_loader, val_loader = make_loaders(config)
    train_set, val_set = train_loader.dataset, val_loader.dataset
    prefixes = train_set.dataset.data
    assert len(train_set) == config.train_size and len(val_set) == config.val_size
    assert len(set(prefixes)) == len(prefixes)
    assert set(train_set.indices).isdisjoint(val_set.indices)
    assert len(train_set) + len(val_set) == len(prefixes)

    with (run_dir / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["epoch"]) for row in rows] == list(range(1, config.max_epoch + 1))
    assert all(math.isfinite(float(value)) for row in rows for value in row.values())
    best = min(rows, key=lambda row: float(row["val_loss"]))
    model = LSTM(config.input_length, config.input_dim, config.num_hidden, config.num_classes)
    assert sum(p.numel() for p in model.parameters()) == config.parameters
    for name, row in [("best.pt", best), ("last.pt", rows[-1])]:
        state = torch.load(run_dir / name, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        loss, acc = evaluate(model, val_loader, torch.nn.CrossEntropyLoss(), "cpu", config)
        assert math.isclose(loss, float(row["val_loss"]), abs_tol=1e-6, rel_tol=1e-5)
        assert math.isclose(acc, float(row["val_acc"]), abs_tol=1e-7)
        print(f"{name} | epoch {row['epoch']} | loss {loss:.8f} | accuracy {acc:.2%}")


def replay(run_dir, config):
    """Recreate the full CPU run in a temporary directory and compare all epochs."""
    if config.device != "cpu":
        raise ValueError("Exact replay is intended for a run from the same CPU environment.")
    with tempfile.TemporaryDirectory() as tmp:
        config.output_dir = str(Path(tmp) / "repeat")
        repeat = main(config)
        assert (run_dir / "history.csv").read_bytes() == (repeat / "history.csv").read_bytes()
        for name in ("best.pt", "last.pt"):
            original = torch.load(run_dir / name, map_location="cpu", weights_only=True)
            rebuilt = torch.load(repeat / name, map_location="cpu", weights_only=True)
            torch.testing.assert_close(original, rebuilt, rtol=0, atol=0)
    print("Exact replay passed for every history row and both sets of weights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--replay", action="store_true", help="Repeat the entire CPU run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = argparse.Namespace(**json.loads((args.run_dir / "config.json").read_text()))
    check_dataset()
    check_recurrence()
    check_run(args.run_dir, config)
    if args.replay:
        replay(args.run_dir, config)
