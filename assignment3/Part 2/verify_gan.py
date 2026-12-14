"""Check gradient routing, alternating updates and the three saved GAN states."""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from my_gan import PART_DIR, Discriminator, Generator, train_step


def check_step():
    """Compare a real train_step with explicit softplus losses at identical weights."""
    torch.manual_seed(2026)
    generator, discriminator = Generator(), Discriminator()
    g_params, d_params = tuple(generator.parameters()), tuple(discriminator.parameters())
    assert sum(p.numel() for p in g_params) == 1510032
    assert sum(p.numel() for p in d_params) == 533505
    opt_g, opt_d = [torch.optim.Adam(p, lr=.0002, betas=(.5, .999)) for p in (g_params, d_params)]
    g_ref, d_ref = copy.deepcopy(generator), copy.deepcopy(discriminator)
    real = torch.rand(7, 1, 28, 28) * 2 - 1
    # Replay the same noise in the reference calculation and the actual step.
    with torch.random.fork_rng(devices=[]):
        fake = g_ref(torch.randn(len(real), 100))
        g_loss = F.softplus(-d_ref(fake)).mean()
        d_loss = .5 * (F.softplus(-d_ref(real)).mean() + F.softplus(d_ref(fake.detach())).mean())
        expected_g = torch.autograd.grad(g_loss, tuple(g_ref.parameters()))
        expected_d = torch.autograd.grad(d_loss, tuple(d_ref.parameters()))

    events = []

    def after_g(*_):
        assert all(p.grad is None for p in d_params)
        assert all(torch.equal(p, q) for p, q in zip(d_params, d_ref.parameters()))
        assert any(not torch.equal(p, q) for p, q in zip(g_params, g_ref.parameters()))
        events.append("G")

    opt_g.register_step_post_hook(after_g)
    opt_d.register_step_post_hook(lambda *_: events.append("D"))
    observed = train_step(real, discriminator, generator, opt_g, opt_d,
                          torch.nn.BCEWithLogitsLoss())
    assert events == ["G", "D"] and all(p.requires_grad for p in d_params)
    assert any(not torch.equal(p, q) for p, q in zip(d_params, d_ref.parameters()))
    torch.testing.assert_close(observed, (g_loss, d_loss), rtol=1e-5, atol=1e-6)
    for param, ref in zip(g_params + d_params, expected_g + expected_d, strict=True):
        torch.testing.assert_close(param.grad, ref, rtol=1e-5, atol=1e-6)
    print("Both losses, all parameter gradients and the order of the two updates passed.")


@torch.inference_mode()
def check_saved(folder):
    config = json.loads((folder / "config.json").read_text())
    n, batch = config["train_size"], config["batch_size"]
    steps = n // batch + int(n % batch > 1)
    total = steps * config["n_epochs"]
    expected = {"start": 0, "halfway": (total + 1) // 2, "final": total}
    assert config["checkpoint_steps"] == expected
    with (folder / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == config["n_epochs"]
    for i, row in enumerate(rows, 1):
        assert int(row["epoch"]) == i and int(row["updates"]) == steps * i
        assert all(math.isfinite(float(row[key])) for key in ("loss_G", "loss_D"))

    model = Generator(config["latent_dim"]).eval()
    z = torch.randn(25, config["latent_dim"], generator=torch.Generator().manual_seed(324))
    previous = None
    for name, step in expected.items():
        state = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        counts = [int(m.num_batches_tracked) for m in model.modules()
                  if isinstance(m, torch.nn.BatchNorm1d)]
        assert counts == [step] * 3
        samples = model(z)
        assert samples.shape == (25, 1, 28, 28)
        assert torch.isfinite(samples).all() and samples.abs().max() <= 1
        assert previous is None or not torch.equal(samples, previous)
        torch.testing.assert_close(model(z[:1]), samples[:1], rtol=1e-5, atol=1e-5)
        previous = samples
        print(f"{name}: {step:,} updates, 25 finite images, matching BatchNorm counters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=PART_DIR / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_step()
    check_saved(args.checkpoints)
