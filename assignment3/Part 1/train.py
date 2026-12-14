from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import csv
import json
import math
import platform
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from dataset import PalindromeDataset
from lstm import LSTM
from utils import AverageMeter, accuracy


def train(model, data_loader, optimizer, criterion, device, config):
    """Return sample-weighted metrics from the forward passes before each update."""
    model.train()
    losses = AverageMeter("Loss")
    accuracies = AverageMeter("Accuracy")

    for batch_inputs, batch_targets in data_loader:
        batch_inputs = batch_inputs.to(device) # [B, T_in, input_dim]
        batch_targets = batch_targets.to(device) # [B], the target digit for each sequence

        # Gradients accumulate across backward calls unless cleared here.
        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_inputs) # [B, num_classes] = [B, 10]
        # the LSTM model returns the ten final-step logits for each sequence in the batch.

        loss = criterion(logits, batch_targets)
        # compute the loss between the predicted logits and the true targets, using the cross-entropy.

        # Backpropagate through the unrolled recurrence. Clip the combined
        # gradient norm before RMSprop reads the gradients for this update.
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.max_norm, error_if_nonfinite=True
        )

        optimizer.step()
        # update the model parameters using the computed gradients.

        n = batch_targets.size(0) # number of samples in the batch

        losses.update(loss.item(), n)
        # update the average loss with the current batch's loss and number of samples.

        accuracies.update(accuracy(logits, batch_targets), n)
        # update the average accuracy with the current batch's accuracy and number of samples.

    return losses.avg, accuracies.avg


@torch.no_grad()
def evaluate(model, data_loader, criterion, device, config):
    """Evaluate a single, fixed set of weights on all validation samples."""
    model.eval()

    losses = AverageMeter("Loss") # compute the average loss over the validation set
    accuracies = AverageMeter("Accuracy") # compute the average accuracy over the validation set

    for batch_inputs, batch_targets in data_loader:
        batch_inputs = batch_inputs.to(device) # [B, T_in, input_dim]
        batch_targets = batch_targets.to(device) # [B], the target digit for each sequence

        logits = model(batch_inputs) # [B, num_classes] = [B, 10]

        loss = criterion(logits, batch_targets)

        n = batch_targets.size(0) # number of samples in the batch
        losses.update(loss.item(), n)
        accuracies.update(accuracy(logits, batch_targets), n)

    return losses.avg, accuracies.avg


def make_loaders(config):
    """Sample unique palindromes once, then partition them without overlap."""
    if config.input_dim not in (1, 10) or config.num_classes != 10:
        raise ValueError("Use 1 scalar or 10 one-hot features and 10 digit classes.")
    if config.input_length < 1 or config.data_size < 2 or config.batch_size < 1:
        raise ValueError("Use positive input length and batch size, and at least two samples.")
    if not 0 < config.portion_train < 1:
        raise ValueError("portion_train must lie strictly between 0 and 1.")

    dataset = PalindromeDataset(
        input_length=config.input_length,
        total_len=config.data_size,
        one_hot=config.input_dim == 10,
        seed=config.seed,
    )
    # The dataset caps its size at the number of distinct palindromes.
    n_train = int(len(dataset) * config.portion_train)
    n_val = len(dataset) - n_train
    if min(n_train, n_val) == 0:
        raise ValueError("The chosen fraction leaves an empty training or validation set.")

    # Separate RNGs keep the split and minibatch order independent of the
    # number of random draws consumed by model initialization.
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(config.seed)
    )
    train_loader = DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(config.seed + 1),
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader


def main(config):
    if config.max_epoch < 1 or config.num_hidden < 1 or config.seed < 0:
        raise ValueError("Use positive epochs and hidden size, and a nonnegative seed.")
    if not all(math.isfinite(v) and v > 0 for v in (config.learning_rate, config.max_norm)):
        raise ValueError("learning_rate and max_norm must be finite and positive.")
    if config.lr_patience < 0:
        raise ValueError("lr_patience must be nonnegative.")

    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # Small recurrent matrix products run efficiently on one CPU thread.
        torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    train_loader, val_loader = make_loaders(config)
    model = LSTM(config.input_length, config.input_dim, config.num_hidden,
                 config.num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=config.learning_rate)
    # The default experiment keeps the learning rate fixed. A plateau
    # schedule can be enabled explicitly for longer sequences.
    scheduler = None
    if config.lr_patience:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=config.lr_patience
        )

    if config.output_dir:
        run_dir = Path(config.output_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(__file__).resolve().parent / "runs"
        root.mkdir(exist_ok=True)
        prefix = f"T{config.input_length + 1}_seed{config.seed}_"
        run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=root))

    settings = {key: value for key, value in vars(config).items() if key != "output_dir"}
    settings.update(
        device=device, train_size=len(train_loader.dataset), val_size=len(val_loader.dataset),
        parameters=sum(p.numel() for p in model.parameters()),
        python_version=platform.python_version(), torch_version=str(torch.__version__),
        numpy_version=np.__version__,
    )
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Device: {device} | train: {settings['train_size']} | val: {settings['val_size']}")
    print(f"Run directory: {run_dir}")

    best_loss = math.inf
    with (run_dir / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"])
        for epoch in range(1, config.max_epoch + 1):
            # Capture the rate used for this epoch before the scheduler changes it.
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train(
                model, train_loader, optimizer, criterion, device, config
            )
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, config)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), run_dir / "best.pt")
            if scheduler is not None:
                scheduler.step(val_loss)

            writer.writerow([epoch, lr, train_loss, train_acc, val_loss, val_acc])
            stream.flush()
            print(f"Epoch {epoch:3d}/{config.max_epoch} | lr {lr:.3g} | "
                  f"train {train_loss:.4f} / {train_acc:.2%} | "
                  f"val {val_loss:.4f} / {val_acc:.2%}")

    torch.save(model.state_dict(), run_dir / "last.pt")
    print(f"Best validation loss: {best_loss:.6f} at epoch {best_epoch}")
    return run_dir


if __name__ == "__main__":

    # Parse training configuration
    parser = argparse.ArgumentParser()

    # Model params
    parser.add_argument('--input_length', type=int, default=19,
                        help='Length of an input sequence')
    parser.add_argument('--input_dim', type=int, default=1,
                        help='Dimensionality of input sequence')
    parser.add_argument('--num_classes', type=int, default=10,
                        help='Dimensionality of output sequence')
    parser.add_argument('--num_hidden', type=int, default=128,
                        help='Number of hidden units in the model')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Number of examples to process in a batch')
    parser.add_argument('--learning_rate', type=float,
                        default=0.001, help='Learning rate')
    parser.add_argument('--max_epoch', type=int,
                        default=100, help='Number of epochs to run for')
    parser.add_argument('--max_norm', type=float, default=10.0)
    parser.add_argument('--data_size', type=int,
                        default=100000, help='Size of the total dataset')
    parser.add_argument('--portion_train', type=float, default=0.8,
                        help='Portion of the total dataset used for training')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed for sampling, splitting, shuffling and initialization')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto',
                        help='Select CUDA when available, otherwise CPU, or specify a device')
    parser.add_argument('--lr_patience', type=int, default=0,
                        help='Plateau scheduler patience in epochs (0 keeps the rate fixed)')
    parser.add_argument('--output_dir', help='New run directory (default: unique folder under runs/)')

    config = parser.parse_args()
    # Train the model
    main(config)
