import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PART_DIR = Path(__file__).resolve().parent


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim

        self.net = nn.Sequential(

            # project latent noise into a higher-dimensional space,
            # then use LeakyReLU to introduce non-linearity,
            # LeakyReLU: f(x) = x if x > 0 else alpha * x, where alpha is a small constant (0.2 here)
            # different from ReLU, which sets all negative values to zero,
            # LeakyReLU allows a small, non-zero gradient when the unit is not active,
            # which can help mitigate the "dying ReLU" problem and improve learning dynamics.
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2),

            # project to an even higher-dimensional space,
            # then normalize each feature using mini-batch statistics
            # and apply a learnable scale and shift,
            # which can help stabilize and accelerate training,
            # then again apply LeakyReLU for non-linearity.
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),

            # this time again the dimension is increased,
            # then followed by the same batch normalization and LeakyReLU non-linearity.
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            # dimension: 512 -> 1024 this time
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),

            # finally, generate one intensity value per pixel, and 28 * 28 pixels in total,
            # then apply a Tanh non-linearity to ensure the output values are in the range [-1, 1].
            nn.Linear(1024, 28 * 28),
            nn.Tanh()
        )

    def forward(self, z):
        # transform latent vectors z into images using the generator network.
        images = self.net(z)

        # reshape the output to have the shape [batch_size, 1, 28, 28],
        # overall, [B, 784] -> [B, 1, 28, 28]
        images = images.reshape(z.size(0), 1, 28, 28)

        return images


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.net = nn.Sequential(

            # extract features from the input image,
            # which is flattened from: [B, 1, 28, 28] -> [B, 784]
            # [B, 784] -> [B, 512]
            nn.Linear(28 * 28, 512),
            nn.LeakyReLU(0.2),

            # learn higher-level feature combinations,
            # that help distinguish real and fake images,
            # so total number of features is reduced from 512 -> 256
            # [B, 512] -> [B, 256]
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            # finally, output a single score for each image,
            # which is the raw classification logit,
            # indicating how likely the image is real or fake.
            # note that sigmoid will be handled by the loss function BCEWithLogitsLoss,
            # so we don't need to apply it here.
            nn.Linear(256, 1),
        )

    def forward(self, img):
        # flatten the input image from [B, 1, 28, 28] to [B, 784],
        # that is, each image is represented as a vector of pixel intensities.
        # also, start_dim=1 keeps the batch dimension intact.
        pixels = img.flatten(start_dim=1)

        # compute the discriminator score for each image in the batch,
        # the output is a single logit per image, indicating how likely the image is real.
        return self.net(pixels)


def train_step(real_imgs, discriminator, generator, optimizer_G, optimizer_D, criterion):
    """Update G once, then update D using the same batch of generated images."""
    optimizer_G.zero_grad(set_to_none=True)
    optimizer_D.zero_grad(set_to_none=True)

    # A frozen D still propagates gradients to its input. Target 1 gives
    # the non-saturating objective -log(sigmoid(D(G(z)))).
    discriminator.requires_grad_(False)
    try:
        z = torch.randn(real_imgs.size(0), generator.latent_dim, device=real_imgs.device)
        fake_imgs = generator(z)
        logits_G = discriminator(fake_imgs)
        loss_G = criterion(logits_G, torch.ones_like(logits_G))
        loss_G.backward()
        optimizer_G.step()
    finally:
        discriminator.requires_grad_(True)

    # Recompute D's logits with trainable weights. Detach G's output so
    # the discriminator cannot backpropagate through the generator again.
    logits_real = discriminator(real_imgs)
    logits_fake = discriminator(fake_imgs.detach())
    loss_real = criterion(logits_real, torch.ones_like(logits_real))
    loss_fake = criterion(logits_fake, torch.zeros_like(logits_fake))
    loss_D = 0.5 * (loss_real + loss_fake)
    loss_D.backward()
    optimizer_D.step()
    return loss_G.detach(), loss_D.detach()


@torch.no_grad()
def save_preview(generator, fixed_z, path):
    """Keep previews comparable without affecting BatchNorm statistics."""
    from torchvision.utils import save_image

    generator.eval()
    try:
        save_image(generator(fixed_z), path, nrow=5, normalize=True, value_range=(-1, 1))
    finally:
        generator.train()


def train(dataloader, discriminator, generator, optimizer_G, optimizer_D, *,
          n_epochs=200, save_interval=500, output_dir=PART_DIR / "checkpoints"):
    device = next(generator.parameters()).device
    generator.train()
    discriminator.train()
    criterion = nn.BCEWithLogitsLoss()
    total_steps = n_epochs * len(dataloader)
    if total_steps < 2:
        raise ValueError("At least two updates are needed for three distinct checkpoints.")
    halfway = (total_steps + 1) // 2

    # Use a separate RNG so preview frequency cannot affect training noise.
    fixed_z = torch.randn(25, generator.latent_dim, generator=torch.Generator().manual_seed(324))
    fixed_z = fixed_z.to(device)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh --output_dir to preserve {output_dir}")
    output_dir.mkdir(parents=True)
    if save_interval:
        (output_dir / "previews").mkdir()
    torch.save(generator.state_dict(), output_dir / "start.pt")
    step = 0
    with (output_dir / "history.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "updates", "loss_G", "loss_D"])
        for epoch in range(1, n_epochs + 1):
            sums = torch.zeros(2, device=device)
            count = 0
            for imgs, _ in dataloader:
                real_imgs = imgs.to(device)
                losses = train_step(real_imgs, discriminator, generator,
                                    optimizer_G, optimizer_D, criterion)
                # Weight the last, possibly smaller, mini-batch by its size.
                sums += torch.stack(losses) * len(real_imgs)
                count += len(real_imgs)
                step += 1
                if step == halfway:
                    torch.save(generator.state_dict(), output_dir / "halfway.pt")
                if save_interval and step % save_interval == 0:
                    save_preview(generator, fixed_z, output_dir / "previews" / f"{step}.png")

            loss_G, loss_D = (sums / count).tolist()
            if not math.isfinite(loss_G) or not math.isfinite(loss_D):
                raise FloatingPointError(f"Non-finite GAN loss at epoch {epoch}")
            writer.writerow([epoch, step, loss_G, loss_D])
            stream.flush()
            print(f"Epoch {epoch}/{n_epochs} | step {step}/{total_steps} | "
                  f"G {loss_G:.4f} | D {loss_D:.4f}", flush=True)

    torch.save(generator.state_dict(), output_dir / "final.pt")
    return {"start": 0, "halfway": halfway, "final": step}


def main(args):
    if args.batch_size < 2 or args.n_epochs < 1 or args.latent_dim < 1:
        raise ValueError("BatchNorm needs batch_size >= 2. Epochs and latent_dim must be positive.")
    if args.save_interval < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Use a nonnegative save_interval and a finite positive learning rate.")

    # Keep the notebook's reference checkpoints intact when rerunning the CLI.
    if args.output_dir is None:
        args.output_dir = PART_DIR / "checkpoints"
        if args.output_dir.exists():
            args.output_dir = PART_DIR / "runs" / datetime.now().strftime("gan_%Y%m%d_%H%M%S_%f")
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh --output_dir to preserve {args.output_dir}")

    from torchvision.datasets import MNIST

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    mnist = MNIST(args.data_dir, train=True, download=True)
    # Convert the uint8 pixels in one operation: [0, 255] -> [-1, 1].
    # This is equivalent to ToTensor followed by Normalize((0.5,), (0.5,)).
    images = mnist.data.unsqueeze(1).float().div_(127.5).sub_(1)
    dataloader = DataLoader(
        TensorDataset(images, mnist.targets), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1),
        # A single sample has no usable mini-batch variance for BatchNorm1d.
        drop_last=len(mnist) % args.batch_size == 1,
    )
    generator = Generator(args.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    print(f"MNIST: {len(mnist)} samples | device: {device} | output: {args.output_dir}")
    steps = train(dataloader, discriminator, generator, optimizer_G, optimizer_D,
                  n_epochs=args.n_epochs, save_interval=args.save_interval,
                  output_dir=args.output_dir)
    settings = {
        "n_epochs": args.n_epochs, "batch_size": args.batch_size, "lr": args.lr,
        "betas": optimizer_G.defaults["betas"], "latent_dim": args.latent_dim,
        "seed": args.seed, "save_interval": args.save_interval, "device": device,
        "torch_version": str(torch.__version__), "train_size": len(mnist),
        "checkpoint_steps": steps,
    }
    (args.output_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_epochs', type=int, default=200,
                        help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='batch size')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='learning rate')
    parser.add_argument('--latent_dim', type=int, default=100,
                        help='dimensionality of the latent space')
    parser.add_argument('--save_interval', type=int, default=500,
                        help='Save a fixed-noise preview every N updates (0 disables previews)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--data_dir', type=Path, default=PART_DIR / 'data' / 'mnist')
    parser.add_argument('--output_dir', type=Path,
                        help='New directory (default: checkpoints, then a fresh folder under runs/)')
    main(parser.parse_args())
