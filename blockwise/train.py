"""Run with python -m blockwise.train from the repository root."""

import argparse

import torch
from torch import nn

from blockwise.loss import blockwise_loss


def train_step(encoder, optimizer, views, block_size, **loss_options):
    """Each view is a batch of the same samples in the same order."""
    encoder.train()
    optimizer.zero_grad()
    embeddings = torch.stack([encoder(view) for view in views])
    loss = blockwise_loss(embeddings, block_size, **loss_options)
    loss.backward()
    optimizer.step()
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description="Train on pairs of noisy synthetic vectors.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--covariance-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2 or args.embedding_dim < 1:
        parser.error("steps and embedding dimension must be positive and batch size at least two")

    torch.manual_seed(args.seed)
    encoder = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, args.embedding_dim))
    encoder.to(args.device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)

    for step in range(1, args.steps + 1):
        samples = torch.randn(args.batch_size, 32, device=args.device)
        views = [samples + 0.1 * torch.randn_like(samples) for _ in range(2)]
        loss = train_step(
            encoder, optimizer, views, args.block_size,
            covariance_weight=args.covariance_weight,
        )
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"step {step:4d}  loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
