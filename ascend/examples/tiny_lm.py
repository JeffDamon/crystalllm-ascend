"""Train a byte-level causal Transformer under the CrystalLLM native launcher."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from crystalllm.integration.native import get_training_context


TEXT = b"""The observatory opens at sunset. A small team rolls the telescope
onto its track and waits for the sky to grow dark. Each observer writes down
the time, the weather and the name of a star. On a clear night the notebook
fills quickly. Light from two nearby stars reaches the mirror at different
angles, leaving two points in the image. In the morning another team reads
the notebook, checks the images and compares them with earlier observations.
"""


class TinyLM(nn.Module):
    def __init__(self, length, width, heads):
        super().__init__()
        self.heads = heads
        self.tokens = nn.Embedding(256, width)
        self.positions = nn.Parameter(torch.randn(length, width) * 0.02)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, 256, bias=False)
        self.register_buffer("causal_mask", torch.ones(length, length, dtype=torch.bool).triu(1))

    def forward(self, tokens):
        x = self.tokens(tokens) + self.positions
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) * ((width // self.heads) ** -0.5)
        weights = scores.masked_fill(self.causal_mask, -1e4).softmax(dim=-1)
        attention = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.project(attention)
        x = x + self.mlp(self.norm2(x))
        return self.lm_head(self.final_norm(x))


def batches(corpus, args, rank, world_size, step, microbatch, device):
    # Index samples by logical rank so a sandbox sees the same text after shrinking.
    first = (((step * args.accum_steps + microbatch) * world_size + rank) * args.batch_size)
    offsets = torch.arange(first, first + args.batch_size) * args.seq_len
    indices = (offsets[:, None] + torch.arange(args.seq_len + 1)) % corpus.numel()
    data = corpus[indices].to(device)
    return data[:, :-1].contiguous(), data[:, 1:].contiguous()


def synchronize(device):
    if device.type == "npu":
        torch.npu.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, help="optional byte-level training corpus")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=193)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accum_steps, args.seq_len, args.width, args.heads) < 1:
        parser.error("all model and iteration dimensions must be positive")
    if args.width % args.heads or not 0 <= args.warmup_steps < args.steps:
        parser.error("width must be divisible by heads and 0 <= warmup-steps < steps")

    ctx = get_training_context()
    device = torch.device(ctx.device)
    folder = args.output_dir / f"rank_{ctx.rank}"
    folder.mkdir(parents=True, exist_ok=False)
    payload = args.corpus.read_bytes() if args.corpus else TEXT
    if not payload:
        raise ValueError("empty text corpus")
    corpus = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(torch.long)
    torch.manual_seed(args.seed)
    model = TinyLM(args.seq_len, args.width, args.heads).to(device)
    parameters = tuple(model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=0.03, momentum=0.8, foreach=False)
    rows = []
    for step in range(args.steps):
        with ctx.step():
            synchronize(device)
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros(1, dtype=torch.float32, device=device)
            for microbatch in range(args.accum_steps):
                inputs, targets = batches(corpus, args, ctx.rank, ctx.logical_world_size, step, microbatch, device)
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1)) / args.accum_steps
                loss.backward()
                local_loss.add_(loss.detach())

            gradient = torch.cat([p.grad.reshape(-1) for p in parameters])
            ctx.all_reduce(gradient)
            gradient.div_(ctx.logical_world_size)
            for p, averaged in zip(parameters, gradient.split([p.numel() for p in parameters])):
                p.grad.copy_(averaged.view_as(p))
            optimizer.step()
            global_loss = local_loss.clone()
            ctx.all_reduce(global_loss)
            global_loss.div_(ctx.logical_world_size)
            synchronize(device)
            elapsed_ms = (time.perf_counter() - started) * 1_000
        # Snapshot all updated weights outside the timed region for an independent comparison.
        snapshot = torch.cat([p.detach().reshape(-1) for p in parameters]).cpu()
        torch.save(snapshot, folder / f"parameters_{step}.pt")
        rows.append({"step": step, "local_loss": local_loss.item(), "global_loss": global_loss.item(),
                     "wall_ms": elapsed_ms})

    config = {k: v for k, v in vars(args).items() if k not in {"corpus", "output_dir"}}
    config.update(corpus_sha256=hashlib.sha256(payload).hexdigest(), architecture="causal-byte-lm-v1",
                  learning_rate=0.03, momentum=0.8)
    report = {"format": 1, "mode": ctx.mode, "device_type": device.type, "torch_version": str(torch.__version__),
              "logical_world_size": ctx.logical_world_size, "physical_world_size": ctx.physical_world_size,
              "rank": ctx.rank, "parameter_count": sum(p.numel() for p in parameters), "config": config, "steps": rows}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
