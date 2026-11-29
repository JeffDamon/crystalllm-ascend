"""Train a sharded byte predictor with one expert per rank and fixed hash routing."""

import argparse
import hashlib
import json
import time

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from crystalllm.integration.native import get_training_context
from tiny_lm import TEXT, synchronize


class Exchange(torch.autograd.Function):
    """Exchange packed token rows; autograd sends adjoints back to their origins."""

    @staticmethod
    def forward(context, inputs, training, send, receive):
        context.training, context.send, context.receive = training, send, receive
        output = inputs.new_empty((sum(receive), inputs.shape[1]))
        training.all_to_all_single(output, inputs.contiguous(), output_split_sizes=receive, input_split_sizes=send)
        return output

    @staticmethod
    def backward(context, derivative):
        result = derivative.new_empty((sum(context.send), derivative.shape[1]))
        context.training.all_to_all_single(result, derivative.contiguous(),
                                           output_split_sizes=context.send, input_split_sizes=context.receive)
        return result, None, None, None


class ShardedMoE(nn.Module):
    def __init__(self, width):
        super().__init__()
        # Each logical source owns its embedding and classifier. Each destination
        # owns a distinct expert. No replicated trainable parameters need reducing.
        self.embedding = nn.Embedding(256, width)
        self.expert = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.classifier = nn.Linear(width, 256)

    def forward(self, tokens, order, undo, ctx, send, receive):
        packed = self.embedding(tokens).index_select(0, order)
        incoming = Exchange.apply(packed, ctx, send, receive)
        expert_output = self.expert(incoming)
        returned = Exchange.apply(expert_output, ctx, receive, send)
        return self.classifier(returned.index_select(0, undo))


def route_batch(corpus, rank, world, step, count):
    # A one-byte shard ID prefixes a real text window. Its hash routes at least
    # one token to each expert. Other byte IDs determine nonuniform peer splits.
    offset = (step * world + rank) * count
    text = corpus[(torch.arange(count) + offset) % corpus.numel()]
    tokens = torch.cat((torch.tensor([rank], dtype=torch.long), text[:-1]))
    destination = tokens % world
    order = torch.argsort(destination, stable=True)
    return tokens, text, order, torch.argsort(order), torch.bincount(destination, minlength=world).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--tokens-per-rank", type=int, default=9)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--seed", type=int, default=507)
    args = parser.parse_args()
    if args.tokens_per_rank < 2 or args.width < 1 or not 0 <= args.warmup_steps < args.steps:
        parser.error("require tokens-per-rank >= 2, width >= 1 and 0 <= warmup-steps < steps")
    ctx = get_training_context()
    world = ctx.logical_world_size
    if world > 256:
        parser.error("one-byte shard IDs support up to 256 logical ranks")
    device = torch.device(ctx.device)
    folder = args.output_dir / f"rank_{ctx.rank}"
    folder.mkdir(parents=True, exist_ok=False)
    corpus = torch.frombuffer(bytearray(TEXT), dtype=torch.uint8).to(torch.long)
    torch.manual_seed(args.seed + ctx.rank)
    model = ShardedMoE(args.width).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.8, foreach=False)
    rows = []
    for step in range(args.steps):
        # The small corpus and its rank assignment are public and deterministic.
        # Derive incoming sizes without adding a collective to the training trace.
        plans = [route_batch(corpus, rank, world, step, args.tokens_per_rank) for rank in range(world)]
        tokens, targets, order, undo, send = plans[ctx.rank]
        receive = [plans[peer][4][ctx.rank] for peer in range(world)]
        tokens, targets, order, undo = (item.to(device) for item in (tokens, targets, order, undo))
        with ctx.step():
            synchronize(device)
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens, order, undo, ctx, send, receive)
            local_loss = F.cross_entropy(logits, targets)
            (local_loss / world).backward()
            optimizer.step()
            synchronize(device)
            elapsed_ms = (time.perf_counter() - started) * 1000
        gradients = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).cpu()
        parameters = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu()
        torch.save(gradients, folder / f"gradients_{step}.pt")
        torch.save(parameters, folder / f"parameters_{step}.pt")
        rows.append({"step": step, "local_loss": local_loss.item(), "send": send, "receive": receive,
                     "wall_ms": elapsed_ms})
    config = {k: v for k, v in vars(args).items() if k != "output_dir"}
    config.update(architecture="hash-moe-next-byte-v1", corpus_sha256=hashlib.sha256(TEXT).hexdigest(),
                  learning_rate=0.05, momentum=0.8, loss_scope="local", check_gradients=True)
    report = {"format": 1, "mode": ctx.mode, "rank": ctx.rank, "logical_world_size": world,
              "physical_world_size": ctx.physical_world_size, "torch_version": str(torch.__version__),
              "device_type": device.type, "parameter_count": sum(p.numel() for p in model.parameters()),
              "config": config, "steps": rows}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
