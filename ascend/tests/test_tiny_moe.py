"""Compare distributed expert gradients to a single-process autograd oracle."""
from pathlib import Path
import os
import socket
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "ascend" / "examples"


def _worker(rank, port, root):
    from crystalllm.entry.native import main

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      LOCAL_RANK=str(rank), WORLD_SIZE="3", USE_LIBUV="0")
    torch.set_num_threads(1)
    main(["baseline", "--backend", "gloo", "--collectives", "mixed", "--train-script-path", str(EXAMPLES / "tiny_moe.py"),
          "--", "--output-dir", str(root), "--steps", "2", "--warmup-steps", "0", "--width", "4"])


def test_distributed_token_exchange_matches_unsharded_autograd(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "crystalllm" / "src"))
    monkeypatch.syspath_prepend(str(ROOT / "ascend"))
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from tiny_moe import ShardedMoE, TEXT, route_batch

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(port, tmp_path), nprocs=3)

    models = []
    optimizers = []
    for rank in range(3):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(507 + rank)
            model = ShardedMoE(4)
        models.append(model)
        optimizers.append(torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.8, foreach=False))
    corpus = torch.tensor(list(TEXT), dtype=torch.long)
    for step in range(2):
        local_losses = []
        for rank, model in enumerate(models):
            optimizers[rank].zero_grad(set_to_none=True)
            tokens, targets, *_ = route_batch(corpus, rank, 3, step, 9)
            embedded = model.embedding(tokens)
            # Route each token directly to its logical expert. One graph spans
            # all sources and experts; no custom exchange or split list is used.
            outputs = torch.stack([models[token.item() % 3].expert(row) for token, row in zip(tokens, embedded)])
            logits = model.classifier(outputs)
            local_losses.append(torch.nn.functional.cross_entropy(logits, targets))
        torch.stack(local_losses).mean().backward()
        for rank, (model, optimizer) in enumerate(zip(models, optimizers)):
            optimizer.step()
            for field, values in (
                ("parameters", [p.detach() for p in model.parameters()]),
                ("gradients", [p.grad for p in model.parameters()]),
            ):
                actual = torch.load(tmp_path / f"rank_{rank}" / f"{field}_{step}.pt", weights_only=True)
                torch.testing.assert_close(actual, torch.cat([v.reshape(-1) for v in values]), rtol=1e-5, atol=1e-6)
