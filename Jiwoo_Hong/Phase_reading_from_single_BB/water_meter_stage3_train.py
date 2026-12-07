"""Train and evaluate the shared ResNet-18 and Transformer on register crops."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchvision
from PIL import __version__ as pillow_version

from water_meter_stage3_dataset import extract_dataset, make_loaders
from water_meter_stage3_model import PRETRAINED_WEIGHTS, WaterMeterRecognizer, recognition_loss

SELECTION_METRIC = "register_accuracy"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, max_batches=None, report_every=0):
    training = optimizer is not None
    model.train(training)
    total_loss_weighted = 0.0
    total_digits = correct_digits = 0
    total_registers = correct_registers = 0
    half_total = half_correct = 0
    batches = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        half_mask = batch["half_word"].to(device, non_blocking=True).bool()
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images, mask)
            loss = recognition_loss(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            is_correct = (logits.argmax(dim=-1) == labels) & mask
            register_correct = (is_correct | ~mask).all(dim=1)
            counts = torch.stack((
                mask.sum(), is_correct.sum(), register_correct.sum(),
                half_mask.sum(), (register_correct & half_mask).sum(),
            )).tolist()
            digits, right_digits, right_registers, half_count, right_half = counts
            total_loss_weighted += float(loss.item()) * digits
            total_digits += digits
            correct_digits += right_digits
            total_registers += mask.size(0)
            correct_registers += right_registers
            half_total += half_count
            half_correct += right_half
        batches += 1
        if report_every and batches % report_every == 0:
            print(f"  Training batch {batches}/{len(loader)}", flush=True)
        if max_batches is not None and batches >= max_batches:
            break

    if not batches:
        raise ValueError("No batches processed")
    return {
        "loss": total_loss_weighted / total_digits,
        "digit_accuracy": correct_digits / total_digits,
        "correct_digit_count": correct_digits,
        "digit_count": total_digits,
        "register_accuracy": correct_registers / total_registers,
        "correct_register_count": correct_registers,
        "register_count": total_registers,
        "half_word_register_accuracy": half_correct / half_total if half_total else None,
        "correct_half_word_register_count": half_correct,
        "half_word_register_count": half_total,
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def benchmark_latency(model, dataset, device, warmup, samples, seed):
    """Measure batch-one model forward and digit decoding with preloaded inputs."""
    model.eval()
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(len(dataset), samples))
    examples = [dataset[index]["images"].unsqueeze(0).to(device) for index in indices]
    # Warm up both five- and six-digit tensor shapes when both are represented.
    by_length = {example.size(1): example for example in examples}
    for example in by_length.values():
        for _ in range(warmup):
            model(example).argmax(dim=-1)
    synchronize(device)
    timings = []
    for example in examples:
        start = time.perf_counter()
        model(example).argmax(dim=-1)
        synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    return {
        "scope": "register crops on device through decoded digit tensor",
        "batch_size": 1,
        "device": str(device),
        "warmup_per_digit_count": warmup,
        "sample_count": len(timings),
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "p95_ms": float(np.quantile(timings, 0.95)),
    }


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_and_evaluate(args, root, device):
    loaders = make_loaders(
        root, batch_size=args.batch_size, num_workers=args.num_workers,
        seed=args.seed, pin_memory=device.type == "cuda",
    )
    source_folder = Path(__file__).resolve().parent
    config = {
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "archive_sha256": sha256(args.archive) if args.archive else None,
        "split_sha256": {name: sha256(root / f"{name}.json") for name in loaders},
        "split_registers": {name: len(loader.dataset) for name, loader in loaders.items()},
        "source_sha256": {file.name: sha256(file) for file in
                          sorted(source_folder.glob("water_meter_stage3_*.py"))},
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda"
        else platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "selection_metric": SELECTION_METRIC,
        "initial_weights": PRETRAINED_WEIGHTS.name if not args.no_pretrained and not args.eval_only else None,
        "debug_batch_limit": args.max_batches,
    }
    write_json(args.output / "config.json", config)
    print(f"Device: {device} | registers: {config['split_registers']}", flush=True)

    model = WaterMeterRecognizer(pretrained=config["initial_weights"] is not None).to(device)
    checkpoint = args.eval_only or args.output / "best_model.pt"
    if not args.eval_only:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best_accuracy = -1.0
        bad_epochs = 0
        history = []
        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch:02d}/{args.epochs:02d}", flush=True)
            train_stats = run_epoch(
                model, loaders["train"], device, optimizer=optimizer,
                max_batches=args.max_batches, report_every=args.report_every,
            )
            val_stats = run_epoch(model, loaders["val"], device, max_batches=args.max_batches)
            history.append({
                "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                "train": train_stats, "val": val_stats,
            })
            scheduler.step()
            print(
                f"Train loss {train_stats['loss']:.4f}, digit accuracy {train_stats['digit_accuracy']:.4f}"
                f" | Val loss {val_stats['loss']:.4f}, digit accuracy {val_stats['digit_accuracy']:.4f},"
                f" register accuracy {val_stats['register_accuracy']:.4f}",
                flush=True,
            )
            if val_stats[SELECTION_METRIC] > best_accuracy:
                best_accuracy = val_stats[SELECTION_METRIC]
                bad_epochs = 0
                temporary = checkpoint.with_suffix(".pt.tmp")
                torch.save({
                    "model": model.state_dict(), "epoch": epoch, "val": val_stats,
                    "pretrained": not args.no_pretrained, "initial_weights": config["initial_weights"],
                }, temporary)
                temporary.replace(checkpoint)
            else:
                bad_epochs += 1
            write_json(args.output / "history.json", history)
            if bad_epochs >= args.patience:
                print("Early stopping after no improvement in validation register accuracy", flush=True)
                break

    # Reload the selected checkpoint before the first test model pass.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if not args.eval_only:
        test_registers = len(loaders["test"].dataset)
        print(f"Evaluating checkpoint from epoch {state['epoch']} on {test_registers} test registers", flush=True)
    test_stats = run_epoch(model, loaders["test"], device, max_batches=args.max_batches)
    test_stats.update({
        "checkpoint_epoch": state["epoch"],
        "checkpoint_validation_register_accuracy": state["val"][SELECTION_METRIC],
        "checkpoint_initial_weights": state.get("initial_weights"),
        "checkpoint_sha256": sha256(checkpoint),
        "debug_batch_limit": args.max_batches,
        "latency": benchmark_latency(
            model, loaders["test"].dataset, device, args.latency_warmup, args.latency_samples, args.seed
        ),
    })
    write_json(args.output / "test_metrics.json", test_stats)
    print(json.dumps(test_stats, indent=2), flush=True)
    print(f"Artifacts saved in {args.output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="Extracted dataset directory containing train.json")
    inputs.add_argument("--archive", type=Path, help="Original stage_recognition_shared_dataset.zip")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "runs" / "baseline")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-samples", type=int, default=100)
    parser.add_argument("--report-every", type=int, default=0, help="Print progress every N training batches")
    parser.add_argument("--max-batches", type=int, help="Debug only: limit training and scoring batches")
    parser.add_argument("--no-pretrained", action="store_true", help="Debug only: initialize random weights")
    parser.add_argument("--eval-only", type=Path, help="Load checkpoint and score the test split")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.patience, args.threads,
           args.latency_warmup, args.latency_samples) < 1:
        parser.error("epochs, batch-size, patience, threads and latency counts must be positive")
    if min(args.num_workers, args.report_every, args.weight_decay) < 0 or args.lr <= 0:
        parser.error("workers, report interval and weight decay must be nonnegative and lr positive")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("max-batches must be positive")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    has_cuda, has_mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    available = {"cuda": has_cuda, "mps": has_mps, "cpu": True}
    selected = next(name for name, usable in available.items() if usable) if args.device == "auto" else args.device
    if not available[selected]:
        parser.error(f"Requested device {selected} is unavailable")
    device = torch.device(selected)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(device.type != "mps")
    set_seed(args.seed)

    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists. Use a new run directory: {args.output}")

    if args.archive:
        with TemporaryDirectory(prefix="water-meter-stage3-") as scratch:
            print(f"Extracting {args.archive.name}", flush=True)
            root = extract_dataset(args.archive, Path(scratch))
            train_and_evaluate(args, root, device)
    else:
        train_and_evaluate(args, args.data, device)


if __name__ == "__main__":
    main()
