"""Training and evaluation; the legacy recursive distillation is preserved.

Loss ordering and soft cross entropy follow the supplied Any-Precision train.py
and models/losses.py, as reused in mx_triple_scale64_pilot5_v1. Only the
architecture, dataset and agreed optimizer recipe change. See PROTOCOL.md.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F

TRAIN_PRECISIONS = ("E4M3", "E2M3", "E2M1")
EVAL_PRECISIONS = TRAIN_PRECISIONS + ("FP32",)
LOSS_KINDS = ("ce", "soft_ce_teacher_E4M3", "soft_ce_teacher_E2M3")


def soft_cross_entropy(output: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Exact legacy bmm reduction, T=1; teacher must already be detached."""
    if teacher.requires_grad:
        raise ValueError("De distillatieteacher moet detached zijn.")
    log_probability = F.log_softmax(output, dim=1)
    return -torch.bmm(teacher.unsqueeze(1), log_probability.unsqueeze(2)).mean()


def gradient_report(model: torch.nn.Module) -> dict:
    gradients = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.dtype != torch.float32:
            raise ValueError(f"Master is niet FP32: {name}")
        if parameter.grad is None:
            raise ValueError(f"Ontbrekende gradient na de drie passes: {name}")
        if parameter.grad.dtype != torch.float32:
            raise ValueError(f"Gradient is niet FP32: {name}")
        gradients.append(parameter.grad)
    if not gradients:
        raise ValueError("Geen trainbare parameters.")
    # One device synchronisation for the aggregate finite check.
    if not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
        raise FloatingPointError("NaN/Inf in gradients; geen optimizerupdate uitgevoerd.")
    norm = float(torch.stack([g.norm() for g in gradients]).norm())
    if not math.isfinite(norm):
        raise FloatingPointError("Niet-eindige gradientnorm.")
    return {"gradient_tensors": len(gradients), "gradient_l2_norm": norm}


def train_step(model, optimizer, images, targets) -> tuple[list[dict], dict]:
    """Three serial backwards, accumulated gradients, exactly one SGD step."""
    if not model.training:
        raise ValueError("train_step vereist model.train().")
    optimizer.zero_grad(set_to_none=True)
    rows = []
    teacher = None
    with model.shared_source_triplet() as audit:
        for precision, kind in zip(TRAIN_PRECISIONS, LOSS_KINDS):
            model.set_precision(precision)
            output = model(images)
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError(f"NaN/Inf in logits voor {precision}.")
            loss = (F.cross_entropy(output, targets) if teacher is None
                    else soft_cross_entropy(output, teacher))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"NaN/Inf in loss voor {precision}.")
            loss.backward()
            rows.append({
                "precision": precision, "loss_kind": kind,
                "loss_sum": float(loss.detach()) * targets.numel(),
                "correct": int((output.detach().argmax(1) == targets).sum()),
                "num_examples": targets.numel(),
            })
            # Recursive supervision, including E2M3 -> E2M1 (not E4M3 -> both).
            teacher = F.softmax(output.detach(), dim=1)
            del output, loss
    checks = gradient_report(model)
    optimizer.step()
    checks["source_audit"] = dict(audit)
    checks["optimizer_steps"] = 1
    return rows, checks


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(model, optimizer, loader, device, epoch: int,
                log: Callable[[str], None] = print, print_every: int = 50,
                check_callback: Callable[[dict], None] | None = None):
    model.set_precision("E4M3")
    model.train()
    totals = {p: {"loss_sum": 0.0, "correct": 0, "num_examples": 0}
              for p in TRAIN_PRECISIONS}
    _sync(device)
    started = time.perf_counter()
    early_checks = []
    min_gradient_norm, max_gradient_norm = math.inf, 0.0
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        targets = targets.to(device, dtype=torch.long, non_blocking=True)
        rows, checks = train_step(model, optimizer, images, targets)
        norm = checks["gradient_l2_norm"]
        min_gradient_norm, max_gradient_norm = min(min_gradient_norm, norm), max(max_gradient_norm, norm)
        for row in rows:
            total = totals[row["precision"]]
            for field in ("loss_sum", "correct", "num_examples"):
                total[field] += row[field]
        if batch_index <= 3:
            _sync(device)
            record = {"epoch": epoch, "minibatch": batch_index,
                      "elapsed_seconds": time.perf_counter() - started, **checks}
            early_checks.append(record)
            if check_callback:
                check_callback(record)
        if batch_index <= 3 or batch_index % print_every == 0 or batch_index == len(loader):
            _sync(device)
            elapsed = time.perf_counter() - started
            accuracy = " / ".join(f"{p}: {100*v['correct']/v['num_examples']:.2f}%"
                                  for p, v in totals.items())
            eta = elapsed / batch_index * (len(loader) - batch_index)
            log(f"Epoch {epoch}: batch {batch_index}/{len(loader)}; {accuracy}; "
                f"verstreken {elapsed/60:.1f} min; resterend train circa {eta/60:.1f} min")
    _sync(device)
    elapsed = time.perf_counter() - started
    expected = len(loader.dataset)
    rows = []
    for p, kind in zip(TRAIN_PRECISIONS, LOSS_KINDS):
        t = totals[p]
        if t["num_examples"] != expected:
            raise ValueError(f"Onvolledige traindekking: {t['num_examples']}/{expected}.")
        rows.append({"epoch": epoch, "split": "train", "precision": p,
                     "loss": t["loss_sum"] / expected, "loss_kind": kind,
                     "accuracy_pct": 100.0 * t["correct"] / expected,
                     "num_examples": expected})
    return rows, elapsed, {
        "early_minibatches": early_checks, "optimizer_steps": len(loader),
        "min_gradient_l2_norm": min_gradient_norm, "max_gradient_l2_norm": max_gradient_norm,
    }


@torch.no_grad()
def evaluate(model, loader, device, epoch: int,
             log: Callable[[str], None] = print, print_every: int = 100,
             fp32_model=None):
    """Unchanged MX passes; optionally evaluate FP32 on a separate frozen copy.

    Omitting fp32_model retains the original raw-master diagnostic behavior.
    """
    if fp32_model is model:
        raise ValueError("De FP32-evaluatiekopie mag niet het trainingsmodel zijn.")
    if fp32_model is not None and fp32_model.num_classes != model.num_classes:
        raise ValueError("De FP32-kopie heeft een ander aantal uitvoerklassen.")
    was_training, original_precision = model.training, model.precision
    versions = {name: t._version for name, t in model.state_dict(keep_vars=True).items()}
    fp32_previous = None
    if fp32_model is not None:
        fp32_previous = (fp32_model.training, fp32_model.precision)
        fp32_versions = {name: t._version for name, t in fp32_model.state_dict(keep_vars=True).items()}
        fp32_model.eval()
    model.eval()
    totals = {p: {"loss_sum": 0.0, "correct": 0, "num_examples": 0}
              for p in EVAL_PRECISIONS}
    num_classes = model.num_classes
    counts = {p: torch.zeros(num_classes, dtype=torch.int64, device=device) for p in EVAL_PRECISIONS}
    correct_counts = {p: torch.zeros(num_classes, dtype=torch.int64, device=device) for p in EVAL_PRECISIONS}
    supports = torch.zeros(num_classes, dtype=torch.int64, device=device)

    def forward_and_record(images, targets, precision):
        active_model = fp32_model if precision == "FP32" and fp32_model is not None else model
        active_model.set_precision(precision)
        output = active_model(images)
        if not bool(torch.isfinite(output).all()):
            raise FloatingPointError(f"NaN/Inf bij evaluatie van {precision}.")
        loss = F.cross_entropy(output, targets)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"NaN/Inf in evaluatieloss van {precision}.")
        predictions = output.argmax(1)
        is_correct = predictions == targets
        total = totals[precision]
        total["loss_sum"] += float(loss) * targets.numel()
        total["correct"] += int(is_correct.sum())
        total["num_examples"] += targets.numel()
        counts[precision].add_(torch.bincount(predictions, minlength=num_classes))
        correct_counts[precision].add_(torch.bincount(targets[is_correct], minlength=num_classes))

    _sync(device)
    started = time.perf_counter()
    try:
        for i, (images, targets) in enumerate(loader, start=1):
            images = images.to(device, dtype=torch.float32, non_blocking=True)
            targets = targets.to(device, dtype=torch.long, non_blocking=True)
            supports.add_(torch.bincount(targets, minlength=num_classes))
            with model.shared_source_triplet():
                for precision in TRAIN_PRECISIONS:
                    forward_and_record(images, targets, precision)
            forward_and_record(images, targets, "FP32")
            if i == 1 or i % print_every == 0 or i == len(loader):
                log(f"Epoch {epoch}: validatiebatch {i}/{len(loader)}, vier precisies.")
    finally:
        # Restore selection before the training flag; FP32 is evaluation-only.
        model.set_precision(original_precision)
        model.train(was_training)
        if fp32_previous is not None:
            fp32_model.set_precision(fp32_previous[1])
            fp32_model.train(fp32_previous[0])
    if versions != {name: t._version for name, t in model.state_dict(keep_vars=True).items()}:
        raise RuntimeError("Evaluatie heeft model- of BatchNormtoestand gewijzigd.")
    if fp32_model is not None and fp32_versions != {
        name: t._version for name, t in fp32_model.state_dict(keep_vars=True).items()
    }:
        raise RuntimeError("Evaluatie heeft de gekalibreerde FP32-toestand gewijzigd.")
    _sync(device)
    elapsed = time.perf_counter() - started
    rows, prediction_rows = [], []
    expected = len(loader.dataset)
    support = supports.cpu().tolist()
    for p in EVAL_PRECISIONS:
        total = totals[p]
        if total["num_examples"] != expected:
            raise ValueError(f"Onvolledige validatiedekking voor {p}.")
        rows.append({"epoch": epoch, "split": "val", "precision": p,
                     "loss": total["loss_sum"] / expected, "loss_kind": "ce",
                     "accuracy_pct": 100.0 * total["correct"] / expected,
                     "num_examples": expected})
        for c, (n, correct) in enumerate(zip(counts[p].cpu().tolist(), correct_counts[p].cpu().tolist())):
            prediction_rows.append({"epoch": epoch, "precision": p, "class_id": c,
                                    "predicted_count": n, "correct_count": correct,
                                    "support": support[c]})
    return rows, elapsed, prediction_rows
