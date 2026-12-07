"""Post-hoc weight/BatchNorm interventions; never optimize model parameters."""
from __future__ import annotations

import hashlib
import math
import random
import time

import torch
import torch.nn.functional as F

from mxpilot.model import MXConv2d, PrecisionBatchNorm2d, ResNet18MX
from mxpilot.quantization import MXWeightQuantizer, effective_reference_weight


VARIANTS = (
    ("E4M3_saved", "e4m3", "saved"),
    ("FP32_raw_saved", "raw", "saved"),
    ("FP32_G_saved", "effective", "saved"),
    ("FP32_raw_calibrated", "raw", "calibrated"),
    ("FP32_G_calibrated", "effective", "calibrated"),
)
METRIC_FIELDS = (
    "variant", "weight_mode", "bn_mode", "num_examples", "correct", "accuracy_pct",
    "ce_loss", "classes_predicted", "dominant_class_id", "dominant_share_pct",
    "mean_top1_probability", "max_abs_logit", "eval_seconds",
)
PREDICTION_FIELDS = ("variant", "class_id", "predicted_count", "correct_count", "support")
PROBE_FIELDS = (
    "variant", "layer", "input_rms", "running_mean_rms", "running_var_mean",
    "mean_shift_in_running_std", "variance_ratio_mean", "output_rms", "output_abs_max",
)


class EffectiveFP32Quantizer(MXWeightQuantizer):
    """Use exactly the pilot's G(W), with no low-precision conversion."""

    def forward(self, weight, precision):
        if precision != "FP32" or self.training or self._cycle_active:
            raise RuntimeError("G(W)-diagnose is uitsluitend FP32-evaluatie buiten een MX-cyclus.")
        return effective_reference_weight(weight)


def configure_weight_mode(model, mode):
    if mode not in {"e4m3", "raw", "effective"}:
        raise ValueError(f"Onbekende gewichtsroute: {mode}")
    for module in model.modules():
        if isinstance(module, MXConv2d):
            module.quantizer = EffectiveFP32Quantizer() if mode == "effective" else MXWeightQuantizer()
    model.eval()
    model.set_precision("E4M3" if mode == "e4m3" else "FP32")
    model.requires_grad_(False)
    model._diagnostic_weight_mode = mode
    return model


def build_variant(model_state, mode, device, model_factory=None):
    model = (model_factory or (lambda: ResNet18MX(num_classes=200)))()
    model.load_state_dict(model_state, strict=True)
    return configure_weight_mode(model.to(device=device, dtype=torch.float32), mode)


def snapshot_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update((name + "\n" + str(tensor.dtype) + "\n" + str(tuple(tensor.shape)) + "\n").encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def check_state_unchanged(before, model):
    after = model.state_dict()
    if before.keys() != after.keys():
        raise RuntimeError("De modelstructuur is gewijzigd tijdens evaluatie.")
    changed = [name for name, tensor in before.items() if not torch.equal(tensor, after[name].detach().cpu())]
    if changed:
        raise RuntimeError("Modeltoestand gewijzigd tijdens evaluatie: " + ", ".join(changed[:5]))


def select_calibration_indices(dataset, per_class, seed):
    if getattr(dataset, "split", None) != "train" or getattr(dataset, "augment", True):
        raise ValueError("Kalibratie vereist uitsluitend de trainingssplit zonder augmentatie.")
    if type(per_class) is not int or per_class < 1:
        raise ValueError("Het aantal kalibratiebeelden per klasse moet positief zijn.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Ongeldige kalibratieseed.")
    groups = [[] for _ in dataset.classes]
    if not groups or len(dataset.targets) != len(dataset):
        raise ValueError("Ongeldige kalibratiedataset.")
    for index, label in enumerate(dataset.targets):
        if type(label) is not int or not 0 <= label < len(groups):
            raise ValueError("Ongeldig klasselabel in de kalibratiedataset.")
        groups[label].append(index)
    rng = random.Random(seed)
    selected = []
    for group in groups:
        if len(group) < per_class:
            raise ValueError("Onvoldoende trainingsbeelden voor de gebalanceerde kalibratie.")
        selected.extend(rng.sample(group, per_class))
    rng.shuffle(selected)  # Prevent batches sorted by class.
    return selected


def _active_banks(model):
    return [(name, module.active_bank) for name, module in model.named_modules()
            if isinstance(module, PrecisionBatchNorm2d)]


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def calibrate_bn(model, loader, device, log=lambda message: None):
    """Re-estimate E4 BN statistics on a fresh diagnostic model copy.

    All parent modules stay in eval. Only the active inner BatchNorm modules
    use training batch statistics. Mean and unbiased minibatch variance are
    averaged with sample-count weights, including a partial final batch.
    This is a finite-sample BN calibration, not exact pooled dataset variance.
    """
    if getattr(model, "precision", None) != "FP32":
        raise ValueError("Deze kalibratie is alleen voor de raw/G FP32-varianten.")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Alle modelparameters moeten bevroren zijn vóór BN-kalibratie.")
    model.eval()
    banks = _active_banks(model)
    if not banks:
        raise ValueError("Geen BatchNorm-banken om te kalibreren.")
    before = snapshot_state(model)
    momenta = [bank.momentum for _, bank in banks]
    allowed = {f"{name}.banks.E4M3.{field}" for name, _ in banks
               for field in ("running_mean", "running_var", "num_batches_tracked")}
    seen = batches = 0
    _sync(device)
    started = time.perf_counter()
    try:
        for _, bank in banks:
            bank.reset_running_stats()
            bank.train(True)
        for batch in loader:
            images = batch[0].to(device=device, dtype=torch.float32, non_blocking=True)
            count = images.shape[0]
            if count < 1:
                raise ValueError("Lege kalibratiebatch.")
            momentum = count / (seen + count)
            for _, bank in banks:
                bank.momentum = momentum
            output = model(images)
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError("Niet-eindige uitvoer tijdens BN-kalibratie.")
            seen += count
            batches += 1
            if batches == 1 or batches % 100 == 0:
                log(f"BN-kalibratie: {seen}/{len(loader.dataset)} trainingsbeelden.")
        if seen != len(loader.dataset) or seen == 0:
            raise RuntimeError("Onvolledige BN-kalibratieset.")
    finally:
        for (_, bank), momentum in zip(banks, momenta):
            bank.momentum = momentum
        model.eval()
    _sync(device)
    elapsed = time.perf_counter() - started
    after = snapshot_state(model)
    if before.keys() != after.keys():
        raise RuntimeError("De modelstructuur is gewijzigd tijdens kalibratie.")
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    unexpected = set(changed) - allowed
    if unexpected:
        raise RuntimeError("Kalibratie wijzigde meer dan BN-statistieken: " + ", ".join(sorted(unexpected)))
    for name in allowed:
        if not bool(torch.isfinite(after[name]).all()):
            raise FloatingPointError(f"Niet-eindige gekalibreerde BN-toestand: {name}")
    for name, bank in banks:
        if int(bank.num_batches_tracked) != batches or bool((bank.running_var < 0).any()):
            raise RuntimeError(f"Ongeldige BN-statistieken na kalibratie: {name}")
    return {
        "num_examples": seen, "num_batches": batches, "seconds": elapsed,
        "changed_buffers": changed, "allowed_buffers": sorted(allowed),
        "parameters_and_other_banks_unchanged": True,
        "method": "reset stats; sample-weighted mean of minibatch means and unbiased variances",
        "parent_modules_eval": True, "affine_parameters_updated": False,
        "gradient_updates": 0,
    }


def _probe_hook(variant, layer, rows):
    def hook(bank, inputs, output):
        x = inputs[0].detach().float()
        mean = x.mean(dim=(0, 2, 3))
        variance = x.var(dim=(0, 2, 3), unbiased=False)
        denominator = bank.running_var + bank.eps
        rows.append({
            "variant": variant, "layer": layer,
            "input_rms": float(x.square().mean().sqrt()),
            "running_mean_rms": float(bank.running_mean.square().mean().sqrt()),
            "running_var_mean": float(bank.running_var.mean()),
            "mean_shift_in_running_std": float(((mean - bank.running_mean).abs() / denominator.sqrt()).mean()),
            "variance_ratio_mean": float((variance / denominator).mean()),
            "output_rms": float(output.float().square().mean().sqrt()),
            "output_abs_max": float(output.abs().max()),
        })
    return hook


@torch.no_grad()
def evaluate_variant(model, loader, device, variant, log=lambda message: None):
    model.eval()
    before = snapshot_state(model)
    num_classes = model.num_classes
    totals = {"seen": 0, "correct": 0, "loss": 0.0, "confidence": 0.0, "abs_max": 0.0}
    predicted = torch.zeros(num_classes, device=device, dtype=torch.int64)
    correct = torch.zeros_like(predicted)
    support = torch.zeros_like(predicted)
    probes, hooks = [], []
    for layer, bank in _active_banks(model):
        hooks.append(bank.register_forward_hook(_probe_hook(variant, layer, probes)))
    _sync(device)
    started = time.perf_counter()
    try:
        for batch_no, (images, targets) in enumerate(loader, start=1):
            images = images.to(device=device, dtype=torch.float32, non_blocking=True)
            targets = targets.to(device=device, non_blocking=True)
            output = model(images)
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError(f"Niet-eindige logits voor {variant}.")
            loss = F.cross_entropy(output, targets, reduction="sum")
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Niet-eindige loss voor {variant}.")
            choices = output.argmax(dim=1)
            hits = choices == targets
            count = targets.numel()
            totals["seen"] += count
            totals["correct"] += int(hits.sum())
            totals["loss"] += float(loss)
            totals["confidence"] += float(output.softmax(dim=1).amax(dim=1).sum())
            totals["abs_max"] = max(totals["abs_max"], float(output.abs().max()))
            predicted += torch.bincount(choices, minlength=num_classes)
            correct += torch.bincount(targets[hits], minlength=num_classes)
            support += torch.bincount(targets, minlength=num_classes)
            if batch_no == 1:
                for hook in hooks:
                    hook.remove()
                hooks = []
            if batch_no == 1 or batch_no % 100 == 0 or batch_no == len(loader):
                log(f"{variant}: {totals['seen']}/{len(loader.dataset)} validatiebeelden.")
    finally:
        for hook in hooks:
            hook.remove()
    _sync(device)
    elapsed = time.perf_counter() - started
    check_state_unchanged(before, model)
    count = totals["seen"]
    if count != len(loader.dataset) or count == 0:
        raise RuntimeError("De validatieset is niet volledig geëvalueerd.")
    dominant = int(predicted.argmax())
    row = {
        "variant": variant,
        "weight_mode": model._diagnostic_weight_mode,
        "bn_mode": "calibrated" if variant.endswith("_calibrated") else "saved",
        "num_examples": count, "correct": totals["correct"],
        "accuracy_pct": 100.0 * totals["correct"] / count,
        "ce_loss": totals["loss"] / count,
        "classes_predicted": int((predicted > 0).sum()),
        "dominant_class_id": dominant,
        "dominant_share_pct": 100.0 * int(predicted[dominant]) / count,
        "mean_top1_probability": totals["confidence"] / count,
        "max_abs_logit": totals["abs_max"], "eval_seconds": elapsed,
    }
    if any(not math.isfinite(value) for value in row.values() if isinstance(value, float)):
        raise FloatingPointError("Niet-eindige diagnosestatistiek.")
    prediction_rows = [
        {"variant": variant, "class_id": index, "predicted_count": n,
         "correct_count": hit, "support": total}
        for index, (n, hit, total) in enumerate(zip(predicted.cpu().tolist(), correct.cpu().tolist(), support.cpu().tolist()))
    ]
    return row, prediction_rows, probes


@torch.no_grad()
def weight_diagnostics(model):
    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, MXConv2d):
            continue
        raw = module.weight.detach()
        effective = effective_reference_weight(raw)
        rms_raw = float(raw.square().mean().sqrt())
        rms_g = float(effective.square().mean().sqrt())
        quantized = module.quantizer(raw, "E4M3")
        error = float((quantized - effective).square().sum().sqrt())
        norm = float(effective.square().sum().sqrt())
        rows.append({
            "layer": name, "num_weights": raw.numel(),
            "raw_rms": rms_raw, "G_rms": rms_g,
            "raw_to_G_rms_ratio": rms_raw / rms_g if rms_g else None,
            "raw_max_abs": float(raw.abs().max()), "G_max_abs": float(effective.abs().max()),
            "E4M3_relative_l2_error_to_G": error / norm if norm else None,
        })
    return rows
