"""Epoch evaluation with a separate G(W)/FP32 model and its own calibrated BN.

The three MX validation passes are delegated unchanged to engine.evaluate.
Only the additional FP32 model uses recalibrated running statistics.  The
training model is never populated with that FP32 BN state.  Global RNGs and
DataLoader/sampler generators are restored, also on an exceptional exit.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import time

import torch
from torch.utils.data import SequentialSampler, Subset

import diagnostic_core as diagnostic
from . import artifacts, engine
from .data import TinyImageNet
from .model import PrecisionBatchNorm2d, ResNet18MX


def make_calibration_dataset(data_root, per_class=50, seed=20261009):
    """Select the same ordered, balanced training subset for every epoch.

    No augmentation or validation images are used.  The manifest is returned
    to the runner; this function writes no files.  Its digest includes ordered
    class identifiers and ordered (index, relative path, label) records.
    """
    dataset = TinyImageNet(data_root, "train", augment=False, strict=True)
    indices = diagnostic.select_calibration_indices(dataset, per_class, seed)
    records = [
        {"order": order, "train_index": index,
         "relative_path": dataset.samples[index][0].relative_to(dataset.root).as_posix(),
         "class_id": dataset.targets[index]}
        for order, index in enumerate(indices)
    ]
    payload = {"classes": dataset.classes, "selection": records}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    counts = Counter(dataset.targets[index] for index in indices)
    manifest = {
        "root": str(dataset.root), "split": "train", "augment": False,
        "per_class": per_class, "seed": seed, "num_examples": len(indices),
        "num_classes": len(dataset.classes), "classes": list(dataset.classes),
        "class_to_idx": dict(dataset.class_to_idx),
        "counts_per_class": {name: counts[index] for index, name in enumerate(dataset.classes)},
        "indices": list(indices), "selection": records,
        "selection_digest": digest, "selection_digest_algorithm": "sha256",
        "selection_digest_scope": "class order and ordered train index/path/label records, not image bytes",
        "batch_order": "fixed Subset order; use shuffle=False and persistent_workers=False",
    }
    return Subset(dataset, indices), manifest


def _loader_generators(loader):
    """Find public generator references, including aliased sampler generators."""
    pending, visited = [loader], set()
    while pending:
        item = pending.pop()
        if item is None or id(item) in visited:
            continue
        visited.add(id(item))
        generator = getattr(item, "generator", None)
        if isinstance(generator, torch.Generator):
            yield generator
        pending.extend(getattr(item, name, None) for name in ("sampler", "batch_sampler"))


def _rng_equal(first, second):
    return (
        first["python"] == second["python"]
        and first["numpy"] == second["numpy"]
        and torch.equal(first["torch_cpu"], second["torch_cpu"])
        and len(first["torch_cuda"]) == len(second["torch_cuda"])
        and all(torch.equal(a, b) for a, b in zip(first["torch_cuda"], second["torch_cuda"]))
    )


class _EvaluationGuard:
    """Preserve training state and restore all observable RNG/mode state."""

    def __init__(self, model, audit):
        self.model, self.audit = model, audit
        self.rng = artifacts.capture_rng()
        self.state = diagnostic.snapshot_state(model)
        self.precision = model.precision
        self.modes = [(module, module.training) for module in model.modules()]
        self.parameters = {
            name: (parameter, parameter.requires_grad, parameter.grad,
                   None if parameter.grad is None else parameter.grad.detach().cpu().clone())
            for name, parameter in model.named_parameters()
        }
        self.generators = {}

    def observe_loader(self, loader):
        if getattr(loader, "persistent_workers", False):
            raise ValueError("RNG-isolatie vereist persistent_workers=False voor evaluatie/kalibratie.")
        for generator in _loader_generators(loader):
            self.generators.setdefault(id(generator), (generator, generator.get_state().clone()))

    def finish(self):
        problems = []
        try:
            after = self.model.state_dict()
            state_ok = self.state.keys() == after.keys() and all(
                torch.equal(value, after[name].detach().cpu()) for name, value in self.state.items()
            )
            self.audit["training_model_state_unchanged"] = state_ok
            if not state_ok:
                problems.append("modelparameters/BatchNorm-statistieken")
                # Restore a changed source before reporting the violation. This
                # is never a transfer of calibrated clone state into training.
                self.model.load_state_dict(self.state, strict=True)
            current = dict(self.model.named_parameters())
            gradients_ok = current.keys() == self.parameters.keys()
            for name, (parameter, required, gradient, values) in self.parameters.items():
                now = current.get(name)
                if now is not parameter:
                    gradients_ok = False
                if parameter.requires_grad != required:
                    gradients_ok = False
                if gradient is None:
                    gradients_ok = gradients_ok and parameter.grad is None
                else:
                    gradients_ok = gradients_ok and parameter.grad is gradient and torch.equal(
                        parameter.grad.detach().cpu(), values
                    )
                parameter.requires_grad_(required)
                if gradient is not None and not torch.equal(gradient.detach().cpu(), values):
                    with torch.no_grad():
                        gradient.copy_(values.to(device=gradient.device, dtype=gradient.dtype))
                parameter.grad = gradient
            self.audit["training_gradients_unchanged"] = bool(gradients_ok)
            if not gradients_ok:
                problems.append("gradients of requires_grad")
        finally:
            # Mode restoration must not recursively overwrite heterogeneous
            # original child-module modes (e.g. a deliberately frozen bank).
            try:
                self.model.set_precision(self.precision)
                for module, training in self.modes:
                    module.training = training
                self.audit["training_mode_restored"] = (
                    self.model.precision == self.precision
                    and all(module.training == training for module, training in self.modes)
                )
            finally:
                try:
                    for generator, state in self.generators.values():
                        generator.set_state(state)
                finally:
                    artifacts.restore_rng(self.rng)
                self.audit["loader_generators_restored"] = all(
                    torch.equal(generator.get_state(), state) for generator, state in self.generators.values()
                )
                self.audit["rng_restored"] = _rng_equal(self.rng, artifacts.capture_rng())
        if not self.audit.get("training_mode_restored"):
            problems.append("train/eval-modus of precisie")
        if not self.audit.get("rng_restored") or not self.audit.get("loader_generators_restored"):
            problems.append("RNG-toestand")
        if problems:
            raise RuntimeError("Evaluatie-isolatie geschonden: " + ", ".join(problems))


def _fp32_bn_state(model):
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, PrecisionBatchNorm2d):
            if module.precision != "FP32":
                raise RuntimeError("De aparte FP32-BN-toestand heeft een onjuiste precisieselectie.")
            for field, value in module.active_bank.state_dict().items():
                result[f"{name}.banks.E4M3.{field}"] = value.detach().cpu().clone()
    if not result:
        raise RuntimeError("Geen actieve FP32-BN-banken gevonden.")
    return result


@torch.no_grad()
def evaluate_epoch(model, val_loader, device, epoch, calibration_loader_factory,
                   log=print, model_factory=None):
    """Evaluate unchanged MX modes plus G(W)/FP32 with separate calibrated BN.

    The calibration factory is invoked inside the isolated RNG scope. It must
    return a nonpersistent loader that traverses its fixed Subset sequentially.
    It may own a fresh generator; it must not mutate externally shared generator
    objects while constructing the loader. Existing public loader/sampler
    generators are restored after iteration, including exceptional exits.

    Return metrics, four-mode validation seconds (excluding calibration), prediction
    counts, an isolation audit, and a flat CPU state_dict of the clone's active
    BN banks. That final dictionary belongs only to FP32 evaluation checkpoints.
    """
    if hasattr(model, "cache_is_empty") and not model.cache_is_empty:
        raise ValueError("Beëindig de MX-broncyclus voordat epochevaluatie begint.")
    engine._sync(device)
    started = time.perf_counter()
    audit = {
        "epoch": epoch, "fp32_policy": "G(W)_FP32_with_separate_calibrated_BN",
        "fp32_eval_label": "G(W)+BN_calibration",
        "calibration_factory_inside_rng_guard": True,
        "gradient_updates": 0, "fp32_bn_loaded_into_training_model": False,
    }
    guard = _EvaluationGuard(model, audit)
    error = None
    try:
        guard.observe_loader(val_loader)
        calibration_loader = calibration_loader_factory()
        guard.observe_loader(calibration_loader)
        if not isinstance(getattr(calibration_loader, "sampler", None), SequentialSampler):
            raise ValueError("Gebruik shuffle=False: de kalibratiebatchvolgorde moet elke epoch vast zijn.")

        def fresh_factory():
            clone = (model_factory or (lambda: ResNet18MX(num_classes=model.num_classes)))()
            if clone is model:
                raise ValueError("model_factory moet een nieuwe modelkopie maken.")
            return clone

        clone = diagnostic.build_variant(guard.state, "effective", device, model_factory=fresh_factory)
        audit["calibration"] = diagnostic.calibrate_bn(clone, calibration_loader, device, log=log)
        audit["calibration_seconds"] = audit["calibration"]["seconds"]
        fp32_bn_state = _fp32_bn_state(clone)
        audit["fp32_bn_bank_count"] = sum(isinstance(m, PrecisionBatchNorm2d) for m in clone.modules())
        audit["fp32_bn_state_digest"] = diagnostic.state_digest(fp32_bn_state)
        rows, validation_seconds, predictions = engine.evaluate(
            model, val_loader, device, epoch, log=log, fp32_model=clone
        )
        audit["validation_seconds"] = validation_seconds
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            guard.finish()
        except BaseException as exc:
            exc.full_eval_audit = audit
            raise
        finally:
            if error is not None:
                error.full_eval_audit = audit
    engine._sync(device)
    elapsed = time.perf_counter() - started
    audit["total_seconds"] = elapsed
    return rows, validation_seconds, predictions, audit, fp32_bn_state
