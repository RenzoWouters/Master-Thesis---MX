"""Frozen MX evaluation with an intervention on one BatchNorm bank only.

The model, MX quantizers and codecs are the unchanged training implementation.
Each saved/calibrated variant must be built independently from checkpoint state.
No optimizer, backward pass, FP32 intervention or alternative quantizer is used.
"""
from __future__ import annotations

import time

import torch

from diagnostic_core import evaluate_variant, snapshot_state
from mxpilot.model import MXConv2d, PrecisionBatchNorm2d, ResNet18MX
from mxpilot.quantization import MX_PRECISIONS, MXWeightQuantizer, canonical_precision


_STAT_FIELDS = ("running_mean", "running_var", "num_batches_tracked")


def _mx_precision(precision):
    precision = canonical_precision(precision)
    if precision not in MX_PRECISIONS:
        raise ValueError("Deze diagnose ondersteunt uitsluitend E4M3, E2M3 en E2M1.")
    return precision


def _finite_state(state):
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Geen tensor in de modeltoestand: {name}")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"Niet-eindige modeltoestand: {name}")


def _quantizers(model):
    return tuple(module.quantizer for module in model.modules() if isinstance(module, MXConv2d))


def _cache_empty(model):
    return (getattr(model, "_triplet", None) is None
            and bool(getattr(model, "cache_is_empty", True))
            and all(quantizer.cache_is_empty for quantizer in _quantizers(model)))


def _require_frozen_mx(model, precision=None):
    actual = _mx_precision(getattr(model, "precision", None))
    if precision is not None and actual != precision:
        raise RuntimeError("De geselecteerde MX-precisie is gewijzigd tijdens de diagnose.")
    for module in model.modules():
        if isinstance(module, (MXConv2d, PrecisionBatchNorm2d)) and module.precision != actual:
            raise RuntimeError("Niet alle convoluties en BN-banken gebruiken dezelfde precisie.")
        if isinstance(module, MXConv2d) and type(module.quantizer) is not MXWeightQuantizer:
            raise RuntimeError("Deze diagnose vereist de oorspronkelijke MXWeightQuantizer.")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Alle parameters moeten bevroren zijn vóór de BN-diagnose.")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Er mogen geen parametergradiënten aanwezig zijn in de diagnosekopie.")
    if not _cache_empty(model):
        raise RuntimeError("De BN-diagnose vereist lege MX-broncaches buiten een tripletcyclus.")
    return actual


def _active_banks(model, precision):
    result = []
    for name, module in model.named_modules():
        if not isinstance(module, PrecisionBatchNorm2d):
            continue
        bank = module.banks[precision]
        if bank is not module.active_bank:
            raise RuntimeError(f"Onjuiste actieve BN-bank: {name}")
        if not bank.track_running_stats or any(getattr(bank, field) is None for field in _STAT_FIELDS):
            raise ValueError(f"BN-bank zonder opgeslagen statistieken: {name}")
        result.append((name, bank))
    if not result:
        raise ValueError("Geen precisiegebonden BatchNorm-banken in het model.")
    return result


def _changed(before, model):
    after = model.state_dict()
    if before.keys() != after.keys():
        raise RuntimeError("De modelstructuur is gewijzigd tijdens de diagnose.")
    return [name for name, value in before.items()
            if not torch.equal(value, after[name].detach().cpu())]


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _restore_after_failure(model, before, precision):
    """Discard every partial intervention on this diagnostic copy."""
    model.load_state_dict(before, strict=True)
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    # Entry checks reject an already active cache, so these can only be
    # temporary caches created after entry and must never survive a failure.
    for quantizer in _quantizers(model):
        quantizer._reset_cache()
    if hasattr(model, "_triplet"):
        model._triplet = None
    model.set_precision(precision)


def build_model(model_state, precision, device, model_factory=None):
    """Load a fresh frozen clone, preserving the original MX weight pipeline.

    ``model_factory`` must construct a new model; its default is ResNet18MX(200).
    The default copying load (assign=False) leaves checkpoint tensors independent
    from the clone, including when model_state is a live model's state_dict.
    """
    precision = _mx_precision(precision)
    _finite_state(model_state)
    for name, value in model_state.items():
        if value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError(f"FP32 checkpointtensors vereist: {name}")
    model = (model_factory or (lambda: ResNet18MX(num_classes=200)))()
    model.load_state_dict(model_state, strict=True, assign=False)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    model.set_precision(precision)
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    model._diagnostic_weight_mode = precision.lower()
    _require_frozen_mx(model, precision)
    _active_banks(model, precision)
    _finite_state(model.state_dict())
    return model


@torch.no_grad()
def calibrate_mx_bn(model, loader, device, log=lambda message: None):
    """Reset and recalibrate only the active MX bank on a frozen model copy.

    This is exactly the previous diagnostic's sample-weighted average of
    minibatch means and *unbiased minibatch variances*: momentum n/(seen+n).
    It is not the pooled variance over all calibration pixels. A final batch of
    16 images therefore has half the weight of a batch of 32. The original
    diagnostic uses this same procedure for its E4-backed FP32 bank.

    Only the active inner BN modules enter train mode. Parents, quantizers and
    inactive banks stay in eval throughout every forward. Entry modes and BN
    momenta are restored even on error; errors also roll back all tensor state.
    """
    precision = _require_frozen_mx(model)
    banks = _active_banks(model, precision)
    before = snapshot_state(model)
    _finite_state(before)
    modes = [(module, module.training) for module in model.modules()]
    momenta = [(bank, bank.momentum) for _, bank in banks]
    active_ids = {id(bank) for _, bank in banks}
    allowed = {
        f"{name + '.' if name else ''}banks.{precision}.{field}"
        for name, _ in banks for field in _STAT_FIELDS
    }
    if not allowed <= before.keys():
        raise RuntimeError("De actieve BN-statistieken ontbreken in de modeltoestand.")
    expected_examples = len(loader.dataset)
    seen = batches = 0
    _sync(device)
    started = time.perf_counter()
    try:
        model.eval()
        for _, bank in banks:
            bank.reset_running_stats()
            bank.train(True)
        for batch in loader:
            images = batch[0].to(device=device, dtype=torch.float32, non_blocking=True)
            count = images.shape[0]
            if count < 1:
                raise ValueError("Lege kalibratiebatch.")
            if not bool(torch.isfinite(images).all()):
                raise FloatingPointError("Niet-eindige beelden tijdens BN-kalibratie.")
            for _, bank in banks:
                bank.momentum = count / (seen + count)
            if any(module.training != (id(module) in active_ids) for module in model.modules()):
                raise RuntimeError("Alleen de actieve inner-BN-banken mogen in trainmodus staan.")
            _require_frozen_mx(model, precision)
            output = model(images)
            if output.requires_grad or not bool(torch.isfinite(output).all()):
                raise FloatingPointError("Niet-eindige of gradientdragende uitvoer tijdens BN-kalibratie.")
            _require_frozen_mx(model, precision)
            seen += count
            batches += 1
            if batches == 1 or batches % 100 == 0:
                log(f"{precision} BN-kalibratie: {seen}/{expected_examples} trainingsbeelden.")
        if seen != expected_examples or seen == 0:
            raise RuntimeError("Onvolledige BN-kalibratieset.")
        changed = _changed(before, model)
        unexpected = set(changed) - allowed
        if unexpected:
            raise RuntimeError("Kalibratie wijzigde meer dan de actieve BN-statistieken: "
                               + ", ".join(sorted(unexpected)))
        _finite_state(model.state_dict())
        _require_frozen_mx(model, precision)
        if any(module.training != (id(module) in active_ids) for module in model.modules()):
            raise RuntimeError("Modelmodi zijn gewijzigd tijdens BN-kalibratie.")
        for name, bank in banks:
            if int(bank.num_batches_tracked) != batches or bool((bank.running_var < 0).any()):
                raise RuntimeError(f"Ongeldige gekalibreerde BN-statistieken: {name}")
        _sync(device)
        elapsed = time.perf_counter() - started
        return {
            "precision": precision, "weight_mode": precision.lower(), "bn_bank": precision,
            "bn_bank_count": len(banks), "num_examples": seen, "num_batches": batches,
            "seconds": elapsed, "changed_buffers": changed, "allowed_buffers": sorted(allowed),
            "parameters_and_other_banks_unchanged": True,
            "method": "reset stats; sample-weighted mean of minibatch means and unbiased variances",
            "parent_modules_eval": True, "quantizers_eval": True,
            "affine_parameters_updated": False, "gradient_updates": 0, "optimizer_steps": 0,
            "source_cache_empty": True,
        }
    except BaseException as error:
        try:
            _restore_after_failure(model, before, precision)
            rolled_back = not _changed(before, model)
        except BaseException as restore_error:
            rolled_back = False
            error.add_note(f"Herstel van de diagnosekopie is mislukt: {restore_error!r}")
        error.bn_calibration_audit = {
            "precision": precision, "num_examples": seen, "num_batches": batches,
            "failed": True, "tensor_state_rolled_back": rolled_back,
            "gradient_updates": 0, "optimizer_steps": 0,
        }
        raise
    finally:
        for bank, momentum in momenta:
            bank.momentum = momentum
        # Direct assignment preserves mixed entry modes without recursive
        # train() calls overwriting child modes restored earlier in this loop.
        for module, training in modes:
            module.training = training


@torch.no_grad()
def evaluate_mx(model, loader, device, variant, log=lambda message: None):
    """Use the validated metric/prediction/first-batch-BN-probe evaluator."""
    precision = _require_frozen_mx(model)
    if variant not in {f"{precision}_saved", f"{precision}_calibrated"}:
        raise ValueError("De variantnaam moet overeenkomen met de geselecteerde MX-precisie.")
    if getattr(model, "_diagnostic_weight_mode", None) != precision.lower():
        raise RuntimeError("De diagnostische gewichtsroute komt niet overeen met de MX-precisie.")
    before = snapshot_state(model)
    _finite_state(before)
    modes = [(module, module.training) for module in model.modules()]
    try:
        result = evaluate_variant(model, loader, device, variant, log=log)
        if _changed(before, model):
            raise RuntimeError("Modeltoestand gewijzigd tijdens MX-evaluatie.")
        _require_frozen_mx(model, precision)
        return result
    except BaseException as error:
        try:
            _restore_after_failure(model, before, precision)
            rolled_back = not _changed(before, model)
        except BaseException as restore_error:
            rolled_back = False
            error.add_note(f"Herstel van de diagnosekopie is mislukt: {restore_error!r}")
        error.bn_evaluation_audit = {
            "precision": precision, "variant": variant,
            "failed": True, "tensor_state_rolled_back": rolled_back,
        }
        raise
    finally:
        for module, training in modes:
            module.training = training
