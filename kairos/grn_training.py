"""Kairos-GRN training with validation-loss checkpoint selection."""
from __future__ import annotations
from dataclasses import dataclass
import copy
import math
import random
import numpy as np
import torch
from .grn import GRN, BeelineGRN, TFPpiRoute


@dataclass(frozen=True)
class Training:
    epochs: int = 100
    learning_rate: float = 0.02
    target_ratio: float = 0.15
    max_grad_norm: float = 5.0
    sparsity_gradient_ratio: float = 0.05
    sparsity_warmup_epochs: int = 30
    sparsity_ramp_epochs: int = 60
    cell_batch_size: int = 256
    calibration_cells: int = 0
    self_leak_check_targets: int = 16
    self_leak_tolerance: float = 2e-5


def gene_mask(n_cells: int, n_genes: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Select gene targets for the loss without corrupting model inputs."""
    if not 0.0 < ratio <= 1.0:
        raise ValueError('target_ratio must be in (0, 1].')
    if ratio == 1.0:
        return np.ones((n_cells, n_genes), dtype=bool)
    mask = rng.random((n_cells, n_genes)) < ratio
    for row in range(n_cells):
        if not mask[row].any():
            mask[row, int(rng.integers(n_genes))] = True
    return mask


def mask_targets(values, ratio, rng):
    return gene_mask(len(values), values.shape[1], ratio, rng)


@dataclass
class GRNInferenceFit:
    model: GRN
    route: TFPpiRoute
    best_epoch: int
    best_validation_loss: float
    history: list[dict[str, float | int]]
    sparsity_coefficient: float
    seed: int
    config: Training


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sparsity_scale(epoch: int, config: Training) -> float:
    if epoch <= config.sparsity_warmup_epochs:
        return 0.0
    return min((epoch - config.sparsity_warmup_epochs) / max(config.sparsity_ramp_epochs, 1), 1.0)


def _calibrate_sparsity_batched(
    model: GRN,
    spliced_cpu: torch.Tensor,
    mask: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    gradient_ratio: float,
) -> float:
    total_observations = int(mask.sum())
    model.zero_grad(set_to_none=True)
    for start in range(0, len(spliced_cpu), batch_size):
        stop = min(start + batch_size, len(spliced_cpu))
        batch = spliced_cpu[start:stop].to(device)
        batch_mask = torch.from_numpy(mask[start:stop]).to(device)
        observations = int(batch_mask.sum())
        batch_loss = model.reconstruction_loss(batch, batch_mask)
        (batch_loss * (observations / max(total_observations, 1))).backward()
    if model.raw_tf_target.grad is None:
        raise RuntimeError('Sparsity calibration produced no graph gradient.')
    reconstruction_gradient_norm = float(model.raw_tf_target.grad.norm())
    model.zero_grad(set_to_none=True)
    sparse = model.sparsity_loss()
    sparse_gradient = torch.autograd.grad(sparse, model.raw_tf_target)[0]
    return gradient_ratio * reconstruction_gradient_norm / max(float(sparse_gradient.norm()), 1e-12)


def _batched_validation_loss(
    model: GRN,
    spliced_cpu: torch.Tensor,
    mask: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    loss_sum = 0.0
    observations = 0
    with torch.no_grad():
        for start in range(0, len(spliced_cpu), batch_size):
            stop = min(start + batch_size, len(spliced_cpu))
            batch = spliced_cpu[start:stop].to(device)
            batch_mask = torch.from_numpy(mask[start:stop]).to(device)
            batch_loss = model.reconstruction_loss(batch, batch_mask, reduction='sum')
            loss_sum += float(batch_loss)
            observations += int(batch_mask.sum())
    return loss_sum / max(observations, 1)


def assert_no_self_expression_leak(model: GRN, spliced: torch.Tensor, *, targets: int = 16, tolerance: float = 2e-5) -> float:
    """Check that diagonal removal prevents target self-expression leakage."""
    sample = spliced[:min(4, len(spliced))].to(model.train_mean.device)
    target_indices = np.linspace(0, model.n_genes - 1, num=min(targets, model.n_genes), dtype=np.int64)
    maximum = 0.0
    with torch.no_grad():
        baseline = model.forward_residual(sample)
        for target in target_indices:
            changed = sample.clone()
            changed[:, int(target)] += 10.0
            delta = model.forward_residual(changed)[:, int(target)] - baseline[:, int(target)]
            maximum = max(maximum, float(delta.abs().max()))
    if maximum > tolerance:
        raise AssertionError(f'Target self-expression leaked into reconstruction: {maximum}')
    return maximum


def fit_beeline(
    train_s,
    validation_s,
    *,
    route,
    prior,
    config: Training = Training(),
    seed: int = 0,
    device='cpu',
    on_epoch=None,
) -> GRNInferenceFit:
    """Fit TF-PPI Kairos-GRN without reading evaluation ground truth."""
    train_s = torch.as_tensor(train_s, dtype=torch.float32)
    validation_s = torch.as_tensor(validation_s, dtype=torch.float32)
    if len(train_s) == 0 or len(validation_s) == 0:
        raise ValueError('Both training and validation partitions must be non-empty.')
    if train_s.ndim != 2 or validation_s.ndim != 2:
        raise ValueError('Expression inputs must be cells x genes tensors.')
    if train_s.shape[1] != len(route.genes) or validation_s.shape[1] != len(route.genes):
        raise ValueError('Expression columns must match route.genes.')
    _set_seed(seed)
    resolved_device = torch.device(device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu')
    train_cpu = train_s.detach().to(device='cpu', dtype=torch.float32)
    validation_cpu = validation_s.detach().to(device='cpu', dtype=torch.float32)
    model = BeelineGRN(train_cpu, route, prior).to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train_rng = np.random.default_rng(seed + 30000)
    train_values = train_cpu.numpy()
    validation_values = validation_cpu.numpy()
    first_train_mask = mask_targets(train_values, config.target_ratio, train_rng)
    calibration_cells = len(train_cpu) if config.calibration_cells == 0 else min(config.calibration_cells, len(train_cpu))
    calibration = train_cpu[:calibration_cells]
    calibration_mask = first_train_mask[:calibration_cells]
    sparsity_coefficient = _calibrate_sparsity_batched(
        model,
        calibration,
        calibration_mask,
        batch_size=config.cell_batch_size,
        device=resolved_device,
        gradient_ratio=config.sparsity_gradient_ratio,
    )
    validation_mask = mask_targets(validation_values, config.target_ratio, np.random.default_rng(seed + 10000))
    best_loss = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []
    for epoch in range(1, config.epochs + 1):
        train_mask = first_train_mask if epoch == 1 else mask_targets(train_values, config.target_ratio, train_rng)
        total_observations = int(train_mask.sum())
        optimizer.zero_grad(set_to_none=True)
        reconstruction = 0.0
        for start in range(0, len(train_cpu), config.cell_batch_size):
            stop = min(start + config.cell_batch_size, len(train_cpu))
            batch = train_cpu[start:stop].to(resolved_device)
            batch_mask = torch.from_numpy(train_mask[start:stop]).to(resolved_device)
            observations = int(batch_mask.sum())
            batch_loss = model.reconstruction_loss(batch, batch_mask)
            weight = observations / max(total_observations, 1)
            (batch_loss * weight).backward()
            reconstruction += float(batch_loss.detach()) * weight
        scale = _sparsity_scale(epoch, config)
        if scale:
            (scale * sparsity_coefficient * model.sparsity_loss()).backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
        optimizer.step()
        validation = _batched_validation_loss(
            model, validation_cpu, validation_mask, batch_size=config.cell_batch_size, device=resolved_device
        )
        with torch.no_grad():
            sparse = float(model.sparsity_loss())
            mediator_residual_norm = (
                float(model.mediator_residual.network[-1].weight.norm()) if model.mediator_residual is not None else 0.0
            )
        history.append({
            'epoch': epoch,
            'train_reconstruction_loss': reconstruction,
            'validation_reconstruction_loss': validation,
            'sparsity_loss': sparse,
            'sparsity_scale': scale,
            'gradient_norm_before_clip': gradient_norm,
            'mediator_residual_output_weight_norm': mediator_residual_norm,
            'train_masked_observations': total_observations,
            'train_mask_positive_fraction': float(train_values[train_mask].astype(bool).mean()),
            'validation_masked_observations': int(validation_mask.sum()),
            'validation_mask_positive_fraction': float(validation_values[validation_mask].astype(bool).mean()),
        })
        if validation < best_loss:
            best_loss = validation
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if on_epoch is not None:
            on_epoch(dict(history[-1]))
    if best_state is None:
        raise RuntimeError('Training produced no checkpoint.')
    model.load_state_dict(best_state)
    assert_no_self_expression_leak(
        model, validation_cpu, targets=config.self_leak_check_targets, tolerance=config.self_leak_tolerance
    )
    return GRNInferenceFit(
        model=model,
        route=route,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        history=history,
        sparsity_coefficient=sparsity_coefficient,
        seed=seed,
        config=config,
    )


def batch_loss_sum(model, values, mask, *, device, batch_size, backward):
    """Sum / global mask count in exact FP32 batch order."""
    selected = int(mask.sum())
    loss_sum = 0.0
    for start in range(0, len(values), batch_size):
        stop = min(start + batch_size, len(values))
        batch = values[start:stop].to(device)
        batch_mask = torch.from_numpy(mask[start:stop]).to(device)
        observations = int(batch_mask.sum())
        if observations == 0:
            continue
        loss = model.reconstruction_loss(batch, batch_mask, reduction='sum')
        if backward:
            (loss / max(selected, 1)).backward()
        loss_sum += float(loss.detach())
    return loss_sum / max(selected, 1)


def fit_dyngen(
    train_s,
    validation_s,
    *,
    route,
    config: Training = Training(),
    seed: int = 0,
    device='cpu',
    on_epoch=None,
) -> GRNInferenceFit:
    """Fit Kairos-GRN on dyngen without reading evaluation ground truth."""
    train = torch.as_tensor(train_s, dtype=torch.float32).detach().cpu()
    validation = torch.as_tensor(validation_s, dtype=torch.float32).detach().cpu()
    if (
        train.ndim != 2
        or validation.ndim != 2
        or not len(train)
        or not len(validation)
        or train.shape[1] != len(route.genes)
        or not torch.isfinite(train).all()
        or not torch.isfinite(validation).all()
    ):
        raise ValueError('Invalid dyngen expression surface')
    _set_seed(seed)
    model = GRN(train, route).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    rng = np.random.default_rng(seed + 30000)
    train_values, validation_values = (train.numpy(), validation.numpy())
    first_mask = mask_targets(train_values, config.target_ratio, rng)
    validation_mask = mask_targets(validation_values, config.target_ratio, np.random.default_rng(seed + 10000))
    model.zero_grad(set_to_none=True)
    batch_loss_sum(model, train, first_mask, device=device, batch_size=config.cell_batch_size, backward=True)
    recon_norm = float(model.raw_tf_target.grad.norm())
    model.zero_grad(set_to_none=True)
    sparse_gradient = torch.autograd.grad(model.sparsity_loss(), model.raw_tf_target)[0]
    coefficient = config.sparsity_gradient_ratio * recon_norm / max(float(sparse_gradient.norm()), 1e-12)
    model.zero_grad(set_to_none=True)
    best_loss, best_epoch, best_state, history = (math.inf, 0, None, [])
    for epoch in range(1, config.epochs + 1):
        train_mask = first_mask if epoch == 1 else mask_targets(train_values, config.target_ratio, rng)
        optimizer.zero_grad(set_to_none=True)
        train_loss = batch_loss_sum(model, train, train_mask, device=device, batch_size=config.cell_batch_size, backward=True)
        scale = _sparsity_scale(epoch, config)
        if scale:
            (scale * coefficient * model.sparsity_loss()).backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, config.max_grad_norm))
        optimizer.step()
        with torch.no_grad():
            validation_loss = batch_loss_sum(
                model, validation, validation_mask, device=device, batch_size=config.cell_batch_size, backward=False
            )
            sparse = float(model.sparsity_loss())
            nonlinear_norm = (
                float(model.mediator_residual.network[-1].weight.norm()) if model.mediator_residual is not None else 0.0
            )
        row = dict(
            epoch=epoch,
            train_reconstruction_loss=train_loss,
            validation_reconstruction_loss=validation_loss,
            sparsity_loss=sparse,
            sparsity_scale=scale,
            gradient_norm_before_clip=gradient_norm,
            mediator_residual_output_weight_norm=nonlinear_norm,
            train_masked_observations=int(train_mask.sum()),
            validation_masked_observations=int(validation_mask.sum()),
        )
        if not all(np.isfinite(v) for v in row.values()):
            raise FloatingPointError('Non-finite dyngen training history')
        history.append(row)
        if validation_loss < best_loss:
            best_loss, best_epoch = (validation_loss, epoch)
            best_state = copy.deepcopy({name: value.detach().cpu() for name, value in model.state_dict().items()})
        if on_epoch:
            on_epoch(row)
    if best_state is None:
        raise RuntimeError('No validation checkpoint')
    model.load_state_dict(best_state)
    assert_no_self_expression_leak(model, validation, targets=16, tolerance=2e-5)
    return GRNInferenceFit(
        model=model,
        route=route,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        history=history,
        sparsity_coefficient=coefficient,
        seed=seed,
        config=config,
    )
