"""Kairos-GRN: 8-channel per-gene source message with static decoder-side co-expression identity."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
import torch
from torch import nn
from .identity import CoexpressionGeneEmbedding, build_coexpression_graph


@dataclass(frozen=True)
class TFPpiRoute:
    """Sparse COO representation of the fixed source-to-TF matrix ``C``."""
    genes: tuple[str, ...]
    tf_genes: tuple[str, ...]
    source_indices: np.ndarray
    tf_indices: np.ndarray
    values: np.ndarray
    ppi_scale: float
    stats: dict[str, int | float] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.genes), len(self.tf_genes))

    def dense(self) -> np.ndarray:
        matrix = np.zeros(self.shape, dtype=np.float32)
        np.add.at(matrix, (self.source_indices, self.tf_indices), self.values)
        return matrix


class ResidualGeneDecoder(nn.Module):

    def __init__(self, width=16):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(width, 32, bias=False), nn.GELU(), nn.Linear(32, 1, bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, messages):
        return messages[..., 0] + self.residual(messages).squeeze(-1)


class ResidualMediatorMLP(nn.Module):

    def __init__(self, width=7):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, width, bias=False))
        nn.init.zeros_(self.network[-1].weight)

    def forward(self, values):
        return values + self.network(values)


class GeneExpressionEncoder(nn.Module):
    """Bias-free per-gene 1 -> 2 -> 7 GELU; raw standardized expression is concatenated separately."""

    def __init__(self, genes, width=7):
        super().__init__()
        self.first = nn.Parameter(torch.empty(genes, 2))
        self.last = nn.Parameter(torch.empty(genes, 2, width))
        nn.init.uniform_(self.first, -1.0, 1.0)
        nn.init.uniform_(self.last, -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))

    def forward(self, values):
        return torch.einsum('...gh,ghc->...gc', torch.nn.functional.gelu(values.unsqueeze(-1) * self.first), self.last)


class GRN(nn.Module):
    """Kairos-GRN architecture.

    Source message = [raw standardized expression; 7 per-gene encoded channels] (8 channels).
    Coexpression gene identity (8 dims) is concatenated only at the shared target decoder
    [h_i; E_i] and never enters the aggregated graph message; perturbation channels = 0.
    """

    message_width = 8

    def __init__(self, train_s, route):
        super().__init__()
        if train_s.ndim != 2 or train_s.shape[1] != len(route.genes) or (not len(train_s)):
            raise ValueError('Training cells must match the route gene order')
        self.n_genes, self.n_tfs = (len(route.genes), len(route.tf_genes))
        self.identity_dim, self.perturbation_channels = (8, 0)
        source = torch.as_tensor(route.source_indices, dtype=torch.long)
        index = torch.as_tensor(route.tf_indices, dtype=torch.long)
        values = torch.as_tensor(route.values, dtype=torch.float32)
        coo = torch.sparse_coo_tensor(torch.stack((source, index)), values, (self.n_genes, self.n_tfs)).coalesce()
        self.register_buffer('source_to_tf', coo)
        self.register_buffer('tf_to_source', coo.transpose(0, 1).coalesce())
        self.register_buffer('candidate_source_indices', coo.indices()[0].clone())
        self.register_buffer('candidate_tf_indices', coo.indices()[1].clone())
        self.register_buffer('candidate_values', coo.values().clone())
        train_s = train_s.float()
        self.register_buffer('train_mean', train_s.mean(0).detach().clone())
        self.register_buffer('train_std', train_s.std(0, unbiased=False).clamp_min(0.0001).detach().clone())
        logs = torch.log1p(train_s.clamp_min(0))
        self.register_buffer('source_s_mean', logs.mean(0).detach().clone())
        self.register_buffer('source_s_std', logs.std(0, unbiased=False).clamp_min(0.0001).detach().clone())
        raw = torch.empty(self.n_tfs, self.n_genes).normal_(0, 0.02)
        self.raw_tf_target = nn.Parameter(raw)
        self.register_buffer('initial_tf_target', raw.tanh().detach().clone())
        # Advance the RNG through the fixed initialisation draws.
        for inputs, outputs in ((1, 32), (32, self.message_width - 1)):
            nn.init.kaiming_uniform_(torch.empty(outputs, inputs), a=math.sqrt(5))
            nn.init.uniform_(torch.empty(outputs), -1.0 / math.sqrt(inputs), 1.0 / math.sqrt(inputs))
        ResidualGeneDecoder(self.message_width)
        self.mediator_residual = ResidualMediatorMLP(self.message_width - 1)
        self.decoder = ResidualGeneDecoder(self.message_width + self.identity_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(78000 + torch.initial_seed())
            self.source_encoder = GeneExpressionEncoder(self.n_genes)
        self.gene_identity = CoexpressionGeneEmbedding(self.n_genes, build_coexpression_graph(self.source_s(train_s)))
        self.register_buffer('tf_target_initial_raw', raw.detach().clone())

    def tf_target_adjacency(self) -> torch.Tensor:
        """Return learned signed ``W`` in TF x target order."""
        return torch.tanh(self.raw_tf_target)

    def standardized_target(self, spliced: torch.Tensor) -> torch.Tensor:
        return (spliced - self.train_mean) / self.train_std

    def source_s(self, spliced: torch.Tensor) -> torch.Tensor:
        return (torch.log1p(spliced.clamp_min(0)) - self.source_s_mean) / self.source_s_std

    def aggregate_sources_to_tfs(self, encoded_sources: torch.Tensor) -> torch.Tensor:
        """Apply fixed ``C`` before learned ``W`` without materializing ``C``."""
        batch, sources, channels = encoded_sources.shape
        if sources != self.n_genes:
            raise ValueError('Encoded source dimension does not match gene space.')
        flattened = encoded_sources.permute(1, 0, 2).reshape(sources, batch * channels)
        aggregated = torch.sparse.mm(self.tf_to_source, flattened)
        return aggregated.reshape(self.n_tfs, batch, channels).permute(1, 0, 2)

    def encode_sources(self, spliced: torch.Tensor) -> torch.Tensor:
        values = self.source_s(spliced)
        return torch.cat((values.unsqueeze(-1), self.source_encoder(values)), dim=-1)

    def decode_targets(self, propagated: torch.Tensor) -> torch.Tensor:
        identity = self.gene_identity.weight.expand(propagated.shape[0], -1, -1)
        return self.decoder(torch.cat((propagated, identity), dim=-1))

    def forward_residual(self, spliced: torch.Tensor) -> torch.Tensor:
        return self.decode_targets(self.propagate(self.encode_sources(spliced)))

    def forward(self, spliced: torch.Tensor) -> torch.Tensor:
        return self.train_mean + self.train_std * self.forward_residual(spliced)

    def sparsity_loss(self) -> torch.Tensor:
        return self.tf_target_adjacency().abs().mean()

    def adjacency(self) -> torch.Tensor:
        """Return diagonal-free effective gene GRN ``A_effective = C @ W``."""
        effective = torch.sparse.mm(self.source_to_tf, self.tf_target_adjacency()).clone()
        effective.fill_diagonal_(0.0)
        return effective

    def mediator_response(self, aggregate: torch.Tensor) -> torch.Tensor:
        return torch.cat([aggregate[..., :1], self.mediator_residual(aggregate[..., 1:])], dim=-1)

    def propagate(self, encoded_sources: torch.Tensor) -> torch.Tensor:
        aggregate = self.aggregate_sources_to_tfs(encoded_sources)
        mediator = self.mediator_response(aggregate)
        weights = self.tf_target_adjacency()
        propagated = torch.einsum('ft,bfh->bth', weights, mediator)
        source = self.candidate_source_indices
        mediator_index = self.candidate_tf_indices
        route_value = self.candidate_values
        aggregate_edge = aggregate[:, mediator_index, :]
        without_self = aggregate_edge - encoded_sources[:, source, :] * route_value[None, :, None]
        full_edge = self.mediator_response(aggregate_edge)
        without_edge = self.mediator_response(without_self)
        correction_edge = (full_edge - without_edge) * weights[mediator_index, source][None, :, None]
        correction = propagated.new_zeros(propagated.shape)
        correction.index_add_(1, source, correction_edge)
        return propagated - correction

    def reconstruction_loss(self, spliced, mask, *, reduction='mean'):
        return torch.nn.functional.mse_loss(
            self.forward_residual(spliced)[mask],
            self.standardized_target(spliced)[mask],
            reduction=reduction,
        )


class BeelineGRN(GRN):
    """Kairos-GRN with a nonnegative TF-to-target support mask on BEELINE."""

    def __init__(self, train_s, route, prior):
        super().__init__(train_s, route)
        prior = torch.as_tensor(prior, dtype=torch.float32).clone()
        if prior.shape != (self.n_tfs, self.n_genes) or not torch.isfinite(prior).all() or (prior < 0).any():
            raise ValueError('Nonnegative TF x target ATAC weights required')
        lookup = {str(g).strip().upper(): i for i, g in enumerate(route.genes)}
        for f, g in enumerate(route.tf_genes):
            if str(g).strip().upper() in lookup:
                prior[f, lookup[str(g).strip().upper()]] = 0
        support = prior > 0
        if not support.any():
            raise ValueError('Empty nonself ATAC support')
        self.register_buffer('tf_target_prior_values', prior)
        self.register_buffer('tf_target_support', support)
        self.tf_target_initial_raw.copy_(prior * 0.02)
        with torch.no_grad():
            self.raw_tf_target.copy_(self.tf_target_initial_raw)
            self.initial_tf_target.copy_(self.tf_target_adjacency())

    def tf_target_adjacency(self):
        return self.raw_tf_target.tanh() * self.tf_target_support

    def sparsity_loss(self):
        return self.tf_target_adjacency()[self.tf_target_support].abs().mean()


KairosGRN = GRN
KairosBeelineGRN = BeelineGRN
