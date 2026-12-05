"""Kairos: continuous-time gene-space perturbation dynamics.

The vector field aggregates, over the signed interaction matrix diag(a) + W,
the expression of every gene (and its learned 8-dimensional encoding), an
8-dimensional co-expression gene identity and an 8-dimensional perturbation
message. A shared 17 -> 32 -> 1 GELU receiver turns the aggregated messages
into the velocity of each gene, and the velocity is integrated with RK4.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .identity import CoexpressionGeneEmbedding
from .integration import rk4

CHANNELS = 8


class GeneSpecificEncoder(nn.Module):
    """Per-gene bias-free 1 -> 2 -> 8 GELU expression encoder."""

    def __init__(self, genes):
        super().__init__()
        self.first = nn.Parameter(torch.empty(genes, 2))
        self.last = nn.Parameter(torch.empty(genes, 2, CHANNELS))
        nn.init.uniform_(self.first, -1.0, 1.0)
        nn.init.uniform_(self.last, -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))

    def forward(self, state):
        hidden = F.gelu(state.unsqueeze(-1) * self.first)
        return torch.einsum('...gh,ghc->...gc', hidden, self.last)


def _reserve_initial_draws(feature_dim):
    """Advance the RNG through the fixed initialisation draws."""
    for fan_in, fan_out in ((1, 32), (32, 1), (2, 32), (32, 1), (feature_dim, 1)):
        nn.init.kaiming_uniform_(torch.empty(fan_out, fan_in), a=math.sqrt(5))


class Dynamics(nn.Module):
    """Gene interaction vector field dx/dt = f(x; a, W, perturbation).

    Aggregated messages carry 25 channels per gene: the expression itself, its
    8-dimensional encoding, the 8-dimensional gene identity and the
    8-dimensional perturbation message.
    """

    def __init__(self, a, W, feature_dim, coexpression_graph, *, substeps=32, seed=0):
        super().__init__()
        if W.shape != (len(a), len(a)) or not torch.isfinite(W).all() or not torch.isfinite(a).all():
            raise ValueError('Finite a and square W in model gene order required')
        self.substeps, self.recompute, self.checkpoint_steps = substeps, True, 1
        self.a = nn.Parameter(a.detach().clone())
        self.register_buffer('offdiag', 1 - torch.eye(len(a), device=W.device, dtype=W.dtype))
        self.W = nn.Parameter(W.detach().clone() * self.offdiag)
        _reserve_initial_draws(feature_dim)
        self.gene_identity = CoexpressionGeneEmbedding(len(a), coexpression_graph)
        self.input = nn.Linear(feature_dim, CHANNELS, bias=False)
        nn.init.zeros_(self.input.weight)
        self.receiver = nn.Sequential(
            nn.Linear(1 + 2 * CHANNELS, 32, bias=False),
            nn.GELU(),
            nn.Linear(32, 1, bias=False),
        )
        nn.init.zeros_(self.receiver[-1].weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(78000 + seed)
            self.source_encoder = GeneSpecificEncoder(len(a)).to(dtype=a.dtype, device=a.device)

    def interaction(self):
        """Signed interaction matrix diag(a) + W with a zero-diagonal W."""
        return torch.diag(self.a) + self.W * self.offdiag

    def node_features(self, state, perturbation=None):
        """Per-gene source channels: expression, encoding, identity, perturbation."""
        identity = self.gene_identity.weight.expand(*state.shape, -1)
        if perturbation is None:
            perturbation = state.new_zeros((*state.shape, CHANNELS))
        return torch.cat((state.unsqueeze(-1), self.source_encoder(state), identity, perturbation), dim=-1)

    def decode(self, message):
        """Velocity from aggregated 25-channel messages."""
        static = F.linear(message[..., 1 + CHANNELS:], self.receiver[0].weight[:, 1:])
        return self.respond(message[..., 0], message[..., 1:1 + CHANNELS], static)

    def respond(self, linear, expression, static):
        """Linear aggregation plus the receiver response.

        linear: aggregated expression, (..., genes).
        expression: aggregated expression encoding, (..., genes, 8).
        static: receiver pre-activation from identity and perturbation messages, (..., genes, 32).
        """
        hidden = expression.repeat_interleave(4, dim=-1) * self.receiver[0].weight[:, 0] + static
        return linear + self.receiver[1:](hidden).squeeze(-1)

    def static_input(self, matrix, perturbation=None):
        """Receiver pre-activation contributed by identity and perturbation messages."""
        weight = self.receiver[0].weight[:, 1:]
        static = F.linear(matrix @ self.gene_identity.weight, weight[:, :CHANNELS])
        if perturbation is None:
            return static
        message = torch.einsum('...jc,ij->...ic', perturbation, matrix) + perturbation
        return static + F.linear(message, weight[:, CHANNELS:])

    def integration_drift(self, perturbation=None):
        """Velocity function with the state-independent messages factored out."""
        matrix = self.interaction()
        static = self.static_input(matrix, perturbation)

        def derivative(_time, state):
            encoded = self.source_encoder(state)
            return self.respond(state @ matrix.T, torch.einsum('...jc,ij->...ic', encoded, matrix), static)

        return derivative

    def drift(self, state, perturbation=None):
        return self.integration_drift(perturbation)(0.0, state)

    def forward(self, state, dt, perturbation=None):
        return rk4(
            self.integration_drift(perturbation),
            state,
            0.0,
            dt,
            self.substeps,
            self.recompute,
            checkpoint_steps=self.checkpoint_steps,
        )

    def generator(self):
        return torch.func.jacrev(self.drift, chunk_size=32)(self.a.new_zeros(len(self.a)))

    def identity_penalty(self):
        return self.receiver[-1].weight.square().sum()


def chemical_input(model, features):
    """Chemical perturbations act on every gene (L1000, Epi88)."""
    return model.input(features).unsqueeze(-2).expand(*features.shape[:-1], len(model.a), CHANNELS)


def target_input(model, features, target_mask):
    """Genetic knockouts act only on the annotated target genes (dyngen)."""
    return model.input(features).unsqueeze(-2) * target_mask.unsqueeze(-1)
