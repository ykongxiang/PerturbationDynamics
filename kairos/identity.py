"""Eight-dimensional gene identity from one co-expression layer (scale 0.2)."""
import torch
from torch import nn

@torch.no_grad()
def build_coexpression_graph(expression, *, block_size=256):
    """Build source->target |Pearson| top-k edges from observations x genes.

    The caller supplies only its fitting observations, in model gene
    order. Constant genes receive no cross-gene edges. Blocks avoid allocating
    the complete genes x genes correlation matrix; ties use source gene order.
    Self loops are added exactly once by the embedding, outside this top-k.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    values = torch.as_tensor(expression).detach().to(device='cpu', dtype=torch.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1 or (not torch.isfinite(values).all()):
        raise ValueError('Coexpression needs finite observations x genes, at least two observations')
    values = values - values.mean(0)
    norm = values.norm(dim=0)
    values = values / norm.clamp_min(torch.finfo(values.dtype).tiny)
    genes = values.shape[1]
    sources, targets, weights = ([], [], [])
    count = min(20, genes - 1)
    for start in range(0, genes, block_size):
        stop = min(start + block_size, genes)
        corr = (values[:, start:stop].T @ values).abs().clamp_max(1)
        corr[torch.arange(stop - start), torch.arange(start, stop)] = -1
        selected = torch.argsort(corr, dim=1, descending=True, stable=True)[:, :count]
        strength = corr.gather(1, selected)
        keep = strength > .4
        sources.append(selected[keep])
        targets.append(torch.arange(start, stop)[:, None].expand_as(selected)[keep])
        weights.append(strength[keep].float())
    return dict(num_genes=genes, edge_index=torch.stack((torch.cat(sources), torch.cat(targets))), edge_weight=torch.cat(weights))

class CoexpressionGeneEmbedding(nn.Module):
    """E_base + scale * SGConv(E_position, fixed coexpression graph).

    Seed tables and feature transforms train with the downstream task. Graph
    edges stay fixed and are checkpoint buffers. The output is a genes x dim
    table shared by all observations, conditions and ODE evaluations.
    """

    def __init__(self, num_genes, graph):
        embedding_dim, layers, graph_scale = 8, 1, .2
        super().__init__()
        if num_genes < 1 or embedding_dim < 1 or graph['num_genes'] != num_genes:
            raise ValueError('Coexpression graph must match the model gene axis')
        edges = torch.as_tensor(graph['edge_index']).detach().cpu().clone()
        weights = torch.as_tensor(graph['edge_weight'], dtype=torch.float32).detach().cpu().clone()
        if edges.dtype != torch.long or edges.ndim != 2 or edges.shape[0] != 2 or (weights.shape != (edges.shape[1],)) or (not torch.isfinite(weights).all()) or (weights <= 0).any() or (weights > 1).any() or (edges < 0).any() or (edges >= num_genes).any() or (edges[0] == edges[1]).any() or (edges.unique(dim=1).shape[1] != edges.shape[1]):
            raise ValueError('Invalid coexpression edges: require unique nonself indices and weights in (0, 1]')
        self.num_embeddings, self.embedding_dim = (num_genes, embedding_dim)
        self.base = nn.Embedding(num_genes, embedding_dim)
        nn.init.normal_(self.base.weight, std=0.02)
        with torch.random.fork_rng(devices=[]):
            self.position = nn.Embedding(num_genes, embedding_dim)
            nn.init.normal_(self.position.weight, std=0.02)
            self.layers = nn.ModuleList((nn.Linear(embedding_dim, embedding_dim) for _ in range(layers)))
        self.register_buffer('edge_index', edges)
        self.register_buffer('edge_weight', weights)
        self.register_buffer('graph_scale', torch.tensor(float(graph_scale)))

    @property
    def weight(self):
        loops = torch.arange(self.num_embeddings, device=self.edge_index.device)
        source = torch.cat((self.edge_index[0], loops))
        target = torch.cat((self.edge_index[1], loops))
        weights = torch.cat((self.edge_weight, self.edge_weight.new_ones(len(loops))))
        degree = weights.new_zeros(self.num_embeddings).index_add(0, target, weights)
        inverse = degree.rsqrt()
        normalized = weights * inverse[source] * inverse[target]
        value = self.position.weight
        for i, layer in enumerate(self.layers):
            value = layer(torch.zeros_like(value).index_add(0, target, value[source] * normalized[:, None]))
            if i < len(self.layers) - 1:
                value = value.relu()
        return self.base.weight + self.graph_scale * value

    def forward(self, indices):
        return nn.functional.embedding(indices, self.weight)
