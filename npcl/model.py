"""NPCL: typed hypergraph propagation, metapath instances and low-rank fusion.

Internal names drug, disease, td/dd and motif denote source, mediator,
typed incidence and metapath instance, respectively.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TypedNodeEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.projection = nn.Linear(in_dim, hidden_dim, bias=False)
        self.type_scale = nn.Embedding(3, hidden_dim)
        self.type_bias = nn.Embedding(3, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.zeros_(self.type_scale.weight)
        nn.init.normal_(self.type_bias.weight, std=0.02)

    def forward(self, x, node_type):
        x = F.layer_norm(x, (x.size(-1),))
        h = self.projection(x) * (1 + torch.tanh(self.type_scale(node_type)))
        return self.norm(F.gelu(h + self.type_bias(node_type)))


class TypeLocalEncoder(nn.Module):
    """NoncoRNA's existing RNA/drug/phenotype attribute blocks."""

    def __init__(self, hidden_dim, rank=16, widths=(640, 2057, 64)):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(w, rank, bias=False),
                    nn.GELU(),
                    nn.Linear(rank, hidden_dim, bias=False),
                )
                for w in widths
            ]
        )
        self.type_scale = nn.Embedding(3, hidden_dim)
        self.type_bias = nn.Embedding(3, hidden_dim)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in widths])
        nn.init.zeros_(self.type_scale.weight)
        nn.init.normal_(self.type_bias.weight, std=0.02)
        offsets = np.cumsum((0, *widths))
        self.slices = list(zip(offsets[:-1], offsets[1:]))

    def forward(self, x, node_type):
        output = x.new_zeros(x.size(0), self.type_bias.embedding_dim)
        for kind, ((start, end), block, norm) in enumerate(
            zip(self.slices, self.blocks, self.norms)
        ):
            selected = node_type == kind
            h = block(F.layer_norm(x[selected, start:end], (int(end - start),)))
            h = h * (1 + torch.tanh(self.type_scale.weight[kind]))
            output[selected] = norm(F.gelu(h + self.type_bias.weight[kind]))
        return output


class RoleTransition(nn.Module):
    """Transform source-side into target-side states at the same mediator."""

    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim
        for name in ("message", "context", "gate_message", "gate_context"):
            setattr(self, name, nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.gate_bias = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, context):
        active = states.norm(dim=-1, keepdim=True) > 0
        signal = self.message(states)
        context = context.unsqueeze(0)
        gate = torch.sigmoid(
            (self.gate_message(signal) * self.gate_context(context)).sum(
                -1, keepdim=True
            )
            / sqrt(self.hidden_dim)
            + self.gate_bias
        )
        return (
            self.dropout(self.norm(F.gelu(signal + gate * self.context(context))))
            * active
        )


def aggregate_heads(states, scores, active, values, destinations, size, mass_basis):
    """Destination softmax and independent sigmoid-mass aggregation."""
    b, edges, heads, width = values.shape
    scores = scores.masked_fill(~active.unsqueeze(-1), -1e9)
    index = destinations.view(1, -1, 1).expand(b, -1, heads)
    maxima = scores.new_full((b, size, heads), -1e9)
    maxima.scatter_reduce_(1, index, scores, reduce="amax", include_self=True)
    exponent = torch.exp(scores - maxima.gather(1, index)) * active.unsqueeze(-1)
    denominator = scores.new_zeros(b, size, heads)
    denominator.scatter_add_(1, index, exponent)
    weights = exponent / denominator.gather(1, index).clamp_min(1e-8)
    confidence = torch.sigmoid(scores) * active.unsqueeze(-1)
    selective = states.new_zeros(b, size, heads, width)
    selective.index_add_(1, destinations, values * weights.unsqueeze(-1))
    cumulative = torch.zeros_like(selective)
    cumulative.index_add_(1, destinations, values * confidence.unsqueeze(-1))
    mass = states.new_zeros(b, size, heads)
    mass.index_add_(1, destinations, confidence)
    cumulative = cumulative / mass.clamp_min(1e-8).sqrt().unsqueeze(-1)
    cumulative = cumulative + torch.log1p(mass).unsqueeze(-1) * mass_basis.view(
        1, 1, heads, width
    )
    return selective, cumulative, mass


class IncidencePropagation(nn.Module):
    def __init__(self, hidden_dim, dropout, heads=4):
        super().__init__()
        self.hidden_dim, self.num_heads, self.head_dim = (
            hidden_dim,
            heads,
            hidden_dim // heads,
        )
        for name in ("message", "context", "attention_query", "attention_key"):
            setattr(self, name, nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.attention_bias = nn.Parameter(torch.zeros(heads))
        self.mass_basis = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.normal_(self.mass_basis, std=0.02)
        roles = torch.full((heads,), -20.0)
        roles[: heads // 2] = 20.0
        self.register_buffer("selective_bias", roles)
        self.register_buffer("mass_gate", torch.zeros(heads))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, states, matrix, context):
        matrix = matrix.coalesce()
        dst, src = matrix.indices()
        b, size = states.size(0), matrix.size(0)
        if not dst.numel():
            return states.new_zeros(b, size, self.hidden_dim)
        h = states[:, src]
        active = h.norm(dim=-1) > 0
        shape = (b, len(src), self.num_heads, self.head_dim)
        q = self.attention_query(h).view(shape)
        k = self.attention_key(context[dst]).view(
            len(src), self.num_heads, self.head_dim
        )
        scores = (q * k.unsqueeze(0)).sum(-1) / sqrt(self.head_dim)
        scores = scores + (
            matrix.values().clamp_min(1e-12).log().view(1, -1, 1)
            + self.attention_bias.view(1, 1, -1)
        )
        selected, summed, mass = aggregate_heads(
            states,
            scores,
            active,
            self.message(h).view(shape),
            dst,
            size,
            self.mass_basis,
        )
        # Keep the original fixed sigmoid gates for checkpoint equivalence.
        gate = torch.sigmoid(
            self.selective_bias.view(1, 1, -1)
            + self.mass_gate.view(1, 1, -1) * torch.log1p(mass)
        )
        aggregate = (
            gate.unsqueeze(-1) * selected + (1 - gate).unsqueeze(-1) * summed
        ).reshape(b, size, -1)
        arrived = mass.sum(-1, keepdim=True) > 0
        strength = torch.tanh(
            aggregate.norm(dim=-1, keepdim=True) / sqrt(self.hidden_dim)
        )
        output = self.norm(
            F.gelu(aggregate + strength * self.context(context).unsqueeze(0))
        )
        return self.dropout(output) * arrived


class MetapathPropagation(nn.Module):
    def __init__(self, hidden_dim, dropout, heads=4):
        super().__init__()
        self.hidden_dim, self.num_heads, self.head_dim = (
            hidden_dim,
            heads,
            hidden_dim // heads,
        )
        for name in (
            "message",
            "attention_query",
            "bridge_key",
            "target_key",
            "target_context",
        ):
            setattr(self, name, nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.attention_bias = nn.Parameter(torch.zeros(heads))
        self.mass_basis = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.normal_(self.mass_basis, std=0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mediator_states, graph, context, sources):
        b, n = mediator_states.size(0), graph.motif_target.numel()
        if n == 0:
            return mediator_states.new_zeros(b, graph.num_nodes, self.hidden_dim)
        h = mediator_states[:, graph.motif_hyperedge]
        active = (h.norm(dim=-1) > 0) & (
            graph.motif_bridge[None, :] != sources[:, None]
        )
        q = self.attention_query(h).view(b, n, self.num_heads, self.head_dim)
        k = self.bridge_key(context[graph.motif_bridge]).view(
            n, self.num_heads, self.head_dim
        ) + self.target_key(context[graph.motif_target]).view(
            n, self.num_heads, self.head_dim
        )
        scores = (q * k.unsqueeze(0)).sum(-1) / sqrt(
            self.head_dim
        ) + self.attention_bias.view(1, 1, -1)
        selected, summed, mass = aggregate_heads(
            h,
            scores,
            active,
            self.message(h).view(b, n, self.num_heads, self.head_dim),
            graph.motif_target,
            graph.num_nodes,
            self.mass_basis,
        )
        half = self.num_heads // 2
        aggregate = torch.cat(
            (selected[:, :, :half], summed[:, :, half:]), dim=2
        ).reshape(b, graph.num_nodes, -1)
        strength = torch.tanh(
            aggregate.norm(dim=-1, keepdim=True) / sqrt(self.hidden_dim)
        )
        output = self.norm(
            F.gelu(aggregate + strength * self.target_context(context).unsqueeze(0))
        )
        return self.dropout(output) * (mass.sum(-1, keepdim=True) > 0)


class LowRankFusion(nn.Module):
    def __init__(self, hidden_dim, rank):
        super().__init__()
        self.encoder = nn.Linear(hidden_dim, rank, bias=False)
        self.decoder = nn.Linear(rank, hidden_dim, bias=False)
        nn.init.zeros_(self.decoder.weight)

    def forward(self, resident, incoming):
        delta = self.decoder(F.gelu(self.encoder(incoming)))
        return resident + (incoming.norm(dim=-1, keepdim=True) > 0) * delta


@dataclass
class PreparedGraph:
    drug_to_dd: torch.Tensor
    dd_to_drug: torch.Tensor
    target_to_td: torch.Tensor
    td_to_target: torch.Tensor
    disease_nodes: torch.Tensor
    motif_hyperedge: torch.Tensor
    motif_bridge: torch.Tensor
    motif_target: torch.Tensor
    num_nodes: int


def incidence(edge_ids, node_ids, n_edges, n_nodes, dtype):
    de = torch.bincount(edge_ids, minlength=n_edges).to(dtype).clamp_min(1)
    dv = torch.bincount(node_ids, minlength=n_nodes).to(dtype).clamp_min(1)
    weights = torch.rsqrt(de[edge_ids] * dv[node_ids])
    matrix = torch.sparse_coo_tensor(
        torch.stack((edge_ids, node_ids)), weights, (n_edges, n_nodes)
    ).coalesce()
    return matrix, matrix.transpose(0, 1).coalesce()


class NPCL(nn.Module):
    """Four-path model; all encoder, propagation and prediction weights train jointly."""

    def __init__(
        self,
        in_dim,
        hidden_dim=64,
        communication_rank=16,
        dropout=0.1,
        type_widths=None,
        attribute_rank=16,
    ):
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 4 or communication_rank < 1:
            raise ValueError(
                "hidden_dim must be a positive multiple of 4; rank must be positive"
            )
        self.hidden_dim = hidden_dim
        self.encoder = (
            TypedNodeEncoder(in_dim, hidden_dim)
            if type_widths is None
            else TypeLocalEncoder(hidden_dim, attribute_rank, tuple(type_widths))
        )
        self.query = nn.Parameter(torch.empty(hidden_dim))
        self.source_boundary = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.target_gate = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.readout_norm = nn.LayerNorm(hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.query, std=0.02)
        self.drug_to_dd = IncidencePropagation(hidden_dim, dropout)
        self.dd_to_drug = IncidencePropagation(hidden_dim, dropout)
        self.dd_to_td = RoleTransition(hidden_dim, dropout)
        self.td_to_target = IncidencePropagation(hidden_dim, dropout)
        self.target_to_td = IncidencePropagation(hidden_dim, dropout)
        self.path_scale = nn.Parameter(torch.zeros(4, hidden_dim))
        self.path_priority = nn.Parameter(torch.empty(4, hidden_dim))
        self.path_bias = nn.Parameter(torch.zeros(4))
        nn.init.normal_(self.path_priority, std=0.02)
        self.provenance_relay = MetapathPropagation(hidden_dim, dropout)
        self.communication_bus = LowRankFusion(hidden_dim, communication_rank)

    def encode_nodes(self, graph):
        return self.encoder(graph.x, graph.node_type)

    def prepare_graph(self, graph):
        mediators = torch.where(graph.node_type == 2)[0]
        n, m = graph.x.size(0), mediators.numel()
        positions = torch.full((n,), -1, device=graph.x.device, dtype=torch.long)
        positions[mediators] = torch.arange(m, device=graph.x.device)
        src, dst = graph.edge_index
        a, b = graph.edge_type == 2, graph.edge_type == 4
        sm, ms = incidence(positions[dst[a]], src[a], m, n, graph.x.dtype)
        tm, mt = incidence(positions[dst[b]], src[b], m, n, graph.x.dtype)
        targets = {}
        for s, t in graph.edge_index[:, graph.edge_type == 0].T.cpu().tolist():
            targets.setdefault(s, []).append(t)
        triples = [
            (h, s, t)
            for h, s in zip(positions[dst[a]].cpu().tolist(), src[a].cpu().tolist())
            for t in targets.get(s, [])
        ]
        triples = torch.tensor(
            triples, device=graph.x.device, dtype=torch.long
        ).reshape(-1, 3)
        return PreparedGraph(
            sm, ms, tm, mt, mediators, triples[:, 0], triples[:, 1], triples[:, 2], n
        )

    def propagate(self, context, graph, sources):
        batch = torch.arange(len(sources), device=context.device)
        seed = context.new_zeros(len(sources), graph.num_nodes, self.hidden_dim)
        seed[batch, sources] = self.source_boundary(context[sources]) + self.query
        mc = context[graph.disease_nodes]
        direct = self.drug_to_dd(seed, graph.drug_to_dd, mc)
        p1 = self.td_to_target(self.dd_to_td(direct, mc), graph.td_to_target, context)
        bridge = self.dd_to_drug(direct, graph.dd_to_drug, context).clone()
        bridge[batch, sources] = 0
        expanded = self.drug_to_dd(bridge, graph.drug_to_dd, mc)
        p2 = self.td_to_target(self.dd_to_td(expanded, mc), graph.td_to_target, context)
        p3 = self.td_to_target(
            self.target_to_td(p1, graph.target_to_td, mc), graph.td_to_target, context
        )
        p4 = self.provenance_relay(
            self.communication_bus(direct, expanded), graph, context, sources
        )
        feedback = self.td_to_target(
            self.target_to_td(p4, graph.target_to_td, mc), graph.td_to_target, context
        )
        p3 = self.communication_bus(p3, feedback)
        states = torch.stack((p1, p2, p3, p4), dim=2) * (
            1 + torch.tanh(self.path_scale)
        ).view(1, 1, 4, -1)
        active = states.norm(dim=-1) > 0
        priority = (states * self.path_priority.view(1, 1, 4, -1)).sum(-1) / sqrt(
            self.hidden_dim
        )
        priority = (priority + self.path_bias.view(1, 1, 4)).masked_fill(~active, -1e4)
        weights = torch.softmax(priority, dim=2) * active
        weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-8)
        return (weights.unsqueeze(-1) * states).sum(2)

    def score_links(self, context, graph, sources, links):
        if not len(links):
            return context.new_empty(0)
        local = torch.searchsorted(sources, links[:, 0].contiguous())
        if (
            not torch.all(sources[1:] > sources[:-1])
            or torch.any(local >= len(sources))
            or not torch.equal(sources[local], links[:, 0])
        ):
            raise ValueError("sources must be sorted, unique and cover links")
        states = self.propagate(context, graph, sources)
        arrived = states[local, links[:, 1]]
        gate = torch.sigmoid(self.target_gate(context[links[:, 1]]))
        return self.readout(self.readout_norm(arrived + arrived * gate)).squeeze(-1)

    @staticmethod
    def candidate_training_loss(logits, labels, links, anchor_logits, anchor_labels):
        if logits.numel() == 0:
            return logits.sum()
        losses = []
        for source in torch.unique(links[:, 0], sorted=False):
            selected = links[:, 0] == source
            p = logits[selected][labels[selected] > 0.5]
            n = logits[selected][labels[selected] <= 0.5]
            if not p.numel() or not n.numel():
                continue
            classification = 0.5 * (F.softplus(-p).mean() + F.softplus(n).mean())
            rank = 1 + torch.sigmoid(n.unsqueeze(0) - p.unsqueeze(1)).sum(1)
            ranking = torch.log(rank).mean() / torch.log(
                rank.new_tensor(float(n.numel() + 1))
            )
            losses.append(0.5 * (classification + ranking))
        candidate = (
            torch.stack(losses).mean()
            if losses
            else F.binary_cross_entropy_with_logits(logits, labels)
        )
        return 0.5 * (
            candidate + F.binary_cross_entropy_with_logits(anchor_logits, anchor_labels)
        )
