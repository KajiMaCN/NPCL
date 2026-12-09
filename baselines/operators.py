"""Leakage-safe adapters for recent graph and hypergraph architectures.

The adapters preserve each paper's distinguishing propagation operator while
sharing the exact local query protocol.  They are trained from random
initialization; no released checkpoint, transfer data, or endpoint decoder is
used.  A target can receive a non-constant score only through a reached state.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from npcl.data import Graph as GraphBatch
from npcl.model import TypedNodeEncoder


@dataclass(frozen=True)
class PreparedDiseaseHypergraph:
    node_to_edge: tuple[torch.Tensor, ...]
    edge_to_node: tuple[torch.Tensor, ...]
    disease_nodes: torch.Tensor
    num_hyperedges: int
    num_incidences: int


def prepare_hypergraph(graph: GraphBatch) -> PreparedDiseaseHypergraph:
    disease_nodes = torch.nonzero(graph.node_type == 2, as_tuple=False).flatten()
    num_nodes = graph.x.size(0)
    num_hyperedges = disease_nodes.numel()
    disease_position = torch.full(
        (num_nodes,), -1, dtype=torch.long, device=graph.x.device
    )
    disease_position[disease_nodes] = torch.arange(
        num_hyperedges, device=graph.x.device
    )
    source, destination = graph.edge_index
    role_pairs = []
    for relation in (2, 4):
        selected = graph.edge_type == relation
        role_pairs.append(
            (disease_position[destination[selected]], source[selected])
        )
    role_pairs.append(
        (torch.arange(num_hyperedges, device=graph.x.device), disease_nodes)
    )

    all_edges = torch.cat([pair[0] for pair in role_pairs])
    all_nodes = torch.cat([pair[1] for pair in role_pairs])
    edge_degree = torch.bincount(
        all_edges, minlength=num_hyperedges
    ).to(graph.x.dtype).clamp_min(1.0)
    node_degree = torch.bincount(
        all_nodes, minlength=num_nodes
    ).to(graph.x.dtype).clamp_min(1.0)

    node_to_edge = []
    edge_to_node = []
    for hyperedge_ids, node_ids in role_pairs:
        values = torch.rsqrt(
            edge_degree[hyperedge_ids] * node_degree[node_ids]
        )
        indices = torch.stack((hyperedge_ids, node_ids))
        incidence = torch.sparse_coo_tensor(
            indices,
            values,
            (num_hyperedges, num_nodes),
            device=graph.x.device,
        ).coalesce()
        node_to_edge.append(incidence)
        edge_to_node.append(incidence.transpose(0, 1).coalesce())

    return PreparedDiseaseHypergraph(
        node_to_edge=tuple(node_to_edge),
        edge_to_node=tuple(edge_to_node),
        disease_nodes=disease_nodes,
        num_hyperedges=num_hyperedges,
        num_incidences=all_nodes.numel(),
    )


@dataclass(frozen=True)
class PreparedTypedGraph:
    unique_source: torch.Tensor
    unique_relation: torch.Tensor
    edge_to_unique: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    relation: torch.Tensor
    num_nodes: int
    num_edges: int


@dataclass(frozen=True)
class PreparedSuiteHypergraph:
    edge_graph: PreparedTypedGraph
    disease: PreparedDiseaseHypergraph

    @property
    def num_nodes(self) -> int:
        return self.edge_graph.num_nodes

    @property
    def num_edges(self) -> int:
        return self.edge_graph.num_edges


def sparse_batch_mm(matrix: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    queries, input_size, dim = states.shape
    dense = states.permute(1, 0, 2).reshape(input_size, queries * dim)
    output = torch.sparse.mm(matrix.to(states.dtype), dense)
    return output.reshape(matrix.size(0), queries, dim).permute(1, 0, 2)


class StrictQueryReasoner(nn.Module):
    """Common source masking and arrival-only readout for all SOTA adapters."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_relations: int = 6,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_layers = num_layers
        self.dropout = dropout
        self.encoder = TypedNodeEncoder(in_dim, hidden_dim)
        self.query = nn.Parameter(torch.empty(hidden_dim))
        self.source_boundary = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.target_gate = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.readout_norm = nn.LayerNorm(hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.query, std=0.02)

    def prepare_graph(self, graph: GraphBatch) -> PreparedTypedGraph:
        keys, inverse = (graph.edge_index[0] * self.num_relations + graph.edge_type).unique(return_inverse=True)
        return PreparedTypedGraph(
            unique_source=keys // self.num_relations,
            unique_relation=keys % self.num_relations,
            edge_to_unique=inverse,
            source=graph.edge_index[0],
            destination=graph.edge_index[1],
            relation=graph.edge_type,
            num_nodes=graph.x.size(0),
            num_edges=graph.edge_index.size(1),
        )

    def encode_nodes(self, graph: GraphBatch) -> torch.Tensor:
        return self.encoder(graph.x, graph.node_type)

    @staticmethod
    def valid_edges(
        graph: PreparedTypedGraph, source_ids: torch.Tensor
    ) -> torch.Tensor:
        # Remove every observed Drug->Target fact of the query source and all
        # matching inverse facts, not merely the candidate pair.
        forward = (
            (graph.relation.unsqueeze(0) == 0)
            & (graph.source.unsqueeze(0) == source_ids.unsqueeze(1))
        )
        reverse = (
            (graph.relation.unsqueeze(0) == 1)
            & (graph.destination.unsqueeze(0) == source_ids.unsqueeze(1))
        )
        return ~(forward | reverse)

    @staticmethod
    def aggregate_edges(
        messages: torch.Tensor,
        graph: PreparedTypedGraph,
        valid: torch.Tensor,
        weights: torch.Tensor | None = None,
        mean: bool = True,
    ) -> torch.Tensor:
        queries, edges, dim = messages.shape
        offsets = torch.arange(queries, device=messages.device).unsqueeze(1) * graph.num_nodes
        destination = graph.destination.unsqueeze(0) + offsets
        flat_index = destination.expand(queries, edges)[valid]
        selected = messages[valid]
        if weights is not None:
            selected = selected * weights[valid].unsqueeze(-1)
        output = messages.new_zeros(queries * graph.num_nodes, dim)
        output.index_add_(0, flat_index, selected)
        if mean:
            denominator = messages.new_zeros(queries * graph.num_nodes)
            edge_weight = (
                torch.ones_like(flat_index, dtype=messages.dtype)
                if weights is None
                else weights[valid]
            )
            denominator.index_add_(0, flat_index, edge_weight)
            output = output / denominator.clamp_min(1e-8).unsqueeze(-1)
        return output.view(queries, graph.num_nodes, dim)

    def initialize(
        self, node_context: torch.Tensor, source_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries = source_ids.numel()
        boundary = self.source_boundary(node_context[source_ids]) + self.query
        states = node_context.new_zeros(queries, node_context.size(0), self.hidden_dim)
        states[torch.arange(queries, device=node_context.device), source_ids] = boundary
        return states, boundary

    @staticmethod
    def reinsert_source(
        states: torch.Tensor, source_ids: torch.Tensor, boundary: torch.Tensor
    ) -> torch.Tensor:
        states = states.clone()
        states[torch.arange(states.size(0), device=states.device), source_ids] = boundary
        return states

    def propagate(
        self,
        node_context: torch.Tensor,
        graph: PreparedTypedGraph,
        source_ids: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def score_links(
        self,
        node_context: torch.Tensor,
        graph,
        source_ids: torch.Tensor,
        links: torch.Tensor,
    ) -> torch.Tensor:
        link_sources = links[:, 0].contiguous()
        local_source = torch.searchsorted(source_ids, link_sources)
        if not torch.equal(source_ids[local_source], link_sources):
            raise ValueError("Every link source must occur in sorted source_ids")
        states = self.propagate(node_context, graph, source_ids)
        arrival = states[local_source, links[:, 1]]
        target_context = node_context[links[:, 1]]
        gate = torch.sigmoid(self.target_gate(target_context))
        active = arrival.norm(dim=-1, keepdim=True) > 0
        evidence = self.readout_norm(arrival + arrival * gate)
        evidence = evidence * active.to(evidence.dtype)
        return self.readout(evidence).squeeze(-1)


class FlockAdapter(StrictQueryReasoner):
    """ICLR'26 Flock: expected random-walk recording with a recurrent encoder."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relation = nn.Embedding(self.num_relations, self.hidden_dim)
        self.walk_cell = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.walk_norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )

    def propagate(self, node_context, graph, source_ids):
        states, boundary = self.initialize(node_context, source_ids)
        valid = self.valid_edges(graph, source_ids)
        for norm in self.walk_norms:
            old = states[:, graph.unique_source]
            record = self.relation(graph.unique_relation).unsqueeze(0).expand(old.size(0), -1, -1)
            messages = self.walk_cell(
                record.reshape(-1, self.hidden_dim), old.reshape(-1, self.hidden_dim)
            ).view_as(old)
            messages = messages * (old.norm(dim=-1, keepdim=True) > 0)
            states = self.aggregate_edges(messages.index_select(1, graph.edge_to_unique), graph, valid, mean=True)
            active = states.norm(dim=-1, keepdim=True) > 0
            states = norm(states) * active
            states = self.reinsert_source(states, source_ids, boundary)
        return states


class DirectedSheafAdapter(StrictQueryReasoner):
    """ICLR'26 Sheaves Reloaded: complex directional sheaf diffusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.restriction = nn.Parameter(
            torch.ones(self.num_layers, self.num_relations, self.hidden_dim)
        )
        self.charge = nn.Parameter(torch.full((self.num_relations,), 0.25))
        self.real_update = nn.ModuleList(
            [nn.Linear(self.hidden_dim * 2, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )
        self.imag_update = nn.ModuleList(
            [nn.Linear(self.hidden_dim * 2, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )

    def propagate(self, node_context, graph, source_ids):
        real, boundary = self.initialize(node_context, source_ids)
        imag = torch.zeros_like(real)
        valid = self.valid_edges(graph, source_ids)
        direction = torch.where(graph.unique_relation.remainder(2) == 0, 1.0, -1.0)
        angle = 2 * math.pi * self.charge[graph.unique_relation] * direction
        phase_real, phase_imag = angle.cos(), angle.sin()
        for layer in range(self.num_layers):
            scale = torch.tanh(self.restriction[layer, graph.unique_relation]).unsqueeze(0)
            src_real = real[:, graph.unique_source] * scale
            src_imag = imag[:, graph.unique_source] * scale
            msg_real = src_real * phase_real.view(1, -1, 1) - src_imag * phase_imag.view(1, -1, 1)
            msg_imag = src_real * phase_imag.view(1, -1, 1) + src_imag * phase_real.view(1, -1, 1)
            agg_real = self.aggregate_edges(msg_real.index_select(1, graph.edge_to_unique), graph, valid, mean=True)
            agg_imag = self.aggregate_edges(msg_imag.index_select(1, graph.edge_to_unique), graph, valid, mean=True)
            active = (agg_real.norm(dim=-1, keepdim=True) + agg_imag.norm(dim=-1, keepdim=True)) > 0
            real = torch.tanh(self.real_update[layer](torch.cat((real, agg_real), dim=-1))) * active
            imag = torch.tanh(self.imag_update[layer](torch.cat((imag, agg_imag), dim=-1))) * active
            real = self.reinsert_source(real, source_ids, boundary)
            imag = self.reinsert_source(imag, source_ids, torch.zeros_like(boundary))
        return real + imag


class EpiGNNAdapter(StrictQueryReasoner):
    """ICLR'25 EpiGNN: prototype-simplex messages and entropy aggregation."""

    def __init__(self, *args, facets: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hidden_dim % facets:
            raise ValueError("hidden_dim must be divisible by facets")
        self.facets = facets
        self.prototype_dim = self.hidden_dim // facets
        self.relation_prototypes = nn.Parameter(
            torch.empty(self.num_layers, self.num_relations, facets, self.prototype_dim)
        )
        self.mix = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )
        nn.init.xavier_uniform_(self.relation_prototypes)

    def propagate(self, node_context, graph, source_ids):
        states, boundary = self.initialize(node_context, source_ids)
        valid = self.valid_edges(graph, source_ids)
        for layer in range(self.num_layers):
            source = states[:, graph.unique_source].view(
                states.size(0), graph.unique_source.numel(), self.facets, self.prototype_dim
            )
            active = source.norm(dim=(-1, -2), keepdim=True) > 0
            source_prob = F.softmax(source, dim=-1)
            relation_prob = F.softmax(
                self.relation_prototypes[layer, graph.unique_relation], dim=-1
            ).unsqueeze(0)
            composed = source_prob * relation_prob
            composed = composed / composed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            entropy = -(composed * composed.clamp_min(1e-8).log()).sum(dim=(-1, -2))
            confidence = torch.exp(-entropy)
            messages = composed.reshape(states.size(0), graph.unique_source.numel(), self.hidden_dim)
            messages = self.mix[layer](messages) * active.reshape(states.size(0), graph.unique_source.numel(), 1)
            states = self.aggregate_edges(messages.index_select(1, graph.edge_to_unique), graph, valid, weights=confidence.index_select(1, graph.edge_to_unique), mean=True)
            states = states * (states.norm(dim=-1, keepdim=True) > 0)
            states = self.reinsert_source(states, source_ids, boundary)
        return states


class CUSPAdapter(StrictQueryReasoner):
    """ICLR'25 CUSP: curvature-gated multi-band polynomial filtering."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relation_curvature = nn.Parameter(torch.zeros(self.num_relations))
        self.filter_weight = nn.Parameter(torch.zeros(self.num_layers, 3))
        self.filter_linear = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )

    def propagate(self, node_context, graph, source_ids):
        states, boundary = self.initialize(node_context, source_ids)
        valid = self.valid_edges(graph, source_ids)
        curvature = torch.sigmoid(self.relation_curvature[graph.relation]).view(1, -1, 1)
        for layer in range(self.num_layers):
            message = states[:, graph.source] * curvature
            one_hop = self.aggregate_edges(message, graph, valid, mean=True)
            second_message = one_hop[:, graph.source] * curvature
            two_hop = self.aggregate_edges(second_message, graph, valid, mean=True)
            bands = torch.stack((states, one_hop, two_hop - one_hop), dim=0)
            weights = F.softmax(self.filter_weight[layer], dim=0).view(3, 1, 1, 1)
            states = self.filter_linear[layer]((bands * weights).sum(dim=0))
            active = (one_hop.norm(dim=-1, keepdim=True) + two_hop.norm(dim=-1, keepdim=True)) > 0
            states = self.norms[layer](F.gelu(states)) * active
            states = self.reinsert_source(states, source_ids, boundary)
        return states


class HypergraphReasonerBase(StrictQueryReasoner):
    def prepare_graph(self, graph: GraphBatch) -> PreparedSuiteHypergraph:
        return PreparedSuiteHypergraph(
            edge_graph=super().prepare_graph(graph),
            disease=prepare_hypergraph(graph),
        )

    @staticmethod
    def role_aggregate(
        states: torch.Tensor,
        matrices: tuple[torch.Tensor, ...],
        transforms: nn.ModuleList,
    ) -> torch.Tensor:
        output_size = matrices[0].size(0)
        output = states.new_zeros(states.size(0), output_size, states.size(-1))
        for role, matrix in enumerate(matrices):
            output = output + sparse_batch_mm(matrix, transforms[role](states))
        return output


class HYPERAdapter(HypergraphReasonerBase):
    """ICLR'26 HYPER: ordered all-but-one hyperedge messages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n2e = nn.ModuleList([
            nn.ModuleList([nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(3)])
            for _ in range(self.num_layers)
        ])
        self.e2n = nn.ModuleList([
            nn.ModuleList([nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(3)])
            for _ in range(self.num_layers)
        ])
        self.position = nn.Parameter(torch.empty(3, self.hidden_dim))
        self.updates = nn.ModuleList(
            [nn.GRUCell(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)]
        )
        nn.init.normal_(self.position, std=0.02)

    def propagate(self, node_context, graph, source_ids):
        states, boundary = self.initialize(node_context, source_ids)
        disease = graph.disease
        for layer in range(self.num_layers):
            role_inputs = []
            total = states.new_zeros(states.size(0), disease.num_hyperedges, self.hidden_dim)
            for role, incidence in enumerate(disease.node_to_edge):
                active_nodes = (states.norm(dim=-1, keepdim=True) > 0).to(states.dtype)
                projected = self.n2e[layer][role](
                    states + active_nodes * self.position[role]
                ) * active_nodes
                contribution = sparse_batch_mm(incidence, projected)
                role_inputs.append(contribution)
                total = total + contribution
            reply = torch.zeros_like(states)
            for role, incidence in enumerate(disease.edge_to_node):
                # Ordered all-but-one: a role never echoes its own aggregate.
                reply = reply + sparse_batch_mm(
                    incidence, self.e2n[layer][role](total - role_inputs[role])
                )
            active = reply.norm(dim=-1, keepdim=True) > 0
            states = self.updates[layer](
                reply.reshape(-1, self.hidden_dim), states.reshape(-1, self.hidden_dim)
            ).view_as(states) * active
            states = self.reinsert_source(states, source_ids, boundary)
        return states


class DSHNAdapter(HypergraphReasonerBase):
    """ICLR'26 DSHN: complex directional sheaf diffusion on disease hyperedges."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.restriction = nn.Parameter(torch.ones(self.num_layers, 3, self.hidden_dim))
        self.charge = nn.Parameter(torch.tensor(0.25))
        self.updates = nn.ModuleList(
            [nn.Linear(self.hidden_dim * 2, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )

    def propagate(self, node_context, graph, source_ids):
        real, boundary = self.initialize(node_context, source_ids)
        imag = torch.zeros_like(real)
        phase = torch.exp(torch.complex(torch.tensor(0.0, device=real.device), -2 * math.pi * self.charge))
        disease = graph.disease
        for layer in range(self.num_layers):
            edge = torch.complex(
                real.new_zeros(real.size(0), disease.num_hyperedges, self.hidden_dim),
                real.new_zeros(real.size(0), disease.num_hyperedges, self.hidden_dim),
            )
            for role, incidence in enumerate(disease.node_to_edge):
                state = torch.complex(real, imag) * torch.tanh(self.restriction[layer, role])
                role_phase = phase if role == 0 else torch.ones_like(phase)
                edge = edge + sparse_batch_mm(incidence, state * role_phase)
            reply = torch.zeros_like(torch.complex(real, imag))
            for role, incidence in enumerate(disease.edge_to_node):
                role_phase = phase.conj() if role == 0 else torch.ones_like(phase)
                reply = reply + sparse_batch_mm(
                    incidence,
                    edge * role_phase * torch.tanh(self.restriction[layer, role]),
                )
            active = reply.abs().norm(dim=-1, keepdim=True) > 0
            fused = self.updates[layer](torch.cat((reply.real, reply.imag), dim=-1))
            real = torch.tanh(fused) * active
            imag = torch.tanh(reply.imag) * active
            real = self.reinsert_source(real, source_ids, boundary)
            imag = self.reinsert_source(imag, source_ids, torch.zeros_like(boundary))
        return real + imag


class SemanticHypergraphReasonerAdapter(HypergraphReasonerBase):
    """KDD'25 NS-HART: semantic-role V2E/E2V nested attention.

    The released model samples a query-centered semantic hypergraph and uses a
    Transformer ``[CLS]`` token inside every hyperedge before sending attended
    hyperedge states back to vertices.  Here the disease incidences are already
    the protocol's fixed query subgraph, so we keep the semantic role tokens,
    hyperedge Transformer, and alternating V2E/E2V attention without importing
    its dataset-specific sampler or candidate endpoint decoder.
    """

    def __init__(self, *args, heads: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.role_semantics = nn.Parameter(torch.empty(3, self.hidden_dim))
        self.v2e_value = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                        for _ in range(3)
                    ]
                )
                for _ in range(self.num_layers)
            ]
        )
        self.v2e_key = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                        for _ in range(3)
                    ]
                )
                for _ in range(self.num_layers)
            ]
        )
        self.edge_cls = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=False) for _ in range(self.num_layers)]
        )
        self.edge_transformers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.hidden_dim,
                    nhead=heads,
                    dim_feedforward=self.hidden_dim * 2,
                    dropout=self.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.e2v_value = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                        for _ in range(3)
                    ]
                )
                for _ in range(self.num_layers)
            ]
        )
        self.e2v_key = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                        for _ in range(3)
                    ]
                )
                for _ in range(self.num_layers)
            ]
        )
        self.node_updates = nn.ModuleList(
            [nn.GRUCell(self.hidden_dim, self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.node_norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)]
        )
        nn.init.normal_(self.role_semantics, std=0.02)

    @staticmethod
    def attended_incidence(
        incidence: torch.Tensor,
        values: torch.Tensor,
        gates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        joined = sparse_batch_mm(incidence, torch.cat((values * gates, gates), dim=-1))
        denominator = joined[..., -1:]
        return joined[..., :-1] / denominator.clamp_min(1e-8), denominator

    def propagate(self, node_context, graph, source_ids):
        states, boundary = self.initialize(node_context, source_ids)
        disease = graph.disease
        scale = self.hidden_dim**-0.5
        queries = states.size(0)
        edges = disease.num_hyperedges

        for layer in range(self.num_layers):
            role_edges = []
            edge_strength = states.new_zeros(queries, edges, 1)
            query_token = boundary.unsqueeze(1)
            node_active = states.norm(dim=-1, keepdim=True) > 0
            for role, incidence in enumerate(disease.node_to_edge):
                semantic = states + node_active * self.role_semantics[role]
                value = self.v2e_value[layer][role](semantic) * node_active
                key = self.v2e_key[layer][role](semantic)
                gate = torch.sigmoid((key * query_token).sum(dim=-1, keepdim=True) * scale)
                gate = gate * node_active
                role_edge, denominator = self.attended_incidence(incidence, value, gate)
                role_edges.append(role_edge)
                edge_strength = edge_strength + denominator

            edge_active = edge_strength > 0
            cls = self.edge_cls[layer](boundary).unsqueeze(1).expand(-1, edges, -1)
            tokens = torch.stack((cls, *role_edges), dim=2)
            transformed = self.edge_transformers[layer](
                tokens.reshape(queries * edges, 4, self.hidden_dim)
            ).reshape(queries, edges, 4, self.hidden_dim)
            edge_states = transformed[:, :, 0] * edge_active

            reply = torch.zeros_like(states)
            for role, incidence in enumerate(disease.edge_to_node):
                value = self.e2v_value[layer][role](edge_states)
                key = self.e2v_key[layer][role](edge_states)
                gate = torch.sigmoid((key * query_token).sum(dim=-1, keepdim=True) * scale)
                gate = gate * edge_active
                reply = reply + self.attended_incidence(incidence, value, gate)[0]

            arrived = reply.norm(dim=-1, keepdim=True) > 0
            states = self.node_updates[layer](
                reply.reshape(-1, self.hidden_dim), states.reshape(-1, self.hidden_dim)
            ).view_as(states)
            states = self.node_norms[layer](states) * arrived
            states = self.reinsert_source(states, source_ids, boundary)
        return states


SOTA_MODELS = {
    "flock26": FlockAdapter,
    "hyper26": HYPERAdapter,
    "dshn26": DSHNAdapter,
    "dsnn26": DirectedSheafAdapter,
    "epignn25": EpiGNNAdapter,
    "cusp25": CUSPAdapter,
    "shr25": SemanticHypergraphReasonerAdapter,
}
