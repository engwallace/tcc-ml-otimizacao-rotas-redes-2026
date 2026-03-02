"""
Simulador de Rede de Comunicação para TCC
Análise Comparativa de Algoritmos de ML Aplicados à Otimização de Rotas

Autor: Wallace Salvador Ferreira da Silva
Centro Universitário Internacional – UNINTER
Engenharia da Computação - 2026
"""

import networkx as nx
import numpy as np
import random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import time


@dataclass
class LinkMetrics:
    """Métricas de um enlace da rede."""
    bandwidth: float          # Mbps
    current_load: float       # Fração (0-1) de utilização
    base_latency: float       # ms (latência base sem carga)
    packet_loss_rate: float   # Taxa de perda (0-1)
    jitter: float             # ms

    @property
    def effective_latency(self) -> float:
        """Latência efetiva considerando carga (modelo M/M/1)."""
        if self.current_load >= 0.99:
            return self.base_latency * 50  # Enlace saturado
        return self.base_latency / (1 - self.current_load)

    @property
    def available_bandwidth(self) -> float:
        """Largura de banda disponível."""
        return self.bandwidth * (1 - self.current_load)


@dataclass
class Packet:
    """Representação de um pacote na rede."""
    source: int
    destination: int
    size: float  # KB
    timestamp: float
    path: List[int] = field(default_factory=list)
    delivered: bool = False
    latency: float = 0.0
    hops: int = 0


@dataclass
class FlowResult:
    """Resultado de um fluxo de dados."""
    source: int
    destination: int
    path: List[int]
    total_latency: float      # ms
    packet_loss: float         # taxa (0-1)
    throughput: float          # Mbps
    hops: int
    delivered: bool
    jitter: float              # ms


class NetworkSimulator:
    """Simulador de rede de comunicação com topologia em malha."""

    def __init__(self, num_nodes: int = 16, seed: int = 42):
        self.num_nodes = num_nodes
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        random.seed(seed)
        self.graph = nx.Graph()
        self._build_mesh_topology()

    def _build_mesh_topology(self):
        """Constrói topologia em malha parcial (grid + conexões extras)."""
        side = int(np.ceil(np.sqrt(self.num_nodes)))

        # Adiciona nós
        for i in range(self.num_nodes):
            self.graph.add_node(i, label=f"R{i}")

        # Conexões em grade (grid)
        for i in range(self.num_nodes):
            row, col = divmod(i, side)
            # Conexão horizontal
            if col + 1 < side and i + 1 < self.num_nodes:
                self._add_link(i, i + 1)
            # Conexão vertical
            if i + side < self.num_nodes:
                self._add_link(i, i + side)

        # Conexões diagonais e extras para formar malha parcial
        for i in range(self.num_nodes):
            row, col = divmod(i, side)
            if row + 1 < side and col + 1 < side:
                target = (row + 1) * side + (col + 1)
                if target < self.num_nodes and self.rng.random() < 0.4:
                    self._add_link(i, target)

        # Garantir conectividade
        if not nx.is_connected(self.graph):
            components = list(nx.connected_components(self.graph))
            for idx in range(len(components) - 1):
                n1 = list(components[idx])[0]
                n2 = list(components[idx + 1])[0]
                self._add_link(n1, n2)

    def _add_link(self, u: int, v: int):
        """Adiciona enlace com métricas realistas."""
        if self.graph.has_edge(u, v):
            return
        bandwidth = self.rng.choice([100, 1000, 10000])  # 100Mbps, 1Gbps, 10Gbps
        base_latency = self.rng.uniform(0.5, 5.0)  # ms
        metrics = LinkMetrics(
            bandwidth=bandwidth,
            current_load=0.0,
            base_latency=base_latency,
            packet_loss_rate=0.0,
            jitter=self.rng.uniform(0.01, 0.5)
        )
        self.graph.add_edge(u, v, metrics=metrics, weight=base_latency)

    def set_load_scenario(self, scenario: str = "low"):
        """
        Define cenário de carga na rede.
        - low: 5-20% de utilização
        - medium: 30-60% de utilização
        - high: 60-95% de utilização
        - spike: 10-98% com picos aleatórios
        """
        load_ranges = {
            "low": (0.05, 0.20),
            "medium": (0.30, 0.60),
            "high": (0.60, 0.95),
            "spike": (0.10, 0.98)
        }
        low, high = load_ranges.get(scenario, (0.05, 0.20))

        for u, v, data in self.graph.edges(data=True):
            metrics: LinkMetrics = data['metrics']
            load = self.rng.uniform(low, high)
            metrics.current_load = load
            # Perda de pacotes proporcional à carga
            if load < 0.5:
                metrics.packet_loss_rate = self.rng.uniform(0.0, 0.01)
            elif load < 0.8:
                metrics.packet_loss_rate = self.rng.uniform(0.01, 0.05)
            else:
                metrics.packet_loss_rate = self.rng.uniform(0.05, 0.15)
            # Jitter proporcional à carga
            metrics.jitter = self.rng.uniform(0.01, 0.5) * (1 + load * 3)
            # Atualiza peso do grafo
            data['weight'] = metrics.effective_latency

    def get_link_features(self, u: int, v: int) -> Dict:
        """Extrai features de um enlace para alimentar modelos de ML."""
        data = self.graph[u][v]
        m: LinkMetrics = data['metrics']
        return {
            'bandwidth': m.bandwidth,
            'current_load': m.current_load,
            'base_latency': m.base_latency,
            'effective_latency': m.effective_latency,
            'packet_loss_rate': m.packet_loss_rate,
            'jitter': m.jitter,
            'available_bandwidth': m.available_bandwidth
        }

    def get_path_features(self, path: List[int]) -> Dict:
        """Extrai features agregadas de um caminho completo."""
        if len(path) < 2:
            return {}

        latencies = []
        losses = []
        bandwidths = []
        jitters = []
        loads = []

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if not self.graph.has_edge(u, v):
                return {'valid': False}
            feat = self.get_link_features(u, v)
            latencies.append(feat['effective_latency'])
            losses.append(feat['packet_loss_rate'])
            bandwidths.append(feat['available_bandwidth'])
            jitters.append(feat['jitter'])
            loads.append(feat['current_load'])

        return {
            'valid': True,
            'total_latency': sum(latencies),
            'max_latency': max(latencies),
            'avg_latency': np.mean(latencies),
            'total_loss_prob': 1 - np.prod([1 - l for l in losses]),
            'max_loss': max(losses),
            'min_bandwidth': min(bandwidths),
            'avg_bandwidth': np.mean(bandwidths),
            'total_jitter': sum(jitters),
            'avg_load': np.mean(loads),
            'max_load': max(loads),
            'hops': len(path) - 1
        }

    def simulate_flow(self, source: int, destination: int, path: List[int]) -> FlowResult:
        """Simula um fluxo de dados por um caminho específico."""
        if not path or path[0] != source or path[-1] != destination:
            return FlowResult(
                source=source, destination=destination, path=path,
                total_latency=float('inf'), packet_loss=1.0,
                throughput=0.0, hops=0, delivered=False, jitter=float('inf')
            )

        features = self.get_path_features(path)
        if not features.get('valid', False):
            return FlowResult(
                source=source, destination=destination, path=path,
                total_latency=float('inf'), packet_loss=1.0,
                throughput=0.0, hops=0, delivered=False, jitter=float('inf')
            )

        # Adicionar variação estocástica realista
        noise_latency = self.rng.normal(0, features['total_latency'] * 0.05)
        noise_jitter = self.rng.normal(0, features['total_jitter'] * 0.1)

        delivered = self.rng.random() > features['total_loss_prob']

        return FlowResult(
            source=source,
            destination=destination,
            path=path,
            total_latency=max(0.1, features['total_latency'] + noise_latency),
            packet_loss=features['total_loss_prob'],
            throughput=features['min_bandwidth'] if delivered else 0.0,
            hops=features['hops'],
            delivered=delivered,
            jitter=max(0.01, features['total_jitter'] + noise_jitter)
        )

    def shortest_path_hops(self, source: int, destination: int) -> List[int]:
        """Roteamento tradicional: menor número de saltos (BFS)."""
        try:
            return nx.shortest_path(self.graph, source, destination)
        except nx.NetworkXNoPath:
            return []

    def shortest_path_latency(self, source: int, destination: int) -> List[int]:
        """Roteamento Dijkstra por latência efetiva."""
        try:
            return nx.shortest_path(self.graph, source, destination, weight='weight')
        except nx.NetworkXNoPath:
            return []

    def get_all_simple_paths(self, source: int, destination: int, max_length: int = 8) -> List[List[int]]:
        """Retorna todos os caminhos simples até um comprimento máximo."""
        try:
            return list(nx.all_simple_paths(self.graph, source, destination, cutoff=max_length))
        except nx.NetworkXError:
            return []

    def collect_training_data(self, num_samples: int = 5000) -> List[Dict]:
        """
        Coleta dados de treinamento variando cenários de carga.
        Para cada amostra: features do caminho → custo real (latência).
        """
        data = []
        scenarios = ["low", "medium", "high", "spike"]
        nodes = list(self.graph.nodes())

        for i in range(num_samples):
            scenario = scenarios[i % len(scenarios)]
            self.set_load_scenario(scenario)

            src = self.rng.choice(nodes)
            dst = self.rng.choice([n for n in nodes if n != src])

            paths = self.get_all_simple_paths(src, dst, max_length=6)
            if not paths:
                continue

            for path in paths[:5]:  # Limitar a 5 caminhos por par
                features = self.get_path_features(path)
                if not features.get('valid', False):
                    continue

                result = self.simulate_flow(src, dst, path)
                sample = {
                    'source': src,
                    'destination': dst,
                    'hops': features['hops'],
                    'avg_latency': features['avg_latency'],
                    'max_latency': features['max_latency'],
                    'total_loss_prob': features['total_loss_prob'],
                    'max_loss': features['max_loss'],
                    'min_bandwidth': features['min_bandwidth'],
                    'avg_bandwidth': features['avg_bandwidth'],
                    'total_jitter': features['total_jitter'],
                    'avg_load': features['avg_load'],
                    'max_load': features['max_load'],
                    # Target
                    'real_latency': result.total_latency,
                    'real_loss': result.packet_loss,
                    'throughput': result.throughput,
                    'delivered': int(result.delivered),
                    'scenario': scenario,
                    'path_str': '-'.join(map(str, path))
                }
                data.append(sample)

        return data

    def get_topology_info(self) -> Dict:
        """Retorna informações da topologia para documentação."""
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'avg_degree': float(np.mean(np.array([d for _, d in self.graph.degree()]))),  # type: ignore[reportCallIssue]
            'diameter': nx.diameter(self.graph) if nx.is_connected(self.graph) else -1,
            'avg_clustering': nx.average_clustering(self.graph),
            'density': nx.density(self.graph),
            'is_connected': nx.is_connected(self.graph)
        }
