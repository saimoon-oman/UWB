"""Graph generators and mixing matrix for Decentralized Federated Learning."""
import networkx as nx
import numpy as np
import torch


class Topology:
    """Communication graph + mixing matrix for DFL.

    Supports: ring, grid, expander (paley), random_geometric, barabasi_albert.
    Uses Metropolis-Hastings weights for symmetric doubly-stochastic W.
    """

    def __init__(self, name: str, n_peers: int, seed: int = 42, **kwargs):
        self.name = name
        self.n_peers = n_peers
        self.seed = seed
        self.graph = self._build_graph(name, n_peers, seed, **kwargs)
        self.W = self._build_mixing_matrix(self.graph)

    def _build_graph(self, name, n, seed, **kwargs):
        rng = np.random.RandomState(seed)
        if name == "ring":
            return nx.cycle_graph(n)
        elif name == "grid":
            side = int(np.sqrt(n))
            if side * side != n:
                side = int(np.ceil(np.sqrt(n)))
            g = nx.grid_2d_graph(side, side)
            # Relabel tuple nodes to integers 0..n-1
            g = nx.relabel_nodes(g, {node: i for i, node in enumerate(g.nodes())})
            # Keep only first n nodes if grid is larger
            if len(g) > n:
                g = g.subgraph(list(range(n))).copy()
            return g
        elif name == "expander":
            # Paley graph needs n prime and n % 4 = 1
            # Fallback to a random regular graph if not
            try:
                g = nx.paley_graph(n)
                return g
            except Exception:
                d = kwargs.get("degree", 4)
                return nx.random_regular_graph(d, n, seed=seed)
        elif name == "random_geometric":
            radius = kwargs.get("radius", 0.3)
            return nx.random_geometric_graph(n, radius, seed=seed)
        elif name == "barabasi_albert":
            m = kwargs.get("m", 2)
            return nx.barabasi_albert_graph(n, m, seed=seed)
        elif name == "complete":
            return nx.complete_graph(n)
        elif name == "path":
            return nx.path_graph(n)
        elif name == "star":
            return nx.star_graph(n - 1)
        else:
            raise ValueError(f"Unknown topology: {name}")

    def _build_mixing_matrix(self, graph):
        """Metropolis-Hastings weights (symmetric, doubly stochastic).

        W[i,j] = 1 / max(deg(i), deg(j)) for neighbors, else 0.
        W[i,i] = 1 - sum(W[i,:]).
        """
        n = len(graph)
        W = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            neighbors = list(graph.neighbors(i))
            for j in neighbors:
                d_i = graph.degree(i)
                d_j = graph.degree(j)
                W[i, j] = 1.0 / max(d_i, d_j)
        for i in range(n):
            W[i, i] = 1.0 - np.sum(W[i, :])
        return torch.tensor(W, dtype=torch.float32)

    def get_neighbors(self, peer: int) -> list:
        """Return list of neighbor IDs for a peer."""
        return list(self.graph.neighbors(peer))

    def get_eigendecomposition(self):
        """Return eigenvalues and eigenvectors of W."""
        eigenvalues, eigenvectors = torch.linalg.eigh(self.W)
        return eigenvalues, eigenvectors

    def get_spectral_gap(self) -> float:
        """Return 1 - |lambda_2| (spectral gap)."""
        eigenvalues = torch.linalg.eigvalsh(self.W)
        # eigenvalues[0] is smallest, eigenvalues[-1] is largest (should be 1)
        # spectral gap = 1 - max(|lambda_2|, |lambda_N|)
        if len(eigenvalues) > 1:
            lam2 = eigenvalues[-2].item() if eigenvalues[-2].item() < 1 else eigenvalues[-3].item()
            lamN = eigenvalues[0].item()
            rho = max(abs(lam2), abs(lamN))
            return 1.0 - rho
        return 1.0

    def get_betweenness_centrality(self) -> dict:
        """Return betweenness centrality for all nodes."""
        return nx.betweenness_centrality(self.graph)

    def get_eigenvector_centrality(self) -> dict:
        """Return eigenvector centrality for all nodes."""
        try:
            return nx.eigenvector_centrality(self.graph, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            return {i: 0.0 for i in range(self.n_peers)}

    def get_bfs_subtree(self, root: int, source: int) -> set:
        """Get BFS subtree of 'root' in the flood from 'source'.

        Returns the set of nodes that receive the message via 'root' first
        (i.e., root is on their shortest path from source).
        """
        # BFS from source; track which neighbor introduced each node
        from collections import deque
        visited = {source}
        parent = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for nbr in self.graph.neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    parent[nbr] = node
                    queue.append(nbr)
        # Subtree of root: nodes whose path to source goes through root
        subtree = set()
        for node in visited:
            if node == root:
                continue
            # Trace back to source; if root is on the path, it's in subtree
            curr = node
            path_nodes = set()
            while curr is not None and curr not in path_nodes:
                path_nodes.add(curr)
                curr = parent[curr]
            if root in path_nodes and node != source:
                subtree.add(node)
        return subtree

    def __repr__(self):
        gap = self.get_spectral_gap()
        return (f"Topology(name={self.name}, n_peers={self.n_peers}, "
                f"edges={self.graph.number_of_edges()}, spectral_gap={gap:.4f})")
