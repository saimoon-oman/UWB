"""Flood-broadcast unlearning baseline (Wu et al., 2026).

Implements Algorithm 1 from Wu et al. (arXiv:2601.06436):
1. Forget client computes Newton-style corrective update via Fisher diagonal
2. Add calibrated Gaussian noise
3. Flood broadcast to all peers
4. Each peer applies (1/N) * delta

KEY: This is a ONE-SHOT flood with uniform 1/N weight, NOT iterative W^t gossip.
"""
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset


class FloodUnlearning:
    """Wu et al. (2026) flood broadcast unlearning — HONEST baseline.

    This is the protocol we ATTACK with UWB.
    """

    def __init__(self, peers, topology, forget_client_id: int,
                 forget_data, device: str = 'cuda',
                 sigma: float = 0.01, fisher_reg: float = 1e-6):
        self.peers = peers
        self.topology = topology
        self.forget_client_id = forget_client_id
        self.forget_data = forget_data
        self.device = device
        self.sigma = sigma
        self.fisher_reg = fisher_reg
        self.N = len(peers)
        self.delta = None
        self.delta_noisy = None

    def compute_corrective_update(self) -> torch.Tensor:
        """Newton-style corrective update: delta = H^{-1} * grad(forget data).

        Uses diagonal Fisher approximation for Hessian: H ≈ diag(Fisher).
        So delta ≈ grad / Fisher_diagonal.
        """
        c = self.peers[self.forget_client_id]
        # Compute gradient on forget data
        grad = c.compute_gradient(self.forget_data)
        # Compute Fisher diagonal
        fisher = c.compute_fisher_diagonal(self.forget_data)
        # Newton step: delta = H^{-1} * grad ≈ grad / (fisher + reg)
        delta = grad / (fisher + self.fisher_reg)
        return delta

    def unlearn(self, add_noise: bool = True) -> dict:
        """Execute flood broadcast unlearning.

        Algorithm (Wu et al. Algorithm 1):
        1. Forget client computes delta = Fisher^{-1} * grad
        2. Add Gaussian noise: delta_noisy = delta + N(0, sigma^2 I)
        3. Flood: each peer applies (1/N) * delta_noisy

        Returns dict with unlearning stats.
        """
        # Step 1: Compute corrective update
        self.delta = self.compute_corrective_update()

        # Step 2: Add calibrated Gaussian noise
        if add_noise:
            noise = torch.randn_like(self.delta) * self.sigma
        else:
            noise = torch.zeros_like(self.delta)
        self.delta_noisy = self.delta + noise

        # Step 3: Flood broadcast — each peer applies (1/N) * delta_noisy
        # In the real protocol this is a flood; in simulation we apply directly
        # since all peers are known.
        pre_params = {}
        post_params = {}
        for peer in self.peers:
            pre_params[peer.id] = peer.get_model_params().clone()
            # Apply corrective update with uniform 1/N weight
            new_params = pre_params[peer.id] - (1.0 / self.N) * self.delta_noisy.to(pre_params[peer.id].device)
            peer.set_model_params(new_params)
            post_params[peer.id] = new_params

        # Compute stats
        param_changes = {pid: (post_params[pid] - pre_params[pid]).norm().item()
                         for pid in pre_params}
        return {
            'delta_norm': float(self.delta.norm()),
            'noise_norm': float(noise.norm()),
            'mean_param_change': float(np.mean(list(param_changes.values()))),
            'max_param_change': float(np.max(list(param_changes.values()))),
            'param_changes': param_changes,
        }

    def get_flood_path(self) -> dict:
        """Simulate flood broadcast and return which peers receive from whom.

        In flood: each peer forwards to all neighbors on first receive.
        The 'parent' of each peer is the neighbor from which it first received delta.
        """
        from collections import deque
        source = self.forget_client_id
        visited = {source}
        parent = {source: None}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for nbr in self.topology.get_neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    parent[nbr] = node
                    queue.append(nbr)
        return {'parent': parent, 'visited': visited}

    def fine_tune(self, n_rounds: int = 1, lr: float = 0.001):
        """Post-unlearning fine-tuning on retained data (Wu et al. Remark 1).

        Standard D-PSGD on retained data only.
        """
        from dfl.trainer import DFLTrainer
        trainer = DFLTrainer(self.peers, self.topology, lr=lr,
                             device=self.device, local_epochs=1)
        trainer.train(n_rounds, verbose=False)
        return trainer.history
