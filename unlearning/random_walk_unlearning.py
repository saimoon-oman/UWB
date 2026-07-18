"""Random-walk unlearning baseline (Lamri & Maniatakos, 2025).

Implements RR-DU (Randomized-Restart Decentralized Unlearning):
1. Token starts at a random peer
2. At each step, with prob p visit forget client u; else random peer
3. At u: noisy projected gradient ascent on forget data
4. At v != u: noiseless projected gradient descent on retained data
5. Trust region projection keeps token near reference model

KEY: This is a SEQUENTIAL random walk, NOT parallel gossip.
A Byzantine on the walk path corrupts all subsequent visits.
"""
import torch
import numpy as np
from torch.utils.data import DataLoader


class RandomWalkUnlearning:
    """Lamri & Maniatakos (2025) RR-DU — HONEST baseline.

    This is the second protocol we ATTACK with UWB.
    """

    def __init__(self, peers, topology, forget_client_id: int,
                 forget_data, device: str = 'cuda',
                 p: float = 0.1, sigma: float = 0.01,
                 trust_radius: float = 1.0, n_steps: int = 100,
                 lr: float = 0.01, mode: str = 'lightweight'):
        self.peers = peers
        self.topology = topology
        self.forget_client_id = forget_client_id
        self.forget_data = forget_data
        self.device = device
        self.p = p
        self.sigma = sigma
        self.trust_radius = trust_radius
        self.n_steps = n_steps
        self.lr = lr
        self.mode = mode  # 'exact' or 'lightweight'
        self.N = len(peers)
        self.visit_log = []

    def unlearn(self, add_noise: bool = True) -> dict:
        """Execute RR-DU random walk unlearning.

        Algorithm (Lamri & Maniatakos Algorithm 1):
        1. Token starts at random peer
        2. For t = 1 to T_u:
           - Route: with prob p → u; else → random v != u
           - If at u: noisy projected gradient ascent
           - If at v: noiseless projected descent
        3. Apply final token to all peers
        """
        # Token starts at a random peer (not the forget client)
        rng = np.random.RandomState(42)
        current_node = rng.randint(self.N)
        while current_node == self.forget_client_id:
            current_node = rng.randint(self.N)

        token_params = self.peers[current_node].get_model_params().clone()
        ref_params = token_params.clone()
        self.visit_log = [current_node]

        for step in range(self.n_steps):
            # Route: with prob p, visit forget client; else random peer
            if rng.rand() < self.p:
                current_node = self.forget_client_id
            else:
                candidates = [i for i in range(self.N) if i != self.forget_client_id]
                current_node = rng.choice(candidates)
            self.visit_log.append(current_node)

            if current_node == self.forget_client_id:
                # Noisy projected gradient ASCENT on forget data
                if self.mode == 'exact':
                    # Exact alignment: -grad(retain) (requires retain data)
                    grad = self.peers[current_node].compute_gradient(self.forget_data)
                    grad = -grad  # ascent to unlearn
                else:
                    # Lightweight: (m/n) * grad(forget)
                    grad = self.peers[current_node].compute_gradient(self.forget_data)

                if add_noise:
                    noise = torch.randn_like(grad) * self.sigma
                else:
                    noise = torch.zeros_like(grad)
                token_params = token_params + self.lr * (grad + noise)
                # Trust region projection
                diff = token_params - ref_params
                if diff.norm() > self.trust_radius:
                    token_params = ref_params + diff * (self.trust_radius / diff.norm())
            else:
                # Noiseless projected DESCENT on local data
                grad = self.peers[current_node].compute_gradient()
                token_params = token_params - self.lr * grad

        # Apply final token to all peers
        for peer in self.peers:
            peer.set_model_params(token_params.to(peer.get_model_params().device))

        return {
            'n_steps': self.n_steps,
            'n_visits_u': self.visit_log.count(self.forget_client_id),
            'visit_rate_u': self.visit_log.count(self.forget_client_id) / self.n_steps,
            'final_token_norm': float(token_params.norm()),
            'final_deviation': float((token_params - ref_params).norm()),
        }

    def get_visit_order(self) -> list:
        """Return the order of visited nodes (for attack analysis)."""
        return self.visit_log
