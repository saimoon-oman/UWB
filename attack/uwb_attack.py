"""Unlearning-Wave Backdoor (UWB) Attack — CORE CONTRIBUTION.

Attack on DFL unlearning propagation:
- Flood model (Wu et al. 2026): Byzantine corrupts forwarded delta
- Random walk model (Lamri & Maniatakos 2025): Byzantine corrupts token

Three variants:
- magnitude: delta' = delta + alpha * b_backdoor
- rotation: delta' = delta * cos(phi) + alpha * b_backdoor * sin(phi)
- stealth: slow-bleed over multiple rounds
"""
import torch
import numpy as np
from typing import List, Optional


class UWBAttack:
    """Unlearning-Wave Backdoor attack on DFL unlearning.

    The forget client u is HONEST. A DIFFERENT Byzantine peer b on the
    propagation path corrupts the corrective update.

    This is fundamentally different from BadFU where the attacker IS the forget client.
    """

    def __init__(self, byzantine_peers: List[int], b_backdoor: torch.Tensor,
                 alpha: float = 0.1, variant: str = 'magnitude',
                 n_bleed: int = 10, topology=None,
                 backdoor_trigger=None, target_label: int = 0):
        self.byzantine_peers = byzantine_peers
        self.b_backdoor = b_backdoor
        self.alpha = alpha
        self.variant = variant
        self.n_bleed = n_bleed
        self.topology = topology
        self.backdoor_trigger = backdoor_trigger
        self.target_label = target_label
        self.attack_log = []

    def corrupt_flood_update(self, delta: torch.Tensor,
                             byzantine_id: int,
                             round_idx: int = 0) -> torch.Tensor:
        """Corrupt a flood-broadcast corrective update.

        In Wu et al. flood: each peer forwards delta. Byzantine b
        substitutes its forwarded delta with delta + alpha * b_backdoor.
        All peers in b's BFS subtree receive the corrupted delta.

        Args:
            delta: the corrective update being forwarded
            byzantine_id: ID of the Byzantine peer
            round_idx: current round (for stealth variant)

        Returns:
            corrupted delta (or original if peer is honest)
        """
        if byzantine_id not in self.byzantine_peers:
            return delta  # honest peer, no corruption

        if self.variant == 'magnitude':
            corrupted = delta + self.alpha * self.b_backdoor.to(delta.device)
        elif self.variant == 'rotation':
            cos_phi = 0.95
            sin_phi = (1 - cos_phi ** 2) ** 0.5
            corrupted = delta * cos_phi + self.alpha * self.b_backdoor.to(delta.device) * sin_phi
        elif self.variant == 'stealth':
            # Slow-bleed: small per-round injection
            per_round_alpha = self.alpha / self.n_bleed
            if round_idx < self.n_bleed:
                corrupted = delta + per_round_alpha * self.b_backdoor.to(delta.device)
            else:
                corrupted = delta
        else:
            corrupted = delta + self.alpha * self.b_backdoor.to(delta.device)

        self.attack_log.append({
            'byzantine': byzantine_id, 'round': round_idx,
            'variant': self.variant, 'alpha': self.alpha,
            'delta_norm': float(delta.norm()),
            'corruption_norm': float((corrupted - delta).norm()),
        })
        return corrupted

    def corrupt_random_walk_token(self, token_params: torch.Tensor,
                                   ref_params: torch.Tensor,
                                   byzantine_id: int,
                                   step_idx: int = 0) -> torch.Tensor:
        """Corrupt a random-walk token when it visits a Byzantine peer.

        In Lamri & Maniatakos RR-DU: the token carries the model.
        When the token visits Byzantine b, b adds alpha * b_backdoor to the token.
        All subsequent nodes visited carry the corrupted model.

        Args:
            token_params: current token parameters
            ref_params: reference parameters (for trust region)
            byzantine_id: ID of the Byzantine peer
            step_idx: current step (for stealth)

        Returns:
            corrupted token_params (or original if peer is honest)
        """
        if byzantine_id not in self.byzantine_peers:
            return token_params  # honest peer

        if self.variant == 'magnitude':
            corrupted = token_params + self.alpha * self.b_backdoor.to(token_params.device)
        elif self.variant == 'stealth':
            per_round_alpha = self.alpha / self.n_bleed
            if step_idx < self.n_bleed:
                corrupted = token_params + per_round_alpha * self.b_backdoor.to(token_params.device)
            else:
                corrupted = token_params
        else:
            corrupted = token_params + self.alpha * self.b_backdoor.to(token_params.device)

        self.attack_log.append({
            'byzantine': byzantine_id, 'step': step_idx,
            'variant': self.variant, 'alpha': self.alpha,
            'token_norm_before': float(token_params.norm()),
            'corruption_norm': float((corrupted - token_params).norm()),
        })
        return corrupted

    def get_corrupted_subtree(self, byzantine_id: int, forget_client_id: int) -> set:
        """Get the set of peers that receive the corrupted flood from byzantine_id.

        In flood broadcast, peers accept the FIRST received message.
        If byzantine b is on the shortest path from forget client u to peer v,
        then v receives the corrupted message.
        """
        if self.topology is None:
            return set()
        # If forget_client_id is -1 (no exclusion), use 0 as source but don't exclude
        source = forget_client_id if forget_client_id >= 0 else 0
        exclude_source = forget_client_id >= 0
        subtree = self.topology.get_bfs_subtree(byzantine_id, source)
        if not exclude_source:
            # If no source exclusion, just return the subtree (all nodes reachable from b except b itself)
            subtree = subtree - {byzantine_id}
        return subtree

    def estimate_amplification_flood(self, byzantine_id: int) -> dict:
        """Estimate the backdoor amplification for flood model (Theorem 1, flood).

        Amplification = |subtree(b)| / N * alpha * ||b_backdoor||
        """
        if self.topology is None:
            return {}
        # For amplification, we count all peers reachable from byzantine (excluding b itself)
        # In flood, these peers receive the corrupted message
        from collections import deque
        visited = {byzantine_id}
        queue = deque([byzantine_id])
        while queue:
            node = queue.popleft()
            for nbr in self.topology.get_neighbors(node):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        # All peers except b itself are in the subtree
        n_corrupted = len(visited) - 1  # exclude b
        amplification = (n_corrupted / self.topology.n_peers) * self.alpha * self.b_backdoor.norm().item()
        return {
            'n_corrupted_peers': n_corrupted,
            'fraction_corrupted': n_corrupted / self.topology.n_peers,
            'amplification': float(amplification),
        }

    def estimate_amplification_random_walk(self, byzantine_id: int,
                                            T: int = 100) -> dict:
        """Estimate the backdoor amplification for random walk model (Theorem 1, RW).

        Amplification = alpha * |sum_{s=1}^{T} (W^s)_{v,b}| * ||b_backdoor||

        Uses eigendecomposition: sum W^s = T/N + sum_k [lambda_k(1-lambda_k^T)/(1-lambda_k)] psi_k(v) psi_k(b)
        """
        if self.topology is None:
            return {}
        eigenvalues, eigenvectors = self.topology.get_eigendecomposition()
        N = self.topology.n_peers
        # A(v, b, T) = sum_{s=1}^{T} (W^s)_{v,b}
        # = T/N + sum_{k>=2} [lambda_k(1 - lambda_k^T)/(1 - lambda_k)] psi_k(v) psi_k(b)
        b_idx = byzantine_id
        amplifications = {}
        for v in range(N):
            A_vb = T / N
            for k in range(1, N):  # skip k=0 (largest eigenvalue = 1)
                lam = eigenvalues[k].item()
                if abs(lam - 1.0) < 1e-8:
                    continue
                psi_v = eigenvectors[v, k].item()
                psi_b = eigenvectors[b_idx, k].item()
                term = lam * (1 - lam ** T) / (1 - lam) * psi_v * psi_b
                A_vb += term
            amplifications[v] = abs(A_vb) * self.alpha * self.b_backdoor.norm().item()
        return {
            'per_peer_amplification': amplifications,
            'mean_amplification': float(np.mean(list(amplifications.values()))),
            'max_amplification': float(np.max(list(amplifications.values()))),
        }
