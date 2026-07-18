"""Expected-delta sanitizer for flood-broadcast unlearning (Theorem 2 defense).

Each peer v computes the expected corrective update from each neighbor w:
    delta_w_expected = (1/N) * delta_u  (flood model)
If ||delta_w_received - delta_w_expected|| > tau, trim to expected.

Residual bound: ||bd_v_residual|| <= max(0, (tau - c*sigma)/||b_bd||) * (1/N) * ||b_bd||
False positive rate: <= exp(-tau^2 / (2*sigma^2))
"""
import torch
import numpy as np
from typing import List, Optional


class Sanitizer:
    """Expected-delta sanitizer for flood-broadcast unlearning.

    Defense A (provable) — applies to Wu et al. (2026) flood model.
    """

    def __init__(self, threshold: float = 0.1, sigma: float = 0.01,
                 k_corroboration: int = 0, topology=None,
                 forget_client_id: int = 0):
        self.tau = threshold
        self.sigma = sigma
        self.k = k_corroboration
        self.topology = topology
        self.forget_client_id = forget_client_id
        self.N = topology.n_peers if topology else 1
        self.trim_log = []

    def sanitize_flood(self, received_delta: torch.Tensor,
                        expected_delta: torch.Tensor,
                        peer_id: int,
                        neighbor_id: int,
                        neighbor_deltas: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """Sanitize a received flood delta.

        Args:
            received_delta: delta received from neighbor
            expected_delta: expected delta = (1/N) * delta_u
            peer_id: ID of the receiving peer
            neighbor_id: ID of the neighbor that sent the delta
            neighbor_deltas: optional list of deltas from other neighbors (for corroboration)

        Returns:
            sanitized delta
        """
        deviation = (received_delta - expected_delta).norm().item()

        if deviation > self.tau:
            # Flagged: potential Byzantine
            if self.k > 0 and neighbor_deltas is not None and len(neighbor_deltas) >= self.k:
                # Corroboration: check if other neighbors also deviate
                corroborating = []
                for nd in neighbor_deltas:
                    if (nd - expected_delta).norm().item() <= self.tau:
                        corroborating.append(nd)
                if len(corroborating) >= self.k // 2:
                    # Use median of corroborating neighbors
                    sanitized = torch.stack(corroborating).median(dim=0).values
                    self.trim_log.append({
                        'peer': peer_id, 'neighbor': neighbor_id,
                        'action': 'corroborated', 'deviation': deviation,
                    })
                    return sanitized
            # No corroboration or insufficient: trim to expected
            self.trim_log.append({
                'peer': peer_id, 'neighbor': neighbor_id,
                'action': 'trimmed', 'deviation': deviation,
            })
            return expected_delta
        else:
            # Accept: deviation within threshold
            self.trim_log.append({
                'peer': peer_id, 'neighbor': neighbor_id,
                'action': 'accepted', 'deviation': deviation,
            })
            return received_delta

    def get_stats(self) -> dict:
        """Get sanitization statistics."""
        if not self.trim_log:
            return {}
        actions = [e['action'] for e in self.trim_log]
        return {
            'n_total': len(self.trim_log),
            'n_accepted': actions.count('accepted'),
            'n_trimmed': actions.count('trimmed'),
            'n_corroborated': actions.count('corroborated'),
            'trim_rate': actions.count('trimmed') / len(actions),
            'mean_deviation': float(np.mean([e['deviation'] for e in self.trim_log])),
            'max_deviation': float(np.max([e['deviation'] for e in self.trim_log])),
        }

    def get_false_positive_bound(self) -> float:
        """Theoretical false positive rate bound (Theorem 2).

        FP <= exp(-tau^2 / (2*sigma^2))
        """
        return float(np.exp(-self.tau ** 2 / (2 * self.sigma ** 2)))


class KrumDefense:
    """Krum aggregation adapted for unlearning corrective updates.

    Krum (Blanchard et al., NeurIPS 2017) selects the update with smallest
    sum of distances to other updates. Designed for gradients, NOT corrective updates.

    We apply Krum during the unlearning flood to filter malicious deltas.
    EXPECTATION: Krum should FAIL because it's calibrated for gradient statistics,
    not Newton-style corrective update statistics.
    """

    def __init__(self, n_byzantine: int = 1):
        self.n_byzantine = n_byzantine

    def aggregate(self, deltas: List[torch.Tensor]) -> torch.Tensor:
        """Krum aggregation: select delta with smallest sum of distances."""
        n = len(deltas)
        if n <= 2 * self.n_byzantine + 1:
            # Not enough peers; fall back to mean
            return torch.stack(deltas).mean(dim=0)
        # Compute pairwise distances
        scores = []
        for i in range(n):
            dists = []
            for j in range(n):
                if i != j:
                    dists.append((deltas[i] - deltas[j]).norm().item())
            dists.sort()
            # Score = sum of (n - f - 2) smallest distances
            k = n - self.n_byzantine - 2
            scores.append(sum(dists[:k]))
        # Select delta with smallest score
        best_idx = np.argmin(scores)
        return deltas[best_idx]


class TrimmedMeanDefense:
    """Trimmed-mean aggregation adapted for unlearning.

    Trimmed-mean (Yin et al., ICML 2018) removes the largest and smallest
    f values per coordinate, then averages the rest.
    """

    def __init__(self, n_byzantine: int = 1):
        self.n_byzantine = n_byzantine

    def aggregate(self, deltas: List[torch.Tensor]) -> torch.Tensor:
        """Coordinate-wise trimmed mean."""
        n = len(deltas)
        if n <= 2 * self.n_byzantine:
            return torch.stack(deltas).mean(dim=0)
        stacked = torch.stack(deltas)  # (n, d)
        # Sort each coordinate
        sorted_vals, _ = stacked.sort(dim=0)
        # Trim f largest and f smallest per coordinate
        trimmed = sorted_vals[self.n_byzantine:-self.n_byzantine]
        return trimmed.mean(dim=0)
