"""Trust region + gradient orthogonality defense for random walk unlearning.

Defense B (partially provable) — applies to Lamri & Maniatakos (2025) random walk.

Layer 1 — Extended Trust Region (provable):
    Limit backdoor to min(alpha*||b_bd||, rho).
    For alpha*||b_bd|| <= rho, the backdoor evades (stealth regime, Thm 3).

Layer 2 — Gradient Orthogonality Check (heuristic):
    At each non-u node, decompose the token's change into:
    - parallel component (aligned with local gradient)
    - orthogonal component (suspected backdoor)
    If orthogonal component > tau_orth, trim it.
"""
import torch
import numpy as np


class TrustRegionDefense:
    """Extended trust region for random walk unlearning.

    Lamri & Maniatakos already apply a trust region at u.
    We extend it to ALL nodes on the walk path.
    """

    def __init__(self, trust_radius: float = 1.0, ref_params: torch.Tensor = None):
        self.trust_radius = trust_radius
        self.ref_params = ref_params
        self.projection_log = []

    def project(self, token_params: torch.Tensor) -> torch.Tensor:
        """Project token to trust region around reference model.

        If ||token - ref|| > trust_radius, project back.
        """
        if self.ref_params is None:
            return token_params
        diff = token_params - self.ref_params
        diff_norm = diff.norm().item()
        if diff_norm > self.trust_radius:
            scaled_diff = diff * (self.trust_radius / diff_norm)
            projected = self.ref_params + scaled_diff
            self.projection_log.append({
                'action': 'projected',
                'before_norm': diff_norm,
                'after_norm': self.trust_radius,
            })
            return projected
        return token_params

    def get_stats(self) -> dict:
        if not self.projection_log:
            return {'n_projections': 0}
        return {
            'n_projections': len(self.projection_log),
            'mean_before_norm': float(np.mean([e['before_norm'] for e in self.projection_log])),
        }


class GradientOrthogonalityDefense:
    """Gradient orthogonality check for random walk unlearning.

    At each non-u node v, when the token arrives:
    1. Compute local gradient g_v
    2. Decompose token change into parallel (aligned with g_v) and orthogonal
    3. If orthogonal component > tau_orth, trim it

    Justification: backdoor b_bd is designed to be orthogonal to clean task
    gradients (Bagdasaryan et al. 2020), so it appears in the orthogonal component.
    """

    def __init__(self, tau_orth: float = 0.1, device: str = 'cuda'):
        self.tau_orth = tau_orth
        self.device = device
        self.trim_log = []

    def check_and_trim(self, token_params: torch.Tensor,
                       local_model_params: torch.Tensor,
                       local_gradient: torch.Tensor) -> torch.Tensor:
        """Check the token's orthogonal component and trim if anomalous.

        Args:
            token_params: current token parameters
            local_model_params: the local peer's model parameters
            local_gradient: gradient at the local peer

        Returns:
            sanitized token_params
        """
        # Compute the difference between token and local model
        delta = token_params - local_model_params
        # Decompose delta into parallel and orthogonal w.r.t. local gradient
        g = local_gradient
        g_norm_sq = (g ** 2).sum().item()
        if g_norm_sq < 1e-10:
            # Gradient is zero; can't decompose
            return token_params
        # Parallel component
        parallel = (delta * g).sum() / g_norm_sq * g
        # Orthogonal component
        orthogonal = delta - parallel
        orth_norm = orthogonal.norm().item()

        if orth_norm > self.tau_orth:
            # Trim the orthogonal component
            if orth_norm > 0:
                orthogonal = orthogonal * (self.tau_orth / orth_norm)
            sanitized_delta = parallel + orthogonal
            sanitized_token = local_model_params + sanitized_delta
            self.trim_log.append({
                'action': 'trimmed_orthogonal',
                'orth_norm_before': orth_norm,
                'orth_norm_after': self.tau_orth,
            })
            return sanitized_token
        return token_params

    def get_stats(self) -> dict:
        if not self.trim_log:
            return {'n_trims': 0}
        return {
            'n_trims': len(self.trim_log),
            'mean_orth_before': float(np.mean([e['orth_norm_before'] for e in self.trim_log])),
        }
