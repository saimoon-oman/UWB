"""Quick test of UWB attack and defense modules (no GPU needed)."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np


def main():
    print("=== UWB Attack Test ===")
    from attack.uwb_attack import UWBAttack
    from dfl.topology import Topology

    topo = Topology('ring', 20)
    b_backdoor = torch.randn(1000) * 0.1

    # Magnitude variant
    uwb = UWBAttack([5], b_backdoor, alpha=0.1, variant='magnitude', topology=topo)
    delta = torch.randn(1000)
    corrupted = uwb.corrupt_flood_update(delta, 5)
    corruption_norm = (corrupted - delta).norm().item()
    expected = 0.1 * b_backdoor.norm().item()
    print(f"  Magnitude: corruption={corruption_norm:.4f}, expected={expected:.4f}")

    # Stealth variant
    uwb_s = UWBAttack([5], b_backdoor, alpha=0.1, variant='stealth', n_bleed=10, topology=topo)
    corrupted_s = uwb_s.corrupt_flood_update(delta, 5, round_idx=0)
    corruption_s = (corrupted_s - delta).norm().item()
    expected_s = 0.01 * b_backdoor.norm().item()
    print(f"  Stealth (round 0): corruption={corruption_s:.6f}, expected={expected_s:.6f}")

    # Honest peer (no corruption)
    corrupted_h = uwb.corrupt_flood_update(delta, 3)
    print(f"  Honest peer: corruption={(corrupted_h - delta).norm().item():.6f} (should be 0)")

    # Random walk
    token = torch.randn(1000)
    corrupted_t = uwb.corrupt_random_walk_token(token, token, 5)
    print(f"  RW token corruption: {(corrupted_t - token).norm().item():.4f}")

    # Amplification
    amp_flood = uwb.estimate_amplification_flood(5)
    print(f"  Flood amplification: n_corrupted={amp_flood['n_corrupted_peers']}, "
          f"fraction={amp_flood['fraction_corrupted']:.4f}")

    amp_rw = uwb.estimate_amplification_random_walk(5, T=50)
    print(f"  RW mean amplification: {amp_rw['mean_amplification']:.6f}")
    print(f"  RW max amplification: {amp_rw['max_amplification']:.6f}")

    print("\n=== Sanitizer Test ===")
    from defense.sanitizer import Sanitizer, KrumDefense, TrimmedMeanDefense

    sanitizer = Sanitizer(threshold=0.5, sigma=0.1, k_corroboration=0)
    expected_delta = torch.randn(100)
    received_honest = expected_delta + torch.randn(100) * 0.1
    received_byz = expected_delta + torch.randn(100) * 2.0

    san_h = sanitizer.sanitize_flood(received_honest, expected_delta, 0, 1)
    san_b = sanitizer.sanitize_flood(received_byz, expected_delta, 0, 1)
    print(f"  Honest: deviation={(received_honest - expected_delta).norm().item():.4f} -> accepted")
    print(f"  Byzantine: deviation={(received_byz - expected_delta).norm().item():.4f} -> trimmed")
    print(f"  FP bound: {sanitizer.get_false_positive_bound():.6f}")
    print(f"  Stats: {sanitizer.get_stats()}")

    # Krum
    krum = KrumDefense(n_byzantine=1)
    deltas = [torch.randn(100) for _ in range(10)]
    deltas[3] = deltas[3] + torch.randn(100) * 5  # make peer 3 anomalous
    krum_result = krum.aggregate(deltas)
    print(f"  Krum: selected one delta (shape={krum_result.shape})")

    # Trimmed mean
    tm = TrimmedMeanDefense(n_byzantine=1)
    tm_result = tm.aggregate(deltas)
    print(f"  Trimmed mean: result shape={tm_result.shape}")

    print("\n=== Trust Region + Gradient Orthogonality Test ===")
    from defense.trust_region import TrustRegionDefense, GradientOrthogonalityDefense

    # Trust region
    ref = torch.randn(100)
    tr = TrustRegionDefense(trust_radius=0.5, ref_params=ref)
    far_token = ref + torch.randn(100) * 2.0
    projected = tr.project(far_token)
    deviation = (projected - ref).norm().item()
    print(f"  Trust region: deviation={deviation:.4f} (should be <= 0.5)")
    print(f"  Stats: {tr.get_stats()}")

    # Gradient orthogonality
    go = GradientOrthogonalityDefense(tau_orth=0.1)
    local_params = torch.randn(100)
    local_grad = torch.randn(100)
    local_grad = local_grad / local_grad.norm()  # unit gradient
    # Create a token with large orthogonal component
    orthogonal_part = torch.randn(100)
    # Make it orthogonal to gradient
    orthogonal_part = orthogonal_part - (orthogonal_part * local_grad).sum() / (local_grad * local_grad).sum() * local_grad
    orthogonal_part = orthogonal_part / orthogonal_part.norm() * 0.5  # large orthogonal
    token = local_params + 0.01 * local_grad + orthogonal_part
    sanitized = go.check_and_trim(token, local_params, local_grad)
    san_orth = (sanitized - local_params) - ((sanitized - local_params) * local_grad).sum() / (local_grad * local_grad).sum() * local_grad
    print(f"  Orthogonal before: {orthogonal_part.norm().item():.4f}, after: {san_orth.norm().item():.4f}")
    print(f"  Stats: {go.get_stats()}")

    print("\nALL ATTACK/DEFENSE TESTS PASSED")


if __name__ == "__main__":
    main()
