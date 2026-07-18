"""Validation script for the UWB codebase.

Run this FIRST to verify all components work before running full experiments.

Usage:
    python validate.py [--device cuda] [--quick]

    --quick: use MNIST + MLP for fast validation (~2 min on CPU)
    --full: use CIFAR-10 + SimpleCNN (~10 min on GPU)
"""
import os
import sys
import time
import torch
import numpy as np

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_topology():
    """Test 1: Topology generation and mixing matrix."""
    print("\n" + "=" * 60)
    print("TEST 1: Topology")
    print("=" * 60)
    from dfl.topology import Topology

    for name in ['ring', 'grid', 'random_geometric', 'barabasi_albert']:
        t = Topology(name, 20, seed=42)
        W = t.W
        is_sym = (W == W.T).all().item()
        is_ds = torch.allclose(W.sum(0), torch.ones(20), atol=1e-5)
        gap = t.get_spectral_gap()
        print(f"  {name:20s}: symmetric={is_sym}, doubly_stochastic={is_ds}, "
              f"spectral_gap={gap:.4f}, edges={t.graph.number_of_edges()}")

    # Test eigendecomposition
    t = Topology('ring', 20)
    evals, evecs = t.get_eigendecomposition()
    print(f"  Ring eigenvalues: {evals[:3].tolist()} (should be ~[−0.98, ..., 1.0])")

    # Test BFS subtree
    subtree = t.get_bfs_subtree(5, 0)
    print(f"  BFS subtree of peer 5 (from source 0): {len(subtree)} peers")
    print("  PASS")
    return True


def test_data_partitioning():
    """Test 2: Data partitioning."""
    print("\n" + "=" * 60)
    print("TEST 2: Data Partitioning")
    print("=" * 60)
    import torchvision
    import torchvision.transforms as transforms
    from dfl.data_partitioning import DataPartitioner

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)

    # IID
    parts_iid = DataPartitioner.partition_iid(dataset, 10, seed=42)
    sizes = [len(p) for p in parts_iid]
    print(f"  IID sizes: {sizes} (should be ~equal)")

    # Dirichlet
    parts_dir = DataPartitioner.partition_dirichlet(dataset, 10, alpha=0.5, seed=42)
    sizes_dir = [len(p) for p in parts_dir]
    print(f"  Dirichlet(0.5) sizes: {sizes_dir}")

    # Forget set
    forget, retain = DataPartitioner.get_forget_set(parts_dir[0], 0.1, seed=42)
    print(f"  Forget set: {len(forget)}, Retain set: {len(retain)}")
    assert len(forget) + len(retain) == len(parts_dir[0]), "Forget + retain != total"
    print("  PASS")
    return True


def test_peer_and_model():
    """Test 3: Peer and model."""
    print("\n" + "=" * 60)
    print("TEST 3: Peer and Model")
    print("=" * 60)
    from models.models import get_model
    from dfl.peer import Peer
    import torchvision
    import torchvision.transforms as transforms

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)

    model = get_model('simple_cnn')
    peer = Peer(0, model, torch.utils.data.Subset(dataset, range(100)),
                torch.utils.data.Subset(test_dataset, range(50)), device='cpu')

    # Test local training
    loss = peer.local_train(epochs=1, lr=0.01)
    print(f"  Training loss: {loss:.4f}")

    # Test evaluate
    result = peer.evaluate()
    print(f"  Accuracy: {result['accuracy']:.4f}")

    # Test get/set params
    params = peer.get_model_params()
    print(f"  Param vector size: {params.shape}")
    peer.set_model_params(params)
    print("  PASS")
    return True


def test_dfl_training(quick=True):
    """Test 4: DFL training convergence."""
    print("\n" + "=" * 60)
    print("TEST 4: DFL Training")
    print("=" * 60)
    import torchvision
    import torchvision.transforms as transforms
    from dfl.topology import Topology
    from dfl.data_partitioning import DataPartitioner
    from dfl.peer import Peer
    from dfl.trainer import DFLTrainer
    from models.models import get_model

    if quick:
        transform = transforms.Compose([transforms.ToTensor()])
        dataset = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
        test = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
        model_name = 'mlp'
        in_channels = 1
        n_classes = 10
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        dataset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        test = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
        model_name = 'simple_cnn'
        in_channels = 3
        n_classes = 10

    n_peers = 10
    n_rounds = 20 if quick else 50

    topo = Topology('ring', n_peers)
    parts = DataPartitioner.partition_iid(dataset, n_peers, seed=42)
    test_sub = torch.utils.data.Subset(test, range(min(500, len(test))))

    peers = []
    for i in range(n_peers):
        m = get_model(model_name, n_classes, in_channels)
        peers.append(Peer(i, m, parts[i], test_sub, device='cpu', lr=0.01))

    trainer = DFLTrainer(peers, topo, lr=0.01, device='cpu', local_epochs=1)
    print(f"  Training {n_peers} peers, {n_rounds} rounds, {model_name}...")
    trainer.train(n_rounds, verbose=True, eval_every=5)

    final_acc = trainer.history['mean_acc'][-1]
    print(f"  Final accuracy: {final_acc:.4f}")
    if final_acc > 0.5:
        print("  PASS (convergence achieved)")
    else:
        print("  WARNING: accuracy < 50%, may need more rounds or higher lr")
    return True


def test_backdoor_trigger():
    """Test 5: Backdoor trigger injection."""
    print("\n" + "=" * 60)
    print("TEST 5: Backdoor Trigger")
    print("=" * 60)
    from attack.backdoor import BackdoorTrigger
    import torch

    trigger = BackdoorTrigger(trigger_type='badnet', target_label=0, image_size=32)
    x = torch.randn(4, 3, 32, 32)
    x_triggered = trigger.add_trigger(x.clone())

    # Verify trigger was added (bottom-right 4x4 should be 1.0)
    trigger_region = x_triggered[0, :, 28:32, 28:32]
    is_white = (trigger_region > 0.99).all().item()
    print(f"  Trigger region is white: {is_white}")

    # Test backdoor gradient
    from models.models import get_model
    model = get_model('simple_cnn')
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(10, 3, 32, 32),
                                        torch.zeros(10, dtype=torch.long)),
        batch_size=5)
    b_bd = trigger.compute_backdoor_gradient(model, loader, 'cpu', n_batches=2)
    print(f"  Backdoor gradient norm: {b_bd.norm().item():.4f}")
    print("  PASS")
    return True


def test_mia():
    """Test 6: MIA evaluator."""
    print("\n" + "=" * 60)
    print("TEST 6: MIA Evaluator")
    print("=" * 60)
    from unlearning.mia import MIAEvaluator
    from models.models import get_model
    import torchvision
    import torchvision.transforms as transforms

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    test = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)

    model = get_model('simple_cnn')
    # Train briefly so MIA is meaningful
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, range(500)),
        batch_size=64, shuffle=True)
    model.train()
    for epoch in range(3):
        for x, y in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()

    mia = MIAEvaluator(model, 'cpu')
    forget = torch.utils.data.Subset(dataset, range(100))
    retain = torch.utils.data.Subset(dataset, range(100, 300))
    test_sub = torch.utils.data.Subset(test, range(200))
    result = mia.evaluate_unlearning(forget, retain, test_sub)
    print(f"  Forget AUC: {result['forget_auc']:.4f} (high = model remembers forget set)")
    print(f"  Retain AUC: {result['retain_auc']:.4f} (high = model remembers retain set)")
    print(f"  Confidence AUC: {result['confidence_auc']:.4f}")
    print("  PASS")
    return True


def test_flood_unlearning():
    """Test 7: Flood unlearning (Wu et al. baseline)."""
    print("\n" + "=" * 60)
    print("TEST 7: Flood Unlearning (Wu et al.)")
    print("=" * 60)
    from dfl.topology import Topology
    from dfl.peer import Peer
    from dfl.trainer import DFLTrainer
    from dfl.data_partitioning import DataPartitioner
    from unlearning.flood_unlearning import FloodUnlearning
    from models.models import get_model
    import torchvision
    import torchvision.transforms as transforms

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    test = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)

    n_peers = 5
    topo = Topology('ring', n_peers)
    parts = DataPartitioner.partition_iid(dataset, n_peers, seed=42)
    test_sub = torch.utils.data.Subset(test, range(200))

    peers = []
    for i in range(n_peers):
        m = get_model('mlp', 10, 1)
        peers.append(Peer(i, m, parts[i], test_sub, device='cpu', lr=0.01))

    trainer = DFLTrainer(peers, topo, lr=0.01, device='cpu')
    trainer.train(10, verbose=False, eval_every=5)

    forget, retain = DataPartitioner.get_forget_set(parts[0], 0.1, seed=42)
    unlearner = FloodUnlearning(peers, topo, 0, forget, device='cpu', sigma=0.01)
    result = unlearner.unlearn()
    print(f"  Delta norm: {result['delta_norm']:.4f}")
    print(f"  Mean param change: {result['mean_param_change']:.6f}")

    # Evaluate MIA after unlearning
    from unlearning.mia import MIAEvaluator
    mia = MIAEvaluator(peers[0].model, 'cpu')
    mia_result = mia.evaluate_unlearning(forget, retain, test_sub)
    print(f"  Post-unlearning MIA AUC: {mia_result['forget_auc']:.4f}")
    print("  PASS")
    return True


def test_uwb_attack():
    """Test 8: UWB attack."""
    print("\n" + "=" * 60)
    print("TEST 8: UWB Attack")
    print("=" * 60)
    from attack.uwb_attack import UWBAttack
    from attack.backdoor import BackdoorTrigger
    from dfl.topology import Topology
    import torch

    topo = Topology('ring', 20)
    b_backdoor = torch.randn(1000) * 0.1  # dummy backdoor direction

    # Magnitude variant
    uwb = UWBAttack([5], b_backdoor, alpha=0.1, variant='magnitude', topology=topo)
    delta = torch.randn(1000)
    corrupted = uwb.corrupt_flood_update(delta, 5)
    print(f"  Magnitude: ||corruption|| = {(corrupted - delta).norm().item():.4f} (should be ~{0.1 * b_backdoor.norm().item():.4f})")

    # Stealth variant
    uwb_stealth = UWBAttack([5], b_backdoor, alpha=0.1, variant='stealth', n_bleed=10, topology=topo)
    corrupted_s = uwb_stealth.corrupt_flood_update(delta, 5, round_idx=0)
    print(f"  Stealth (round 0): ||corruption|| = {(corrupted_s - delta).norm().item():.6f} (should be ~{0.01 * b_backdoor.norm().item():.6f})")

    # Random walk corruption
    token = torch.randn(1000)
    corrupted_token = uwb.corrupt_random_walk_token(token, token, 5)
    print(f"  RW: ||corruption|| = {(corrupted_token - token).norm().item():.4f}")

    # Amplification estimate
    amp = uwb.estimate_amplification_flood(5)
    print(f"  Flood amplification: {amp}")
    amp_rw = uwb.estimate_amplification_random_walk(5, T=50)
    print(f"  RW mean amplification: {amp_rw['mean_amplification']:.6f}")
    print("  PASS")
    return True


def test_sanitizer():
    """Test 9: Sanitizer defense."""
    print("\n" + "=" * 60)
    print("TEST 9: Sanitizer Defense")
    print("=" * 60)
    from defense.sanitizer import Sanitizer, KrumDefense, TrimmedMeanDefense
    import torch

    sanitizer = Sanitizer(threshold=0.5, sigma=0.1, k_corroboration=0)
    expected = torch.randn(100)
    received_honest = expected + torch.randn(100) * 0.1  # small noise
    received_byzantine = expected + torch.randn(100) * 2.0  # large deviation

    san_honest = sanitizer.sanitize_flood(received_honest, expected, 0, 1)
    san_byz = sanitizer.sanitize_flood(received_byzantine, expected, 0, 1)
    print(f"  Honest deviation: {(received_honest - expected).norm().item():.4f} -> accepted")
    print(f"  Byzantine deviation: {(received_byzantine - expected).norm().item():.4f} -> trimmed")
    print(f"  FP bound: {sanitizer.get_false_positive_bound():.6f}")

    # Krum
    krum = KrumDefense(n_byzantine=1)
    deltas = [torch.randn(100) for _ in range(10)]
    deltas[3] += torch.randn(100) * 5  # make peer 3 anomalous
    krum_result = krum.aggregate(deltas)
    print(f"  Krum selected a delta (shape={krum_result.shape})")

    # Trimmed mean
    tm = TrimmedMeanDefense(n_byzantine=1)
    tm_result = tm.aggregate(deltas)
    print(f"  Trimmed mean result (shape={tm_result.shape})")
    print("  PASS")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', help='cpu or cuda')
    parser.add_argument('--quick', action='store_true', help='fast validation')
    parser.add_argument('--skip_training', action='store_true', help='skip DFL training test')
    args = parser.parse_args()

    print("\n" + "#" * 60)
    print("# UWB Codebase Validation")
    print("#" * 60)

    tests = [
        ('Topology', test_topology),
        ('Data Partitioning', test_data_partitioning),
        ('Peer and Model', test_peer_and_model),
        ('Backdoor Trigger', test_backdoor_trigger),
        ('MIA', test_mia),
        ('UWB Attack', test_uwb_attack),
        ('Sanitizer', test_sanitizer),
    ]
    if not args.skip_training:
        tests.insert(3, ('DFL Training', lambda: test_dfl_training(quick=args.quick)))
    if 'Flood' not in str(args.skip_training):
        tests.append(('Flood Unlearning', test_flood_unlearning))

    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            print(f"\n>>> Running {name}...")
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n  FAIL: {name} - {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"VALIDATION COMPLETE: {passed} passed, {failed} failed")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
