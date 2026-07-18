"""Run main UWB experiments.

Experiment matrix:
E1: Attack efficacy across 5 topologies (no defense)
E2: Attack variants comparison (magnitude, rotation, stealth)
E3: Defense comparison (sanitizer, Krum, trimmed-mean, none)
E4: Multi-dataset (CIFAR-10, CIFAR-100, MNIST)
E5: Scalability (20, 50, 100 peers)

Usage:
    python run_experiments.py --exp e1 --device cuda
    python run_experiments.py --exp all --device cuda
"""
import os
import sys
import json
import time
import argparse
import yaml
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.main import ExperimentRunner


def get_base_config(**overrides):
    """Get base config with overrides."""
    config = {
        'dataset': 'cifar10',
        'n_classes': 10,
        'in_channels': 3,
        'model': 'simple_cnn',
        'n_peers': 20,
        'topology': 'ring',
        'n_train_rounds': 100,
        'lr': 0.01,
        'batch_size': 64,
        'local_epochs': 1,
        'alpha_dirichlet': 0.5,
        'seed': 42,
        'unlearning': 'flood',
        'forget_client': 0,
        'forget_fraction': 0.1,
        'sigma': 0.01,
        'add_noise': True,
        'attack': 'none',
        'trigger_type': 'badnet',
        'target_label': 0,
        'attack_params': {'variant': 'magnitude', 'alpha': 0.1,
                          'byzantine_peers': [5], 'n_bleed': 10},
        'defense': 'none',
        'defense_params': {'threshold': 0.1, 'k_corroboration': 3, 'trust_radius': 1.0},
        'backdoorbench_path': None,
    }
    config.update(overrides)
    return config


def run_e1(device='cuda', n_rounds=100):
    """E1: Attack efficacy across 5 topologies."""
    print("\n" + "#" * 60)
    print("# E1: Attack efficacy across 5 topologies")
    print("#" * 60)
    topologies = ['ring', 'grid', 'random_geometric', 'barabasi_albert', 'complete']
    results = {}
    for topo_name in topologies:
        cfg = get_base_config(
            topology=topo_name,
            n_train_rounds=n_rounds,
            attack='uwb',
            attack_params={'variant': 'magnitude', 'alpha': 0.1,
                           'byzantine_peers': [5], 'n_bleed': 10},
        )
        runner = ExperimentRunner(cfg, device=device)
        exp_name = f'e1_{topo_name}'
        result = runner.run(exp_name, save_path='results/e1')
        results[topo_name] = result
    return results


def run_e2(device='cuda', n_rounds=100):
    """E2: Attack variants comparison."""
    print("\n" + "#" * 60)
    print("# E2: Attack variants comparison")
    print("#" * 60)
    variants = ['magnitude', 'rotation', 'stealth']
    results = {}
    for variant in variants:
        cfg = get_base_config(
            topology='ring',
            n_train_rounds=n_rounds,
            attack='uwb',
            attack_params={'variant': variant, 'alpha': 0.1,
                           'byzantine_peers': [5], 'n_bleed': 10},
        )
        runner = ExperimentRunner(cfg, device=device)
        exp_name = f'e2_{variant}'
        result = runner.run(exp_name, save_path='results/e2')
        results[variant] = result
    return results


def run_e3(device='cuda', n_rounds=100):
    """E3: Defense comparison."""
    print("\n" + "#" * 60)
    print("# E3: Defense comparison")
    print("#" * 60)
    defenses = ['none', 'sanitizer', 'krum', 'trimmed_mean']
    results = {}
    for defense in defenses:
        cfg = get_base_config(
            topology='ring',
            n_train_rounds=n_rounds,
            attack='uwb',
            defense=defense,
            attack_params={'variant': 'magnitude', 'alpha': 0.1,
                           'byzantine_peers': [5], 'n_bleed': 10},
        )
        runner = ExperimentRunner(cfg, device=device)
        exp_name = f'e3_{defense}'
        result = runner.run(exp_name, save_path='results/e3')
        results[defense] = result
    return results


def run_e4(device='cuda', n_rounds=100):
    """E4: Multi-dataset."""
    print("\n" + "#" * 60)
    print("# E4: Multi-dataset")
    print("#" * 60)
    datasets = ['cifar10', 'cifar100', 'mnist']
    results = {}
    for ds in datasets:
        in_ch = 1 if ds == 'mnist' else 3
        n_cls = 100 if ds == 'cifar100' else 10
        cfg = get_base_config(
            dataset=ds,
            in_channels=in_ch,
            n_classes=n_cls,
            topology='ring',
            n_train_rounds=n_rounds,
            attack='uwb',
            attack_params={'variant': 'magnitude', 'alpha': 0.1,
                           'byzantine_peers': [5], 'n_bleed': 10},
        )
        runner = ExperimentRunner(cfg, device=device)
        exp_name = f'e4_{ds}'
        result = runner.run(exp_name, save_path='results/e4')
        results[ds] = result
    return results


def run_e5(device='cuda', n_rounds=100):
    """E5: Scalability."""
    print("\n" + "#" * 60)
    print("# E5: Scalability")
    print("#" * 60)
    n_peers_list = [20, 50, 100]
    results = {}
    for n in n_peers_list:
        cfg = get_base_config(
            n_peers=n,
            topology='ring',
            n_train_rounds=n_rounds,
            attack='uwb',
            attack_params={'variant': 'magnitude', 'alpha': 0.1,
                           'byzantine_peers': [n // 4], 'n_bleed': 10},
        )
        runner = ExperimentRunner(cfg, device=device)
        exp_name = f'e5_{n}peers'
        result = runner.run(exp_name, save_path='results/e5')
        results[n] = result
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default='e1', help='e1-e5 or all')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rounds', type=int, default=100, help='training rounds')
    args = parser.parse_args()

    start_time = time.time()

    if args.exp == 'e1' or args.exp == 'all':
        run_e1(args.device, args.rounds)
    if args.exp == 'e2' or args.exp == 'all':
        run_e2(args.device, args.rounds)
    if args.exp == 'e3' or args.exp == 'all':
        run_e3(args.device, args.rounds)
    if args.exp == 'e4' or args.exp == 'all':
        run_e4(args.device, args.rounds)
    if args.exp == 'e5' or args.exp == 'all':
        run_e5(args.device, args.rounds)

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == '__main__':
    main()
