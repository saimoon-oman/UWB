"""Main experiment runner for UWB.

Executes the full experiment pipeline:
1. Build topology
2. Load and partition data
3. Initialize peers
4. Train DFL
5. Select forget client + forget set
6. Run unlearning (honest, attacked, defended)
7. Evaluate: ASR, MIA, accuracy
"""
import os
import sys
import yaml
import json
import time
import torch
import numpy as np
from typing import Dict, Optional
from copy import deepcopy

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ExperimentRunner:
    """Run UWB experiments from YAML configs."""

    def __init__(self, config: dict, device: str = None):
        self.config = config
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = {}
        self.timestamp = time.strftime('%Y%m%d_%H%M%S')

    @classmethod
    def from_yaml(cls, config_path: str, device: str = None):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return cls(config, device)

    def run(self, exp_name: str = 'default', save_path: str = None) -> dict:
        """Run a full experiment."""
        cfg = self.config
        print(f"\n{'='*60}")
        print(f"Experiment: {exp_name}")
        print(f"{'='*60}")
        print(f"Dataset: {cfg['dataset']}, Model: {cfg['model']}")
        print(f"Topology: {cfg['topology']}, N_peers: {cfg['n_peers']}")
        print(f"Unlearning: {cfg['unlearning']}, Attack: {cfg.get('attack', 'none')}")
        print(f"Defense: {cfg.get('defense', 'none')}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")

        torch.manual_seed(cfg.get('seed', 42))
        np.random.seed(cfg.get('seed', 42))

        # 1. Build topology
        from dfl.topology import Topology
        topo = Topology(cfg['topology'], cfg['n_peers'],
                        seed=cfg.get('seed', 42),
                        **cfg.get('topo_kwargs', {}))
        print(f"Topology: {topo}")

        # 2. Load and partition data
        dataset, test_dataset = self._load_datasets(cfg['dataset'])
        from dfl.data_partitioning import DataPartitioner
        partitions = DataPartitioner.partition_dirichlet(
            dataset, cfg['n_peers'],
            alpha=cfg.get('alpha_dirichlet', 0.5),
            n_classes=cfg.get('n_classes', 10),
            seed=cfg.get('seed', 42))
        print(f"Partitioned data for {cfg['n_peers']} peers (alpha={cfg.get('alpha_dirichlet', 0.5)})")

        # 3. Initialize peers
        from dfl.peer import Peer
        from models.models import get_model
        model_name = cfg['model']
        n_classes = cfg.get('n_classes', 10)
        in_channels = cfg.get('in_channels', 3)
        peers = []
        for i in range(cfg['n_peers']):
            model = get_model(model_name, n_classes, in_channels)
            peer = Peer(i, model, partitions[i], test_dataset,
                        self.device, lr=cfg.get('lr', 0.01),
                        batch_size=cfg.get('batch_size', 64))
            peers.append(peer)
        print(f"Initialized {len(peers)} peers")

        # 4. Train DFL
        from dfl.trainer import DFLTrainer
        trainer = DFLTrainer(peers, topo, lr=cfg.get('lr', 0.01),
                             device=self.device,
                             local_epochs=cfg.get('local_epochs', 1))
        print(f"\nTraining DFL for {cfg['n_train_rounds']} rounds...")
        trainer.train(cfg['n_train_rounds'], verbose=True, eval_every=20)
        train_accs = [p.evaluate()['accuracy'] for p in peers]
        print(f"\nPost-training: mean acc = {np.mean(train_accs):.4f} +/- {np.std(train_accs):.4f}")

        # Save trained models
        if save_path:
            trainer.save_state(os.path.join(save_path, f'{exp_name}_trained.pt'))

        # 5. Select forget client + forget set
        forget_client_id = cfg.get('forget_client', 0)
        forget_fraction = cfg.get('forget_fraction', 0.1)
        forget_set, retain_set = DataPartitioner.get_forget_set(
            partitions[forget_client_id], forget_fraction,
            seed=cfg.get('seed', 42))
        print(f"\nForget client: {forget_client_id}")
        print(f"Forget set size: {len(forget_set)}, Retain set size: {len(retain_set)}")

        # 6. Setup backdoor (if attack)
        backdoor_trigger = None
        b_backdoor = None
        attack = cfg.get('attack', 'none')
        if attack != 'none':
            from attack.backdoor import BackdoorTrigger
            trigger_type = cfg.get('trigger_type', 'badnet')
            target_label = cfg.get('target_label', 0)
            bb_path = cfg.get('backdoorbench_path', None)
            backdoor_trigger = BackdoorTrigger(
                trigger_type=trigger_type,
                target_label=target_label,
                image_size=32,
                backdoorbench_path=bb_path)
            # Compute backdoor direction
            loader = torch.utils.data.DataLoader(forget_set, batch_size=32, shuffle=True)
            b_backdoor = backdoor_trigger.compute_backdoor_gradient(
                peers[forget_client_id].model, loader, self.device, n_batches=3)
            print(f"Backdoor direction norm: {b_backdoor.norm().item():.4f}")

        # 7. Run unlearning
        unlearning_method = cfg.get('unlearning', 'flood')
        attack_params = cfg.get('attack_params', {})

        if unlearning_method == 'flood':
            result = self._run_flood_unlearning(
                peers, topo, forget_client_id, forget_set,
                attack, backdoor_trigger, b_backdoor, attack_params, cfg)
        elif unlearning_method == 'random_walk':
            result = self._run_random_walk_unlearning(
                peers, topo, forget_client_id, forget_set,
                attack, backdoor_trigger, b_backdoor, attack_params, cfg)
        else:
            result = {}

        # 8. Evaluate
        print(f"\n{'='*60}")
        print("EVALUATION")
        print(f"{'='*60}")
        eval_results = self._evaluate(peers, forget_set, retain_set, test_dataset,
                                       backdoor_trigger, cfg)

        # Combine results
        full_results = {
            'experiment': exp_name,
            'config': cfg,
            'training': {
                'mean_acc': float(np.mean(train_accs)),
                'std_acc': float(np.std(train_accs)),
            },
            'unlearning': result,
            'evaluation': eval_results,
        }
        self.results[exp_name] = full_results

        # Print summary
        print(f"\n--- Results Summary ---")
        print(f"Train accuracy: {full_results['training']['mean_acc']:.4f}")
        print(f"MIA forget AUC: {eval_results.get('mia_forget_auc', 'N/A')}")
        if 'asr' in eval_results:
            print(f"ASR: {eval_results['asr']:.4f}")
        print(f"Post-unlearning acc: {eval_results.get('mean_acc', 'N/A'):.4f}")

        # Save results
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            results_file = os.path.join(save_path, f'{exp_name}_results.json')
            with open(results_file, 'w') as f:
                json.dump(full_results, f, indent=2, default=str)
            print(f"\nResults saved to {results_file}")

        return full_results

    def _run_flood_unlearning(self, peers, topo, forget_client_id, forget_set,
                               attack, trigger, b_backdoor, attack_params, cfg):
        """Run flood-broadcast unlearning (possibly attacked)."""
        from unlearning.flood_unlearning import FloodUnlearning

        unlearner = FloodUnlearning(
            peers, topo, forget_client_id, forget_set,
            self.device, sigma=cfg.get('sigma', 0.01))
        result = unlearner.unlearn(add_noise=cfg.get('add_noise', True))
        print(f"Flood unlearning: delta_norm={result['delta_norm']:.4f}")

        # Apply attack if specified
        if attack != 'none' and attack != 'badfu_dfl':
            from attack.uwb_attack import UWBAttack
            alpha = attack_params.get('alpha', 0.1)
            variant = attack_params.get('variant', 'magnitude')
            byzantine_peers = attack_params.get('byzantine_peers', [1])
            uwb = UWBAttack(byzantine_peers, b_backdoor, alpha, variant,
                             topology=topo, target_label=cfg.get('target_label', 0))
            # Corrupt: add backdoor to all peers in byzantine subtree
            for b_id in byzantine_peers:
                subtree = uwb.get_corrupted_subtree(b_id, forget_client_id)
                print(f"  Byzantine peer {b_id} corrupts {len(subtree)} peers")
                for v_id in subtree:
                    params = peers[v_id].get_model_params()
                    corrupted = uwb.corrupt_flood_update(params, b_id)
                    peers[v_id].set_model_params(corrupted)
            result['attack'] = {
                'byzantine_peers': byzantine_peers,
                'alpha': alpha,
                'variant': variant,
                'n_corrupted': sum(len(uwb.get_corrupted_subtree(b, forget_client_id))
                                   for b in byzantine_peers),
            }
        return result

    def _run_random_walk_unlearning(self, peers, topo, forget_client_id, forget_set,
                                      attack, trigger, b_backdoor, attack_params, cfg):
        """Run random-walk unlearning (possibly attacked)."""
        from unlearning.random_walk_unlearning import RandomWalkUnlearning

        unlearner = RandomWalkUnlearning(
            peers, topo, forget_client_id, forget_set,
            self.device, p=cfg.get('p', 0.1), sigma=cfg.get('sigma', 0.01),
            trust_radius=cfg.get('trust_radius', 1.0),
            n_steps=cfg.get('n_unlearn_steps', 100), lr=cfg.get('unlearn_lr', 0.01))
        result = unlearner.unlearn(add_noise=cfg.get('add_noise', True))
        print(f"Random walk unlearning: {result['n_visits_u']} visits to u "
              f"(rate={result['visit_rate_u']:.3f})")
        return result

    def _evaluate(self, peers, forget_set, retain_set, test_dataset, trigger, cfg):
        """Evaluate unlearning + attack + defense."""
        from unlearning.mia import MIAEvaluator
        results = {}

        # MIA on forget client
        forget_client_id = cfg.get('forget_client', 0)
        mia = MIAEvaluator(peers[forget_client_id].model, self.device)
        mia_result = mia.evaluate_unlearning(forget_set, retain_set, test_dataset)
        results['mia_forget_auc'] = mia_result['forget_auc']
        results['mia_retain_auc'] = mia_result['retain_auc']
        results['mia_confidence_auc'] = mia_result.get('confidence_auc', 0.5)
        results['forget_loss'] = mia_result['forget_loss_mean']
        results['retain_loss'] = mia_result['retain_loss_mean']
        results['test_loss'] = mia_result['test_loss_mean']

        # Accuracy
        accs = [p.evaluate()['accuracy'] for p in peers]
        results['mean_acc'] = float(np.mean(accs))
        results['std_acc'] = float(np.std(accs))
        results['forget_client_acc'] = accs[forget_client_id]

        # ASR (if trigger is set)
        if trigger is not None:
            target_label = cfg.get('target_label', 0)
            asr_results = []
            clean_accs = []
            for p in peers:
                bd_eval = p.evaluate_backdoor(
                    lambda x: trigger.add_trigger(x), target_label, test_dataset)
                asr_results.append(bd_eval['asr'])
                clean_accs.append(bd_eval['clean_acc'])
            results['asr'] = float(np.mean(asr_results))
            results['asr_std'] = float(np.std(asr_results))
            results['asr_max'] = float(np.max(asr_results))
            results['clean_acc_with_trigger'] = float(np.mean(clean_accs))
            results['clean_acc_drop'] = results['mean_acc'] - results['clean_acc_with_trigger']

        return results

    def _load_datasets(self, name: str):
        import torchvision
        import torchvision.transforms as transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        data_root = './data'
        if name == 'cifar10':
            train = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
            test = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
            return train, test
        elif name == 'cifar100':
            train = torchvision.datasets.CIFAR100(root=data_root, train=True, download=True, transform=transform)
            test = torchvision.datasets.CIFAR100(root=data_root, train=False, download=True, transform=transform)
            return train, test
        elif name == 'mnist':
            transform_m = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            train = torchvision.datasets.MNIST(root=data_root, train=True, download=True, transform=transform_m)
            test = torchvision.datasets.MNIST(root=data_root, train=False, download=True, transform=transform_m)
            return train, test
        else:
            raise ValueError(f"Unknown dataset: {name}")
