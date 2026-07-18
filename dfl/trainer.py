"""D-PSGD trainer with gossip averaging for Decentralized Federated Learning."""
import torch
import numpy as np
from typing import List
import copy


class DFLTrainer:
    """Decentralized Parallel SGD trainer.

    Implements D-PSGD (Lian et al., NeurIPS 2017):
    1. Each peer does local SGD step(s)
    2. Gossip averaging: each peer mixes with neighbors via W
    """

    def __init__(self, peers: List, topology, lr: float = 0.01,
                 batch_size: int = 64, device: str = 'cuda',
                 local_epochs: int = 1):
        self.peers = peers
        self.topology = topology
        self.lr = lr
        self.batch_size = batch_size
        self.device = device
        self.local_epochs = local_epochs
        self.history = {'round': [], 'mean_acc': [], 'std_acc': [],
                        'max_acc': [], 'min_acc': []}

    def train(self, n_rounds: int, verbose: bool = True, eval_every: int = 10):
        """Run D-PSGD for n_rounds.

        Args:
            n_rounds: number of communication rounds
            verbose: print progress
            eval_every: evaluate every N rounds
        """
        for round_idx in range(n_rounds):
            # Step 1: Local training (multiple epochs)
            for peer in self.peers:
                peer.local_train(epochs=self.local_epochs, lr=self.lr)

            # Step 2: Gossip averaging (model parameter mixing)
            self._gossip_average()

            # Step 3: Evaluation
            if round_idx % eval_every == 0 or round_idx == n_rounds - 1:
                accs = [p.evaluate()['accuracy'] for p in self.peers]
                mean_acc = float(np.mean(accs))
                std_acc = float(np.std(accs))
                self.history['round'].append(round_idx)
                self.history['mean_acc'].append(mean_acc)
                self.history['std_acc'].append(std_acc)
                self.history['max_acc'].append(float(np.max(accs)))
                self.history['min_acc'].append(float(np.min(accs)))
                if verbose:
                    print(f"  Round {round_idx:4d}: acc = {mean_acc:.4f} +/- {std_acc:.4f} "
                          f"(min={np.min(accs):.4f}, max={np.max(accs):.4f})")
        return self.peers

    def _gossip_average(self):
        """Gossip averaging: each peer mixes with neighbors via W.

        IMPORTANT: snapshot all params BEFORE mixing to avoid in-place modification.
        """
        with torch.no_grad():
            # Snapshot all params before mixing
            all_params = {}
            for peer in self.peers:
                all_params[peer.id] = peer.get_model_params().clone()

            # Mix
            for peer in self.peers:
                mixed = torch.zeros_like(all_params[peer.id])
                # Self weight
                w_self = self.topology.W[peer.id, peer.id]
                mixed += w_self * all_params[peer.id]
                # Neighbor weights
                for nbr_id in self.topology.get_neighbors(peer.id):
                    w = self.topology.W[peer.id, nbr_id]
                    mixed += w * all_params[nbr_id]
                peer.set_model_params(mixed)

    def get_consensus_error(self) -> float:
        """Compute consensus error: mean pairwise distance between peer models."""
        params = [p.get_model_params() for p in self.peers]
        n = len(params)
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total += (params[i] - params[j]).norm().item()
                count += 1
        return total / max(count, 1)

    def save_state(self, path: str):
        """Save all peer models."""
        states = {p.id: p.model.state_dict() for p in self.peers}
        torch.save(states, path)

    def load_state(self, path: str):
        """Load all peer models."""
        states = torch.load(path, map_location=self.device)
        for p in self.peers:
            if p.id in states:
                p.model.load_state_dict(states[p.id])
