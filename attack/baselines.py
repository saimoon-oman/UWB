"""Attack baselines for comparison with UWB.

- BadFU-DFL: BadFU adapted to DFL (malicious forget client with camouflage)
- NaiveBackdoor: standard training-time backdoor (no unlearning)
"""
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


class NaiveBackdoorAttack:
    """Naive training-time backdoor attack (Bagdasaryan et al., 2020).

    A Byzantine peer trains on poisoned data during DFL training.
    The backdoor is embedded during training (not during unlearning).
    This is the baseline that standard robust aggregation (Krum, trimmed-mean) defends against.
    """

    def __init__(self, byzantine_peer_id: int, trigger, target_label: int = 0,
                 poison_fraction: float = 0.3):
        self.byzantine_peer_id = byzantine_peer_id
        self.trigger = trigger
        self.target_label = target_label
        self.poison_fraction = poison_fraction

    def poison_local_data(self, peer):
        """Create a poisoned version of a peer's training data.

        Returns a DataLoader with triggered + label-flipped samples mixed in.
        """
        clean_data = peer.train_data
        n_poison = int(len(clean_data) * self.poison_fraction)
        rng = np.random.RandomState(42 + peer.id)
        poison_indices = rng.choice(len(clean_data), n_poison, replace=False)

        # Create a poisoned dataset wrapper
        class PoisonedDataset:
            def __init__(self, base_data, poison_idx, trigger, target_label):
                self.base = base_data
                self.poison_idx = set(poison_idx.tolist())
                self.trigger = trigger
                self.target_label = target_label

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                x, y = self.base[idx]
                if idx in self.poison_idx:
                    x = self.trigger.add_trigger(x.unsqueeze(0)).squeeze(0)
                    y = self.target_label
                return x, y

        return PoisonedDataset(clean_data, poison_indices, self.trigger, self.target_label)


class BadFUAdapted:
    """BadFU adapted to DFL (Lu et al. 2025, adapted).

    In BadFU-DFL, the MALICIOUS forget client uses camouflage:
    - Backdoor samples: trigger + target label
    - Camouflage samples: trigger + original label
    During training, camouflage cancels the backdoor.
    After unlearning the camouflage, the backdoor is activated.

    KEY DIFFERENCE from UWB: here the FORGET CLIENT is the attacker.
    In UWB, a DIFFERENT peer on the propagation path is the attacker.

    This baseline tests whether camouflage alone works in DFL (no server).
    Hypothesis: camouflage is less effective in DFL because gossip averaging
    dilutes the camouflage gradients differently than server aggregation.
    """

    def __init__(self, forget_client_id: int, trigger, target_label: int = 0,
                 backdoor_fraction: float = 0.1, camouflage_fraction: float = 0.1):
        self.forget_client_id = forget_client_id  # the attacker IS the forget client
        self.trigger = trigger
        self.target_label = target_label
        self.backdoor_fraction = backdoor_fraction
        self.camouflage_fraction = camouflage_fraction

    def prepare_malicious_data(self, peer):
        """Create a dataset with backdoor + camouflage samples for the malicious client.

        - D_bd: trigger + target label (implants backdoor)
        - D_c: trigger + original label (camouflages backdoor)
        - D_clean: original data
        """
        clean_data = peer.train_data
        n = len(clean_data)
        rng = np.random.RandomState(42 + peer.id)

        n_bd = int(n * self.backdoor_fraction)
        n_cam = int(n * self.camouflage_fraction)

        all_indices = rng.permutation(n)
        bd_indices = all_indices[:n_bd]
        cam_indices = all_indices[n_bd:n_bd + n_cam]

        class BadFUDataset:
            def __init__(self, base, bd_idx, cam_idx, trigger, target):
                self.base = base
                self.bd_idx = set(bd_idx.tolist())
                self.cam_idx = set(cam_idx.tolist())
                self.trigger = trigger
                self.target = target

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                x, y = self.base[idx]
                if idx in self.bd_idx:
                    x = self.trigger.add_trigger(x.unsqueeze(0)).squeeze(0)
                    y = self.target
                elif idx in self.cam_idx:
                    x = self.trigger.add_trigger(x.unsqueeze(0)).squeeze(0)
                    # Keep original label (camouflage)
                return x, y

        return BadFUDataset(clean_data, bd_indices, cam_indices,
                             self.trigger, self.target_label)

    def get_camouflage_indices(self, peer):
        """Get the indices of camouflage samples (for unlearning request)."""
        n = len(peer.train_data)
        rng = np.random.RandomState(42 + peer.id)
        n_bd = int(n * self.backdoor_fraction)
        n_cam = int(n * self.camouflage_fraction)
        all_indices = rng.permutation(n)
        return all_indices[n_bd:n_bd + n_cam].tolist()
