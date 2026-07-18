"""Backdoor trigger injection utilities.

Wraps BackdoorBench trigger classes and provides DFL-compatible interface.
Can run standalone (without BackdoorBench) for portability.
"""
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import copy


class BackdoorTrigger:
    """Backdoor trigger injection for UWB attack.

    Supports:
    - BadNets (pixel patch) — default
    - Blended (image blending)
    - Semantic (warpping-based, simplified)

    Can use BackdoorBench utilities if available, otherwise standalone.
    """

    def __init__(self, trigger_type: str = 'badnet',
                 target_label: int = 0,
                 patch_size: int = 4,
                 patch_pos: tuple = None,
                 image_size: int = 32,
                 blend_alpha: float = 0.2,
                 backdoorbench_path: str = None):
        self.trigger_type = trigger_type
        self.target_label = target_label
        self.patch_size = patch_size
        self.image_size = image_size
        self.blend_alpha = blend_alpha

        # Default patch position: bottom-right corner
        if patch_pos is None:
            self.patch_pos = (image_size - patch_size, image_size - patch_size)
        else:
            self.patch_pos = patch_pos

        # Try to import from BackdoorBench, but fall back to standalone
        self._bb_trigger = None
        if backdoorbench_path is not None:
            try:
                import sys
                sys.path.insert(0, backdoorbench_path)
                from utils.bd_img_transform.patch import AddPatchTrigger
                trigger_loc = []
                for i in range(patch_size):
                    for j in range(patch_size):
                        r = self.patch_pos[0] + i
                        c = self.patch_pos[1] + j
                        trigger_loc.append((r, c))
                trigger_ptn = [1.0] * (3 * patch_size * patch_size)
                self._bb_trigger = AddPatchTrigger(trigger_loc, trigger_ptn)
                print(f"  [BackdoorTrigger] Using BackdoorBench AddPatchTrigger")
            except Exception as e:
                print(f"  [BackdoorTrigger] BackdoorBench import failed ({e}), using standalone")
                self._bb_trigger = None

    def add_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """Add trigger to a batch of images.

        Args:
            x: tensor of shape (B, C, H, W) or (C, H, W)

        Returns:
            x_triggered: same shape with trigger added
        """
        x_triggered = x.clone()
        if self.trigger_type == 'badnet':
            return self._add_badnet_trigger(x_triggered)
        elif self.trigger_type == 'blended':
            return self._add_blended_trigger(x_triggered)
        elif self.trigger_type == 'semantic':
            return self._add_semantic_trigger(x_triggered)
        else:
            raise ValueError(f"Unknown trigger type: {self.trigger_type}")

    def _add_badnet_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """Add a pixel patch trigger (BadNets style)."""
        ps = self.patch_size
        r, c = self.patch_pos
        if x.dim() == 3:
            # (C, H, W)
            x[:, r:r+ps, c:c+ps] = 1.0  # white square
        elif x.dim() == 4:
            # (B, C, H, W)
            x[:, :, r:r+ps, c:c+ps] = 1.0
        return x

    def _add_blended_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """Add a blended trigger (hello kitty style, simplified to noise)."""
        # Generate a fixed noise pattern as trigger
        if not hasattr(self, '_blend_pattern'):
            torch.manual_seed(42)
            self._blend_pattern = torch.rand_like(x[:1] if x.dim() == 4 else x)
        pattern = self._blend_pattern
        if x.dim() == 4:
            pattern = pattern.expand_as(x)
        return self.blend_alpha * pattern + (1 - self.blend_alpha) * x

    def _add_semantic_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """Add a simple semantic trigger (color stripe)."""
        if x.dim() == 3:
            x[:, :, self.patch_pos[1]:self.patch_pos[1]+2] = 0.5  # color stripe
        elif x.dim() == 4:
            x[:, :, :, self.patch_pos[1]:self.patch_pos[1]+2] = 0.5
        return x

    def poison_dataset(self, dataset, poison_fraction: float = 0.1,
                       target_label: int = None, seed: int = 42) -> tuple:
        """Create a poisoned subset of the dataset.

        Args:
            dataset: torch Dataset
            poison_fraction: fraction of samples to poison
            target_label: target label for poisoned samples (default self.target_label)
            seed: random seed

        Returns:
            (poisoned_indices, poisoned_labels)
        """
        if target_label is None:
            target_label = self.target_label
        rng = np.random.RandomState(seed)
        n = len(dataset)
        n_poison = int(n * poison_fraction)
        indices = rng.choice(n, n_poison, replace=False)
        # The poisoned samples will have their labels flipped to target_label
        # and the trigger added at training time
        return indices, target_label

    def compute_backdoor_gradient(self, model, data_loader, device: str = 'cuda',
                                    n_batches: int = 1) -> torch.Tensor:
        """Compute the backdoor gradient direction (b_backdoor for UWB).

        This is the gradient of the backdoor loss on triggered+target-labeled data.
        Used as the backdoor direction b_backdoor in the UWB attack.

        Args:
            model: the model
            data_loader: DataLoader of clean data (will be triggered)
            device: cuda/cpu
            n_batches: how many batches to average over

        Returns:
            b_backdoor: 1D tensor (gradient direction)
        """
        model.eval()
        total_grad = None
        count = 0
        for batch_idx, (x, y) in enumerate(data_loader):
            if batch_idx >= n_batches:
                break
            x = x.to(device)
            # Add trigger
            x_triggered = self.add_trigger(x)
            # Target labels
            y_target = torch.full_like(y, self.target_label).to(device)
            # Compute gradient
            model.zero_grad()
            logits = model(x_triggered)
            loss = F.cross_entropy(logits, y_target)
            loss.backward()
            grads = []
            for p in model.parameters():
                if p.grad is not None:
                    grads.append(p.grad.view(-1))
                else:
                    grads.append(torch.zeros(p.numel(), device=device))
            batch_grad = torch.cat(grads)
            if total_grad is None:
                total_grad = batch_grad
            else:
                total_grad += batch_grad
            count += 1
        return total_grad / max(count, 1)
