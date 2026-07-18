"""Data partitioning for DFL: IID and Dirichlet non-IID."""
import numpy as np
from torch.utils.data import Subset


class DataPartitioner:
    """Partition a dataset across N peers."""

    @staticmethod
    def partition_iid(dataset, n_peers: int, seed: int = 42):
        """IID partition: equal-sized random shards."""
        rng = np.random.RandomState(seed)
        n_samples = len(dataset)
        indices = rng.permutation(n_samples)
        shard_size = n_samples // n_peers
        partitions = []
        for i in range(n_peers):
            start = i * shard_size
            end = (i + 1) * shard_size if i < n_peers - 1 else n_samples
            partitions.append(Subset(dataset, indices[start:end].tolist()))
        return partitions

    @staticmethod
    def partition_dirichlet(dataset, n_peers: int, alpha: float = 0.5,
                            n_classes: int = 10, seed: int = 42,
                            min_samples: int = 10):
        """Dirichlet non-IID partition (Hsu et al., ICML 2019 style).

        For each class, draw proportions from Dirichlet(alpha) across peers.
        Ensures each peer gets at least min_samples total.
        """
        rng = np.random.RandomState(seed)
        # Get labels
        if hasattr(dataset, 'targets'):
            labels = np.array(dataset.targets)
        else:
            labels = np.array([dataset[i][1] for i in range(len(dataset))])
        # Ensure labels are 1D
        if labels.ndim > 1:
            labels = labels.flatten()

        class_indices = {c: np.where(labels == c)[0] for c in range(n_classes)}
        # Shuffle each class's indices
        for c in class_indices:
            rng.shuffle(class_indices[c])

        partitions = [[] for _ in range(n_peers)]
        for c in range(n_classes):
            props = rng.dirichlet(alpha * np.ones(n_peers))
            # Ensure at least 1 sample per peer per class if possible
            idx = class_indices[c]
            splits = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            class_parts = np.split(idx, splits)
            for i in range(n_peers):
                if i < len(class_parts):
                    partitions[i].extend(class_parts[i].tolist())

        # Ensure minimum samples per peer
        for i in range(n_peers):
            if len(partitions[i]) < min_samples:
                # Borrow from the peer with the most samples
                donor = np.argmax([len(p) for p in partitions])
                if donor != i and len(partitions[donor]) > min_samples:
                    borrow = min(min_samples - len(partitions[i]),
                                 len(partitions[donor]) - min_samples)
                    if borrow > 0:
                        partitions[i].extend(partitions[donor][:borrow])
                        partitions[donor] = partitions[donor][borrow:]

        return [Subset(dataset, p) for p in partitions]

    @staticmethod
    def get_forget_set(partition, forget_fraction: float = 0.1, seed: int = 42):
        """Split a peer's partition into forget set and retain set.

        Returns (forget_subset, retain_subset).
        """
        rng = np.random.RandomState(seed)
        indices = list(partition.indices) if hasattr(partition, 'indices') else list(range(len(partition)))
        rng.shuffle(indices)
        n_forget = int(len(indices) * forget_fraction)
        forget_idx = indices[:n_forget]
        retain_idx = indices[n_forget:]
        return (Subset(partition.dataset, forget_idx),
                Subset(partition.dataset, retain_idx))

    @staticmethod
    def get_class_based_forget_set(partition, forget_class: int = 0,
                                    forget_fraction: float = 0.5, seed: int = 42):
        """Class-based forget set: forget samples of a specific class.

        Useful for class-wise unlearning experiments.
        """
        indices = list(partition.indices) if hasattr(partition, 'indices') else list(range(len(partition)))
        if hasattr(partition.dataset, 'targets'):
            labels = np.array([partition.dataset.targets[i] for i in indices])
        else:
            labels = np.array([partition.dataset[i][1] for i in indices])
        forget_mask = labels == forget_class
        forget_idx = [indices[i] for i in range(len(indices)) if forget_mask[i]]
        # Only forget a fraction of the class
        rng = np.random.RandomState(seed)
        rng.shuffle(forget_idx)
        n_forget = int(len(forget_idx) * forget_fraction)
        forget_idx = forget_idx[:n_forget]
        forget_set = set(forget_idx)
        retain_idx = [i for i in indices if i not in forget_set]
        return (Subset(partition.dataset, forget_idx),
                Subset(partition.dataset, retain_idx))
