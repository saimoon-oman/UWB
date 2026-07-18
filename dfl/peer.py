"""Peer class for DFL: local model, data, gradient computation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


class Peer:
    """A DFL peer with local model, data, and gradient computation."""

    def __init__(self, peer_id: int, model: nn.Module, train_data, test_data,
                 device: str = 'cuda', lr: float = 0.01, batch_size: int = 64):
        self.id = peer_id
        self.model = model.to(device)
        self.train_data = train_data
        self.test_data = test_data
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.is_byzantine = False
        self._optimizer = None

    @property
    def optimizer(self):
        if self._optimizer is None:
            self._optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr,
                                                momentum=0.9, weight_decay=5e-4)
        return self._optimizer

    def local_train(self, epochs: int = 1, lr: float = None):
        """Local training for E epochs on local data."""
        self.model.train()
        if lr is not None:
            for g in self.optimizer.param_groups:
                g['lr'] = lr
        loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True,
                            drop_last=False)
        total_loss = 0.0
        n_batches = 0
        for epoch in range(epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1
        return total_loss / max(n_batches, 1)

    def get_model_params(self) -> torch.Tensor:
        """Flatten model parameters to a 1D tensor."""
        params = []
        for p in self.model.parameters():
            params.append(p.data.view(-1))
        return torch.cat(params)

    def set_model_params(self, params: torch.Tensor):
        """Set model parameters from a 1D tensor."""
        idx = 0
        for p in self.model.parameters():
            n = p.numel()
            p.data.copy_(params[idx:idx + n].view_as(p).to(p.device))
            idx += n

    def compute_gradient(self, data=None, target_label=None) -> torch.Tensor:
        """Compute gradient on a batch or given data.

        If target_label is set, computes gradient w.r.t. that label (for backdoor).
        """
        self.model.zero_grad()
        if data is not None:
            if isinstance(data, (list, tuple)) and len(data) == 2:
                x, y = data
            else:
                x = data
                y = None
        else:
            loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)
            x, y = next(iter(loader))

        x = x.to(self.device)
        if y is not None:
            y = y.to(self.device)
        if target_label is not None:
            y = torch.full_like(y, target_label) if y is not None else \
                torch.full((x.size(0),), target_label, dtype=torch.long, device=self.device)

        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        grads = []
        for p in self.model.parameters():
            if p.grad is not None:
                grads.append(p.grad.view(-1))
            else:
                grads.append(torch.zeros_like(p).view(-1))
        return torch.cat(grads)

    def compute_fisher_diagonal(self, data=None) -> torch.Tensor:
        """Compute diagonal Fisher Information Matrix approximation.

        Fisher = E[(grad log p(y|x))^2] ≈ (grad of loss)^2 averaged over data.
        Used in Wu et al. for Newton-style corrective update.
        """
        self.model.eval()
        if data is None:
            loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)
            x, y = next(iter(loader))
        else:
            if isinstance(data, (list, tuple)) and len(data) == 2:
                x, y = data
            else:
                x = data
                y = torch.zeros(x.size(0), dtype=torch.long)

        x, y = x.to(self.device), y.to(self.device)
        self.model.zero_grad()
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        fisher = []
        for p in self.model.parameters():
            if p.grad is not None:
                fisher.append(p.grad.view(-1) ** 2)
            else:
                fisher.append(torch.zeros(p.numel(), device=self.device))
        return torch.cat(fisher)

    def evaluate(self, data=None) -> dict:
        """Return accuracy on test data (or given data)."""
        self.model.eval()
        eval_data = data if data is not None else self.test_data
        if eval_data is None:
            return {"accuracy": 0.0}
        loader = DataLoader(eval_data, batch_size=128, shuffle=False)
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                pred = self.model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        return {"accuracy": correct / max(total, 1)}

    def evaluate_backdoor(self, trigger_fn, target_label: int, data=None) -> dict:
        """Evaluate backdoor attack success rate on triggered data.

        Args:
            trigger_fn: callable(x_batch) -> x_batch_triggered
            target_label: the backdoor target label
            data: optional test data (defaults to self.test_data)
        """
        self.model.eval()
        eval_data = data if data is not None else self.test_data
        if eval_data is None:
            return {"asr": 0.0}
        loader = DataLoader(eval_data, batch_size=128, shuffle=False)
        correct_backdoor, total = 0, 0
        clean_correct, clean_total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                # Backdoor ASR: triggered inputs classified as target
                x_triggered = trigger_fn(x.clone())
                pred_bd = self.model(x_triggered).argmax(1)
                # Only count samples whose original label != target
                mask = y != target_label
                if mask.sum() > 0:
                    correct_backdoor += (pred_bd[mask] == target_label).sum().item()
                    total += mask.sum().item()
                # Clean accuracy
                pred_clean = self.model(x).argmax(1)
                clean_correct += (pred_clean == y).sum().item()
                clean_total += y.size(0)
        return {
            "asr": correct_backdoor / max(total, 1),
            "clean_acc": clean_correct / max(clean_total, 1),
        }

    def __repr__(self):
        return f"Peer(id={self.id}, byzantine={self.is_byzantine}, train_size={len(self.train_data)})"
