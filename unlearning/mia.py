"""Membership Inference Attack (MIA) for evaluating unlearning efficacy.

Implements:
- Loss-threshold MIA (Yeom et al., IEEE S&P 2018)
- Confidence-based MIA (Salem et al., USENIX Security 2020)
"""
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score


class MIAEvaluator:
    """Membership Inference Attack evaluator.

    After unlearning, the forget set should be indistinguishable from
    non-member (test) data. We measure this via MIA AUC.
    AUC ≈ 0.5 means unlearning is effective (random guessing).
    AUC >> 0.5 means the model still remembers the forget set.
    """

    def __init__(self, model, device: str = 'cuda'):
        self.model = model
        self.device = device

    def loss_threshold_mia(self, forget_data, retain_data, test_data,
                            batch_size: int = 64) -> dict:
        """Loss-threshold MIA (Yeom et al., 2018).

        Insight: member (train) samples tend to have lower loss.
        After unlearning, forget samples should have loss similar to non-members.

        Metric: AUC of using loss as membership predictor.
        Target: AUC ≈ 0.5 (random guessing) = unlearning successful.
        """
        forget_losses = self._compute_losses(forget_data, batch_size)
        retain_losses = self._compute_losses(retain_data, batch_size)
        test_losses = self._compute_losses(test_data, batch_size)

        # MIA: member = forget/retain (low loss), non-member = test (high loss)
        # We compute AUC: can we distinguish forget (member) from test (non-member)?
        scores = np.concatenate([forget_losses, test_losses])
        labels = np.concatenate([np.ones(len(forget_losses)),
                                 np.zeros(len(test_losses))])
        try:
            auc = roc_auc_score(labels, -scores)  # negative because low loss = member
        except ValueError:
            auc = 0.5

        # Also compute retain vs test (should be high — retain is still member)
        scores_retain = np.concatenate([retain_losses, test_losses])
        labels_retain = np.concatenate([np.ones(len(retain_losses)),
                                         np.zeros(len(test_losses))])
        try:
            auc_retain = roc_auc_score(labels_retain, -scores_retain)
        except ValueError:
            auc_retain = 0.5

        return {
            'forget_auc': auc,
            'retain_auc': auc_retain,
            'forget_loss_mean': float(np.mean(forget_losses)),
            'retain_loss_mean': float(np.mean(retain_losses)),
            'test_loss_mean': float(np.mean(test_losses)),
        }

    def confidence_mia(self, forget_data, test_data, batch_size: int = 64) -> dict:
        """Confidence-based MIA (Salem et al., 2020).

        Uses max softmax probability as membership signal.
        """
        forget_conf = self._compute_confidence(forget_data, batch_size)
        test_conf = self._compute_confidence(test_data, batch_size)

        scores = np.concatenate([forget_conf, test_conf])
        labels = np.concatenate([np.ones(len(forget_conf)),
                                 np.zeros(len(test_conf))])
        try:
            auc = roc_auc_score(labels, scores)
        except ValueError:
            auc = 0.5
        return {'confidence_auc': auc}

    def _compute_losses(self, data, batch_size: int = 64) -> np.ndarray:
        """Compute per-sample cross-entropy loss."""
        self.model.eval()
        losses = []
        loader = DataLoader(data, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss = torch.nn.functional.cross_entropy(logits, y, reduction='none')
                losses.extend(loss.cpu().numpy())
        return np.array(losses)

    def _compute_confidence(self, data, batch_size: int = 64) -> np.ndarray:
        """Compute max softmax probability per sample."""
        self.model.eval()
        confs = []
        loader = DataLoader(data, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)
                max_conf, _ = probs.max(dim=1)
                confs.extend(max_conf.cpu().numpy())
        return np.array(confs)

    def evaluate_unlearning(self, forget_data, retain_data, test_data,
                            batch_size: int = 64) -> dict:
        """Comprehensive unlearning evaluation.

        Returns AUC for both loss-based and confidence-based MIA.
        Lower AUC (closer to 0.5) = better unlearning.
        """
        loss_result = self.loss_threshold_mia(forget_data, retain_data, test_data, batch_size)
        conf_result = self.confidence_mia(forget_data, test_data, batch_size)
        result = {**loss_result, **conf_result}
        result['unlearning_effective'] = loss_result['forget_auc'] < 0.55
        return result
