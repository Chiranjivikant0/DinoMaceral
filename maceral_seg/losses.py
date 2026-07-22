"""Combined loss: weighted CE + focal + Dice, all ignore-index aware."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import IGNORE_INDEX, NUM_CLASSES


class CombinedLoss(nn.Module):
    def __init__(self, class_weights=None, w_ce=1.0, w_focal=1.0, w_dice=1.0, gamma=2.0):
        super().__init__()
        self.register_buffer("cw", class_weights if class_weights is not None
                             else torch.ones(NUM_CLASSES))
        self.w_ce, self.w_focal, self.w_dice, self.gamma = w_ce, w_focal, w_dice, gamma

    def forward(self, logits, target):
        losses = {}
        if self.w_ce:
            losses["ce"] = self.w_ce * F.cross_entropy(
                logits, target, weight=self.cw, ignore_index=IGNORE_INDEX)
        if self.w_focal:
            losses["focal"] = self.w_focal * self._focal(logits, target)
        if self.w_dice:
            losses["dice"] = self.w_dice * self._dice(logits, target)
        total = sum(losses.values())
        return total, {k: v.detach() for k, v in losses.items()}

    def _focal(self, logits, target):
        valid = target != IGNORE_INDEX
        if valid.sum() == 0:
            return logits.sum() * 0.0
        t = target.clone()
        t[~valid] = 0
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, t.unsqueeze(1)).squeeze(1)          # B,H,W
        p_t = logp_t.exp()
        w_t = self.cw.to(logits.device).gather(0, t.view(-1)).view_as(t)
        loss = -w_t * (1 - p_t) ** self.gamma * logp_t
        return loss[valid].mean()

    def _dice(self, logits, target, eps=1.0):
        valid = (target != IGNORE_INDEX).unsqueeze(1).float()       # B,1,H,W
        t = target.clone()
        t[target == IGNORE_INDEX] = 0
        onehot = F.one_hot(t, NUM_CLASSES).permute(0, 3, 1, 2).float() * valid
        prob = logits.softmax(1) * valid
        dims = (0, 2, 3)
        inter = (prob * onehot).sum(dims)
        denom = prob.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + eps) / (denom + eps)
        return 1 - dice.mean()
