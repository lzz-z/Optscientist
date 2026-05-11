"""
Adam optimizer (coupled L2 regularization).

Key difference from AdamW: weight decay is applied as L2 regularization
(added to gradient before adaptive scaling), NOT decoupled like AdamW.
This means weight decay is adapted by the second moment estimate.
"""

import torch


class AdamOptimizer:
    @staticmethod
    def create(model, config):
        learning_rate = config.get('learning_rate', 6e-4)
        weight_decay = config.get('weight_decay', 1e-1)
        beta1 = config.get('beta1', 0.9)
        beta2 = config.get('beta2', 0.95)

        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]

        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"[Adam] decay params: {len(decay_params)} tensors, {num_decay:,} params")
        print(f"[Adam] no-decay params: {len(nodecay_params)} tensors, {num_nodecay:,} params")
        print(f"[Adam] lr={learning_rate}, beta1={beta1}, beta2={beta2}, weight_decay={weight_decay}")
        print(f"[Adam] Note: weight decay is COUPLED (L2 reg), unlike AdamW's decoupled decay")

        optimizer = torch.optim.Adam(
            optim_groups,
            lr=learning_rate,
            betas=(beta1, beta2),
        )
        return optimizer
