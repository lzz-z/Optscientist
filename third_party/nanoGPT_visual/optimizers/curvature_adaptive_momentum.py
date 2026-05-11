"""
curvature_adaptive_momentum 优化器 (DSL 自动生成)
设计直觉: Adapts momentum using curvature estimates for faster convergence and better stability in non-convex settings.

DSL 程序:
# state m = beta1 * m + (1 - beta1) * grad
# state h = beta2 * h + (1 - beta2) * (grad^2)
# update = m / (h + eps)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_design'))

import torch

class CurvatureAdaptiveMomentumCompiled(torch.optim.Optimizer):
    """
    Auto-generated optimizer from DSL.
    NOTE: This is an eager backend skeleton (no foreach/fused).
    """

    def __init__(self, params, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
        defaults = dict(lr=0.0003, beta1=0.9, beta2=0.999, eps=1e-08, wd=0.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]

                # init states
                if 'm' not in state: state['m'] = torch.zeros_like(p)
                if 'h' not in state: state['h'] = torch.zeros_like(p)

                # bind states
                m = state['m']
                h = state['h']

                # execute IR
                grad = p.grad
                param = p
                lr = group['lr']
                beta1 = group.get('beta1', 0.9)
                beta2 = group.get('beta2', 0.999)
                eps = group.get('eps', 1e-8)
                wd = group.get('wd', 0.0)
                t1 = beta1 * m
                t2 = 1.0
                t3 = t2 - beta1
                t4 = t3 * grad
                t5 = t1 + t4
                m.copy_(t5)
                t6 = beta2 * h
                t7 = 1.0
                t8 = t7 - beta2
                t9 = 2.0
                t10 = (grad) ** (t9)
                t11 = t8 * t10
                t12 = t6 + t11
                h.copy_(t12)
                t13 = h + eps
                t14 = m / (t13)
                if wd != 0.0: param.mul_(1.0 - lr * wd)
                update = t14
                param.add_(update, alpha=-lr)

        return loss



class CurvatureAdaptiveMomentumOptimizer:
    @staticmethod
    def create(model, config):
        learning_rate = config.get('learning_rate', 3e-4)
        weight_decay  = config.get('weight_decay',  0.1)
        beta1         = config.get('beta1',   0.9)
        beta2         = config.get('beta2',   0.999)
        eps           = config.get('eps',     1e-8)

        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        decay_params   = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() <  2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        print(f"[CURVATURE_ADAPTIVE_MOMENTUM] decay params: {len(decay_params)}, nodecay: {len(nodecay_params)}")
        return CurvatureAdaptiveMomentumCompiled(optim_groups, lr=learning_rate, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay)
