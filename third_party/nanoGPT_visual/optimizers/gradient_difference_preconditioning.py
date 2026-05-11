"""
gradient_difference_preconditioning 优化器 (DSL 自动生成)
设计直觉: Leverages gradient differences with preconditioning to enhance optimization dynamics and reduce oscillations.

DSL 程序:
# state g_prev = g_prev
# state diff = grad - g_prev
# state v = beta2 * v + (1 - beta2) * diff^2
# update = diff / (sqrt(v) + eps)
# g_prev = grad
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_design'))

import torch

class GradientDifferencePreconditioningCompiled(torch.optim.Optimizer):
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
                if 'g_prev' not in state: state['g_prev'] = torch.zeros_like(p)
                if 'diff' not in state: state['diff'] = torch.zeros_like(p)
                if 'v' not in state: state['v'] = torch.zeros_like(p)
                if 'g_prev' not in state: state['g_prev'] = torch.zeros_like(p)

                # bind states
                g_prev = state['g_prev']
                diff = state['diff']
                v = state['v']
                g_prev = state['g_prev']

                # execute IR
                grad = p.grad
                param = p
                lr = group['lr']
                beta1 = group.get('beta1', 0.9)
                beta2 = group.get('beta2', 0.999)
                eps = group.get('eps', 1e-8)
                wd = group.get('wd', 0.0)
                g_prev.copy_(g_prev)
                t1 = grad - g_prev
                diff.copy_(t1)
                t2 = beta2 * v
                t3 = 1.0
                t4 = t3 - beta2
                t5 = 2.0
                t6 = (diff) ** (t5)
                t7 = t4 * t6
                t8 = t2 + t7
                v.copy_(t8)
                g_prev.copy_(grad)
                t9 = (v).sqrt()
                t10 = t9 + eps
                t11 = diff / (t10)
                if wd != 0.0: param.mul_(1.0 - lr * wd)
                update = t11
                param.add_(update, alpha=-lr)

        return loss



class GradientDifferencePreconditioningOptimizer:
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
        print(f"[GRADIENT_DIFFERENCE_PRECONDITIONING] decay params: {len(decay_params)}, nodecay: {len(nodecay_params)}")
        return GradientDifferencePreconditioningCompiled(optim_groups, lr=learning_rate, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay)
