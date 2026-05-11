"""
curvature_sign 优化器 (DSL 自动生成)
设计直觉: Uses sign direction with curvature-aware clipping to stabilize training with second-order information.

DSL 程序:
# meta kind = Any
# state m = beta1 * m + (1 - beta1) * grad
# state h = beta2 * h + (1 - beta2) * square(grad)
# update = sign(m) / (clip(h, gamma) + eps)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_design'))

import torch

class CurvatureSignOptimizer(torch.optim.Optimizer):
    """
    Auto-generated optimizer from DSL.
    NOTE: This is an eager backend (no foreach/fused).
    Supports: Adam/Lion/Muon/Shampoo/Sophia families.
    """

    def __init__(self, params, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0,
                 gamma=0.01, ns_steps=5):
        defaults = dict(lr=0.0003, beta1=0.9, beta2=0.999, eps=1e-08, wd=0.0, gamma=gamma, ns_steps=ns_steps)
        super().__init__(params, defaults)

    # ── Muon helpers (Newton-Schulz orthogonalization) ─────────────────────────
    @staticmethod
    def _newton_schulz5(G, steps=5):
        """Quintic Newton-Schulz iteration that maps G → nearest orthogonal matrix."""
        assert G.ndim == 2, f"polar() requires 2-D tensor, got shape {G.shape}"
        a, b, c = (3.4445, -4.7750,  2.0315)
        X = G.to(torch.float32)
        nrm = X.norm()
        if nrm < 1e-7:
            return G
        X = X / nrm
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(G.dtype)

    # ── Shampoo helpers (approximate matrix inverse square root) ───────────────
    @staticmethod
    def _block_inv_sqrt(A, steps=8, eps=1e-6):
        """
        Approximate A^{-1/2} via coupled Denman-Beavers iterations.
        A should be a symmetric positive (semi-)definite matrix.
        """
        assert A.ndim == 2 and A.shape[0] == A.shape[1], \
            f"block_inv_sqrt requires square matrix, got {A.shape}"
        n = A.shape[0]
        dtype = A.dtype
        A = A.to(torch.float32)
        # Normalize to improve conditioning
        nrm = A.norm() + eps
        Y = A / nrm
        Z = torch.eye(n, device=A.device, dtype=torch.float32)
        eye = torch.eye(n, device=A.device, dtype=torch.float32)
        for _ in range(steps):
            T = 0.5 * (3.0 * eye - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        # Z ≈ (A/nrm)^{-1/2} → A^{-1/2} = Z / sqrt(nrm)
        return (Z / (nrm ** 0.5 + eps)).to(dtype)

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
                if 'step' not in state: state['step'] = 0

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
                gamma = group.get('gamma', 0.01)
                ns_steps = int(group.get('ns_steps', 5))
                state['step'] += 1
                step_t = state['step']
                t1 = beta1 * m
                t2 = 1.0
                t3 = t2 - beta1
                t4 = t3 * grad
                t5 = t1 + t4
                m.copy_(t5)
                t6 = beta2 * h
                t7 = 1.0
                t8 = t7 - beta2
                t9 = grad * grad
                t10 = t8 * t9
                t11 = t6 + t10
                h.copy_(t11)
                # bias correction for EMA states
                m_bc = m / (1.0 - beta1 ** step_t)
                h_bc = h / (1.0 - beta2 ** step_t)
                m = m_bc
                h = h_bc
                t12 = (m).sign()
                t13 = h.clamp(-abs(gamma), abs(gamma))
                t14 = t13 + eps
                t15 = t12 / (t14)
                if wd != 0.0: param.mul_(1.0 - lr * wd)
                update = t15
                update = update.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                _rms = update.pow(2).mean().sqrt()
                if _rms > 1.0: update = update / (_rms + 1e-6)
                param.add_(update, alpha=-lr)

        return loss



class CurvatureSignOptimizer:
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
        print(f"[CURVATURE_SIGN] decay params: {len(decay_params)}, nodecay: {len(nodecay_params)}")
        return CurvatureSignCompiled(optim_groups, lr=learning_rate, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay)
