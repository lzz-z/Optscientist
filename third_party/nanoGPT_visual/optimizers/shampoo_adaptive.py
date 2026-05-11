"""
shampoo_adaptive 优化器 (DSL 自动生成)
设计直觉: Combines Shampoo preconditioning with momentum for block-wise adaptive scaling and improved convergence.

DSL 程序:
# meta kind = Mat2D
# state M = beta1 * M + (1 - beta1) * grad
# state_mat L = beta2 * L + (1 - beta2) * (grad @ T(grad))
# state_rmat R = beta2 * R + (1 - beta2) * (T(grad) @ grad)
# update = block_inv_sqrt(L) @ M @ block_inv_sqrt(R)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'auto_design'))

import torch

class ShampooAdaptiveOptimizer(torch.optim.Optimizer):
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
                if 'M' not in state: state['M'] = torch.zeros_like(p)
                if 'L' not in state: state['L'] = torch.eye(p.shape[0], device=p.device, dtype=p.dtype) * 1e-4
                if 'R' not in state: state['R'] = torch.eye(p.shape[-1], device=p.device, dtype=p.dtype) * 1e-4
                if 'step' not in state: state['step'] = 0

                # bind states
                M = state['M']
                L = state['L']
                R = state['R']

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
                t1 = beta1 * M
                t2 = 1.0
                t3 = t2 - beta1
                t4 = t3 * grad
                t5 = t1 + t4
                M.copy_(t5)
                t6 = beta2 * L
                t7 = 1.0
                t8 = t7 - beta2
                t9 = grad.T
                t10 = grad @ t9
                t11 = t8 * t10
                t12 = t6 + t11
                L.copy_(t12)
                t13 = beta2 * R
                t14 = 1.0
                t15 = t14 - beta2
                t16 = grad.T
                t17 = t16 @ grad
                t18 = t15 * t17
                t19 = t13 + t18
                R.copy_(t19)
                # bias correction for EMA states
                M_bc = M / (1.0 - beta1 ** step_t)
                L_bc = L / (1.0 - beta2 ** step_t)
                R_bc = R / (1.0 - beta2 ** step_t)
                M = M_bc
                L = L_bc
                R = R_bc
                t20 = self.__class__._block_inv_sqrt(L)
                t21 = t20 @ M
                t22 = self.__class__._block_inv_sqrt(R)
                t23 = t21 @ t22
                if wd != 0.0: param.mul_(1.0 - lr * wd)
                update = t23
                update = update.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                _rms = update.pow(2).mean().sqrt()
                if _rms > 1.0: update = update / (_rms + 1e-6)
                param.add_(update, alpha=-lr)

        return loss



class ShampooAdaptiveOptimizer:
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
        print(f"[SHAMPOO_ADAPTIVE] decay params: {len(decay_params)}, nodecay: {len(nodecay_params)}")
        return ShampooAdaptiveCompiled(optim_groups, lr=learning_rate, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay)
