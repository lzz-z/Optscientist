"""
Sophia optimizer — Second-Order Clipped Stochastic Optimization.

Paper: "Sophia: A Scalable Stochastic Second-order Optimizer for Language
Model Pre-training" (Liu et al., 2023) https://arxiv.org/abs/2305.14342

Algorithm (from the paper):
    m_t = β₁ m_{t-1} + (1 − β₁) g_t          # gradient EMA
    h_t = β₂ h_{t-1} + (1 − β₂) g_t²          # Hessian diagonal EMA
    θ_t = θ_{t-1} − lr · m̂_t / max(h_t, ρ)   # decoupled update

The key: Hessian is clamped FROM BELOW by ρ (prevents large steps in flat
regions), NOT the gradient/hessian ratio clamped to ±ρ.  The two look
similar but are very different in practice:

  WRONG (sign-SGD in disguise):
      h = h.clamp(min=eps)                 # tiny floor → huge m/h ratio
      update = (m / h).clamp(-ρ, +ρ)      # ratio clipped → max step = lr·ρ
      → effective step ≤ lr × ρ = 1e-3 × 0.04 = 4e-5  (25× smaller than AdamW)

  CORRECT (paper's formulation):
      h = h.clamp(min=ρ)                   # Hessian floor = ρ
      update = m_hat / h                   # no ratio clipping
      → max step ≈ lr × (1−β₁)/ρ ≈ 8.75e-4  (comparable to AdamW's 1e-3)

Additional fix: bias-corrected first moment m̂_t = m_t / (1 − β₁ᵗ) avoids
systematically under-stepping in the early warm-up phase.
"""

import torch


class Sophia(torch.optim.Optimizer):
    """
    Args:
        params      : model parameters or param groups
        lr          : learning rate (default 1e-3)
        betas       : (β₁ for grad EMA, β₂ for Hessian EMA) (default (0.965, 0.99))
        rho         : Hessian lower-bound / clipping floor (default 0.04)
        weight_decay: decoupled weight decay (same as AdamW) (default 1e-1)
        eps         : numerical floor only (not used for clipping) (default 1e-12)
    """

    def __init__(self, params, lr: float = 1e-3, betas=(0.965, 0.99),
                 rho: float = 0.04, weight_decay: float = 1e-1, eps: float = 1e-12):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta[0]: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta[1]: {betas[1]}")
        if not 0.0 < rho:
            raise ValueError(f"Invalid rho: {rho}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, rho=rho, weight_decay=weight_decay, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            rho = group['rho']
            wd = group['weight_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    # Initialize Hessian with first gradient² so the very first
                    # update is already well-conditioned (avoids cold-start).
                    state['hessian'] = grad.pow(2).clone()

                exp_avg = state['exp_avg']
                hessian = state['hessian']
                state['step'] += 1
                t = state['step']

                # Decoupled weight decay (same mechanism as AdamW)
                if wd > 0:
                    p.mul_(1.0 - lr * wd)

                # Update gradient EMA (first moment)
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)

                # Update Hessian diagonal estimate every step.
                # Using gradient² as Hutchinson estimator approximation.
                hessian.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias-corrected first moment (critical in early steps)
                bias_correction1 = 1.0 - beta1 ** t
                m_hat = exp_avg / bias_correction1

                # CORRECT Sophia update: m̂ / max(h, ρ)
                # The Hessian is clamped FROM BELOW by ρ (the paper's "clipping").
                # This ensures the step size is at most lr × |m̂| / ρ, which for
                # typical gradients gives steps comparable to AdamW's lr.
                h = hessian.clamp(min=rho)
                p.add_(m_hat / h, alpha=-lr)

        return loss


class SophiaOptimizer:
    @staticmethod
    def create(model, config):
        learning_rate = config.get('learning_rate', 1e-3)
        weight_decay = config.get('weight_decay', 1e-1)
        beta1 = config.get('beta1', 0.965)
        beta2 = config.get('beta2', 0.99)
        rho = config.get('rho', 0.04)

        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]

        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"[Sophia] decay params: {len(decay_params)} tensors, {num_decay:,} params")
        print(f"[Sophia] no-decay params: {len(nodecay_params)} tensors, {num_nodecay:,} params")
        print(f"[Sophia] lr={learning_rate}, beta1={beta1}, beta2={beta2}, rho={rho}")
        print(f"[Sophia] Using CORRECT h.clamp(min=rho) formula (not ratio clipping)")
        print(f"[Sophia] With bias correction + per-step Hessian update + grad² init")

        return Sophia(
            optim_groups,
            lr=learning_rate,
            betas=(beta1, beta2),
            rho=rho,
            weight_decay=weight_decay,
        )
