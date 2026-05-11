"""
Muon optimizer — Momentum Orthogonalized by Newton-Schulz.

Reference: KellerJordan/modded-nanogpt (2024)
https://github.com/KellerJordan/modded-nanogpt

Core idea:
  1. Maintain Nesterov momentum buffer for each parameter.
  2. For 2D weight matrices, orthogonalize the buffer via Newton-Schulz
     iterations so each update is an orthogonal (or near-orthogonal) matrix
     with operator norm ≈ 1.
  3. For 1D params (biases, LayerNorm scales), use plain SGD with momentum.

Why orthogonalization helps:
  Standard gradient descent step sizes depend on the Hessian spectrum. Making
  the update orthogonal gives every weight matrix the same effective "step
  distance" in parameter space, similar to a per-layer Newton step that
  ignores the singular-value distribution.

Scale note:
  After orthogonalization the matrix has singular values ≈ 1 and Frobenius
  norm ≈ sqrt(min(rows, cols)). Setting lr ≈ 0.02 (vs AdamW's 1e-3) accounts
  for this natural scale; NO additional scale factor is applied. Adding an
  extra sqrt(max(rows, cols)) factor (a common mistake) makes updates O(20×)
  too large and causes divergence.
"""

import torch


def _orthogonalize_ns5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Orthogonalize matrix G via 5th-order Newton-Schulz iteration.

    Converges to the orthogonal polar factor of G (i.e. UV^T from G = USV^T).

    Polynomial: p(σ) = (15/8)σ − (5/4)σ³ + (3/8)σ⁵
    Fixed point: p(1) = 1  (stable); diverges if σ > 1, so we normalize first.

    Derivation of coefficients: minimize max approximation error of
    p(σ) ≈ 1 on [0, 1] subject to p(1) = 1, p'(1) = 0, p''(1) = 0
    → a = 15/8, b = −5/4, c = 3/8.
    """
    assert G.ndim == 2, "Newton-Schulz requires a 2D matrix"

    a, b, c = 15.0 / 8, -5.0 / 4, 3.0 / 8

    X = G.float()
    norm = X.norm()
    if norm < 1e-7:
        return torch.zeros_like(G)
    X = X / norm  # all singular values now in [0, 1]

    # Work on the "short" dimension for efficiency: if rows > cols, transpose.
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T  # shape: (min_dim, max_dim)

    for _ in range(steps):
        A = X @ X.T          # (min_dim, min_dim)  — eigenvalues = σ²
        B = A @ X            # σ³ component
        X = a * X + b * B + c * (A @ B)   # = a·σ − (5/4)σ³ + (3/8)σ⁵

    if transposed:
        X = X.T

    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """
    Muon: SGD with Nesterov momentum + Newton-Schulz orthogonalization for 2D params.

    Hyperparameters:
        lr        : learning rate (default 0.02 — ≫ AdamW's 1e-3 because the
                    orthogonal update has Frobenius norm ≈ sqrt(min(r,c)) ≈ 19
                    for typical transformer weights, so lr × 19 ≈ 0.38 ≈ AdamW's
                    effective per-element step × param count)
        momentum  : SGD momentum coefficient (default 0.95)
        nesterov  : use Nesterov look-ahead (default True)
        ns_steps  : Newton-Schulz iteration count (5 is sufficient for float32)
        weight_decay: L2 penalty applied to gradient before momentum (default 0.0)
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            wd = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue

                g = p.grad.clone()

                # Optional weight decay (adds wd * p to gradient, L2 style)
                if wd != 0:
                    g.add_(p, alpha=wd)

                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)

                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)

                # Nesterov: look one step ahead along the momentum direction
                update = g.add(buf, alpha=momentum) if nesterov else buf.clone()

                if update.ndim == 2:
                    # Orthogonalize: map update to its orthogonal polar factor.
                    # The result has singular values ≈ 1 and Frobenius norm ≈
                    # sqrt(min(rows, cols)). We apply it directly with lr=0.02
                    # — NO extra scale factor (that would make steps 20× too large).
                    orth = _orthogonalize_ns5(update, steps=ns_steps)
                    p.add_(orth, alpha=-lr)
                else:
                    # 1D params (biases, LayerNorm): plain SGD with momentum.
                    # Do not normalize here — the gradient magnitude is already
                    # small for 1D params and normalization would amplify noise.
                    p.add_(update, alpha=-lr)

        return loss


class MuonOptimizer:
    @staticmethod
    def create(model, config):
        learning_rate = config.get('learning_rate', 0.02)
        momentum = config.get('momentum', 0.95)
        weight_decay = config.get('weight_decay', 0.0)

        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]

        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"[Muon] decay params: {len(decay_params)} tensors, {num_decay:,} params")
        print(f"[Muon] no-decay params: {len(nodecay_params)} tensors, {num_nodecay:,} params")
        print(f"[Muon] lr={learning_rate}, momentum={momentum}")
        print(f"[Muon] Newton-Schulz orthogonalization (5 iters), NO scale factor")

        return Muon(optim_groups, lr=learning_rate, momentum=momentum,
                    weight_decay=weight_decay)
