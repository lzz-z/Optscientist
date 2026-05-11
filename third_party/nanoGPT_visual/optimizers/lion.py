"""
Lion 优化器
Google提出的Lion (EvoLved Sign Momentum) 优化器
论文: https://arxiv.org/abs/2302.06675
特点：内存效率高，只需要momentum而不需要二阶矩估计
"""

import torch


class Lion(torch.optim.Optimizer):
    """
    Lion优化器的PyTorch实现
    
    Args:
        params: 可迭代的参数或定义参数组的字典
        lr: 学习率 (默认: 1e-4)
        betas: 用于计算momentum的系数 (默认: (0.9, 0.99))
        weight_decay: 权重衰减系数 (默认: 0.0)
    """
    
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
            
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """执行单步优化"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                # 执行权重衰减
                if group['weight_decay'] > 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])

                grad = p.grad
                state = self.state[p]
                
                # 状态初始化
                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']

                # 更新步骤
                # 计算更新方向：使用梯度和momentum的插值的符号
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group['lr'])
                
                # 更新momentum
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


class LionOptimizer:
    @staticmethod
    def create(model, config):
        """
        创建Lion优化器
        
        Args:
            model: GPT模型
            config: 配置字典
                - learning_rate: 学习率（Lion通常需要比Adam小3-10倍）
                - weight_decay: 权重衰减（Lion通常需要比AdamW大3-10倍）
                - beta1: Lion beta1参数（默认0.9）
                - beta2: Lion beta2参数（默认0.99）
        """
        # Lion推荐的学习率比AdamW小3-10倍
        learning_rate = config.get('learning_rate', 1e-4)
        # Lion推荐的权重衰减比AdamW大3-10倍
        weight_decay = config.get('weight_decay', 1.0)
        beta1 = config.get('beta1', 0.9)
        beta2 = config.get('beta2', 0.99)
        
        # 获取所有需要梯度的参数
        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        
        # 创建优化器组：2D参数使用权重衰减，1D参数不使用
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"[Lion] 衰减参数张量数: {len(decay_params)}, 共 {num_decay_params:,} 个参数")
        print(f"[Lion] 非衰减参数张量数: {len(nodecay_params)}, 共 {num_nodecay_params:,} 个参数")
        
        optimizer = Lion(
            optim_groups,
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=weight_decay
        )
        
        print(f"[Lion] 学习率: {learning_rate}, Beta1: {beta1}, Beta2: {beta2}, 权重衰减: {weight_decay}")
        print(f"[Lion] 注意：Lion的内存占用约为AdamW的一半")
        
        return optimizer
