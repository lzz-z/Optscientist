"""
SGD 优化器
带动量的随机梯度下降
"""

import torch


class SGDOptimizer:
    @staticmethod
    def create(model, config):
        """
        创建SGD优化器
        
        Args:
            model: GPT模型
            config: 配置字典
                - learning_rate: 学习率
                - weight_decay: 权重衰减
                - momentum: 动量系数（默认0.9）
                - nesterov: 是否使用Nesterov动量（默认True）
        """
        learning_rate = config.get('learning_rate', 1e-2)
        weight_decay = config.get('weight_decay', 1e-4)
        momentum = config.get('momentum', 0.9)
        nesterov = config.get('nesterov', True)
        
        # 获取所有需要梯度的参数
        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        
        # 创建优化器组
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"[SGD] 衰减参数张量数: {len(decay_params)}, 共 {num_decay_params:,} 个参数")
        print(f"[SGD] 非衰减参数张量数: {len(nodecay_params)}, 共 {num_nodecay_params:,} 个参数")
        
        optimizer = torch.optim.SGD(
            optim_groups,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
        
        print(f"[SGD] 学习率: {learning_rate}, 动量: {momentum}, Nesterov: {nesterov}")
        print(f"[SGD] 权重衰减: {weight_decay}")
        
        return optimizer
