"""
AdamW 优化器
带权重衰减的Adam优化器，是nanoGPT的默认优化器
"""

import torch
import inspect


class AdamWOptimizer:
    @staticmethod
    def create(model, config):
        """
        创建AdamW优化器
        
        Args:
            model: GPT模型
            config: 配置字典
                - learning_rate: 学习率
                - weight_decay: 权重衰减
                - beta1: Adam beta1参数
                - beta2: Adam beta2参数
                - device_type: 设备类型（'cuda'/'cpu'）
        """
        learning_rate = config.get('learning_rate', 6e-4)
        weight_decay = config.get('weight_decay', 1e-1)
        beta1 = config.get('beta1', 0.9)
        beta2 = config.get('beta2', 0.95)
        device_type = config.get('device_type', 'cuda')
        
        # 获取所有需要梯度的参数
        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        
        # 创建优化器组：2D参数（权重矩阵）使用权重衰减，1D参数（偏置、LayerNorm）不使用
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"[AdamW] 衰减参数张量数: {len(decay_params)}, 共 {num_decay_params:,} 个参数")
        print(f"[AdamW] 非衰减参数张量数: {len(nodecay_params)}, 共 {num_nodecay_params:,} 个参数")
        
        # 如果可用，使用fused版本的AdamW（CUDA加速）
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        
        optimizer = torch.optim.AdamW(
            optim_groups, 
            lr=learning_rate, 
            betas=(beta1, beta2), 
            **extra_args
        )
        print(f"[AdamW] 使用fused版本: {use_fused}")
        
        return optimizer
