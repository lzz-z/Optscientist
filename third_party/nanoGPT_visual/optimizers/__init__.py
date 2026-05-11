"""
优化器模块
支持多种优化器的统一接口
"""

from .adamw import AdamWOptimizer
from .adam import AdamOptimizer
from .lion import LionOptimizer
from .muon import MuonOptimizer
from .sophia import SophiaOptimizer
from .sgd import SGDOptimizer
from .adaptive_sign_momentum import AdaptiveSignMomentumOptimizer
from .normalized_gradient_preconditioning import NormalizedGradientPreconditioningOptimizer
from .curvature_adaptive_momentum import CurvatureAdaptiveMomentumOptimizer
from .gradient_difference_preconditioning import GradientDifferencePreconditioningOptimizer
from .opt1 import Opt1Optimizer
from .opt2 import Opt2Optimizer
from .opt3 import Opt3Optimizer
from .opt4 import Opt4Optimizer
from .muon_momentum import MuonMomentumOptimizer
from .shampoo_adaptive import ShampooAdaptiveOptimizer
from .sophia_sign import SophiaSignOptimizer
from .hybrid_norm_momentum import HybridNormMomentumOptimizer
from .curvature_sign import CurvatureSignOptimizer
from .matrix_normalized_grad import MatrixNormalizedGradOptimizer
from .opt5 import Opt5Optimizer
from .opt6 import Opt6Optimizer

OPTIMIZERS = {
    'opt6': Opt6Optimizer,
    'opt5': Opt5Optimizer,
    'matrix_normalized_grad': MatrixNormalizedGradOptimizer,
    'curvature_sign': CurvatureSignOptimizer,
    'hybrid_norm_momentum': HybridNormMomentumOptimizer,
    'sophia_sign': SophiaSignOptimizer,
    'shampoo_adaptive': ShampooAdaptiveOptimizer,
    'muon_momentum': MuonMomentumOptimizer,
    'opt4': Opt4Optimizer,
    'opt3': Opt3Optimizer,
    'opt2': Opt2Optimizer,
    'opt1': Opt1Optimizer,
    'gradient_difference_preconditioning': GradientDifferencePreconditioningOptimizer,
    'curvature_adaptive_momentum': CurvatureAdaptiveMomentumOptimizer,
    'normalized_gradient_preconditioning': NormalizedGradientPreconditioningOptimizer,
    'adaptive_sign_momentum': AdaptiveSignMomentumOptimizer,
    'adamw': AdamWOptimizer,
    'adam': AdamOptimizer,
    'lion': LionOptimizer,
    'muon': MuonOptimizer,
    'sophia': SophiaOptimizer,
    'sgd': SGDOptimizer,
}

def get_optimizer(optimizer_name, model, config):
    """
    获取指定的优化器
    
    Args:
        optimizer_name: 优化器名称 (adamw/adam/lion/muon/sophia/sgd)
        model: PyTorch模型
        config: 配置字典，包含学习率、权重衰减等参数
    
    Returns:
        优化器实例
    """
    if optimizer_name not in OPTIMIZERS:
        raise ValueError(f"未知的优化器: {optimizer_name}. 可用的优化器: {list(OPTIMIZERS.keys())}")
    
    optimizer_class = OPTIMIZERS[optimizer_name]
    return optimizer_class.create(model, config)
