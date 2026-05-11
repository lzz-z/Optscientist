"""
测试所有优化器是否能正常导入和创建
"""

import torch
import torch.nn as nn
from optimizers import get_optimizer, OPTIMIZERS

class DummyModel(nn.Module):
    """用于测试的简单模型"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x

def test_optimizer(opt_name):
    """测试单个优化器"""
    print(f"\n{'='*60}")
    print(f"测试优化器: {opt_name.upper()}")
    print(f"{'='*60}")
    
    try:
        # 创建模型
        model = DummyModel()
        
        # 创建优化器配置
        config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-1,
            'beta1': 0.9,
            'beta2': 0.95,
            'momentum': 0.9,
            'device_type': 'cpu',
        }
        
        # 创建优化器
        optimizer = get_optimizer(opt_name, model, config)
        
        # 简单的前向和反向传播
        x = torch.randn(4, 10)
        y = model(x)
        loss = y.sum()
        loss.backward()
        optimizer.step()
        
        print(f"✓ {opt_name} 测试通过!")
        return True
        
    except Exception as e:
        print(f"✗ {opt_name} 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 60)
    print("nanoGPT 优化器模块测试")
    print("=" * 60)
    
    print(f"\n可用的优化器: {list(OPTIMIZERS.keys())}")
    
    results = {}
    for opt_name in OPTIMIZERS.keys():
        results[opt_name] = test_optimizer(opt_name)
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for opt_name, success in results.items():
        status = "✓ 通过" if success else "✗ 失败"
        print(f"  {opt_name:10s}: {status}")
    
    print(f"\n总计: {passed}/{total} 个优化器测试通过")
    
    if passed == total:
        print("\n🎉 所有优化器测试通过！")
        return 0
    else:
        print(f"\n⚠️  {total - passed} 个优化器测试失败")
        return 1

if __name__ == '__main__':
    exit(main())
