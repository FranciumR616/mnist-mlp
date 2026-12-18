# MNIST 手写数字分类（MLP）

**动机**：用多层感知机完成 MNIST 分类，把 PyTorch 的张量、autograd、Dataset/DataLoader、nn.Module 和训练循环串起来。

**方法**：28×28 图像展平为 784 维，784 → 512 → 256 → 10 全连接网络；ReLU，隐藏层后加 Dropout(0.2)；交叉熵损失 + Adam；固定随机种子（seed=0）。

**结果**：测试集准确率 **98.32%**（lr=1e-3，batch_size=64，epoch=20，dropout=0.2，seed=0）。

## 运行

```bash
pip install -r requirements.txt
python train.py
```
