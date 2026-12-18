import torch
import torchvision
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0) #固定随机种子，可复现
tf=transforms.ToTensor() #将原始图片格式转化为张量
print(torch.__version__, torchvision.__version__)
mnist_train=datasets.MNIST(root='./data',train=True,download=True,transform=tf) #训练集
mnist_test=datasets.MNIST(root='./data',train=False,download=True,transform=tf) #测试集
img,label=mnist_train[0]
print("单样本",img.shape,label,img.min().item(),img.max().item()) #查看单样本参数
print(len(mnist_train))
dl=DataLoader(mnist_train,batch_size=64,shuffle=True,num_workers=0) #按批次取数据，每批次数量，打乱
test_dl=DataLoader(mnist_test,batch_size=64,shuffle=False,num_workers=0)
x,y=next(iter(dl))
print("一批",x.shape,y.shape,"批数",len(dl)) #x为64张单通道28*28的图，y为64个标签
class Model(nn.Module):
    def __init__(self): #自身所包含层
        super().__init__() #父类初始化
        self.fc1=nn.Linear(28*28,512) #建立全连接
        self.fc2=nn.Linear(512,256)
        self.fc3=nn.Linear(256,10)
        self.drop=nn.Dropout(0.2) #隐藏20% 防止过拟合
    def forward(self,x):
        x=torch.flatten(x,1) #一维展开
        x=self.drop(F.relu(self.fc1(x)))
        x=self.drop(F.relu(self.fc2(x)))
        return self.fc3(x)
model=Model() #模型
criterion=nn.CrossEntropyLoss() #交叉熵损失函数
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3) #优化器
for epoch in range(20):
    model.train()
    for images, labels in dl:
        outputs=model(images)
        loss=criterion(outputs, labels)
        optimizer.zero_grad()  # 消除已有梯度
        loss.backward()  # 反向传播
        optimizer.step()
model.eval() #切换至评估模式
correct=0
total=len(mnist_test)
with torch.no_grad():
    for images,labels in test_dl:
        outputs=model(images)
        preds=outputs.argmax(dim=1)
        correct+=(preds==labels).sum().item()
accu=correct/total
print("Accuracy:",accu)





