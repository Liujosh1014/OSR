import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import torch.optim as optim
import torch.nn as nn


from CROSR import CROSR

if __name__ == "__main__":
    # 1. 定義基本的影像轉換 (轉成 Tensor 並縮放)
    transform = transforms.Compose([
        transforms.Resize((64, 64)), # 配合我們 Encoder 的輸入大小
        transforms.ToTensor(),
    ])
    
    # 2. 下載完整的 CIFAR-10 訓練集
    full_train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    
    # 3. 實作 OSR 切分：找出「已知類別 (0~5)」的索引
    known_classes = [0, 1, 2, 3, 4, 5]
    known_indices = [
        i for i, label in enumerate(full_train_dataset.targets) 
        if label in known_classes
    ]
    
    # 4. 使用 Subset 只取出已知類別來當作真正的訓練集
    train_dataset = Subset(full_train_dataset, known_indices)
    
    # 5. 建立 DataLoader (設定 Batch Size)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    
    print(f"總訓練樣本數: {len(train_dataset)} (僅包含類別 0~5)")
    
    
    # 假設模型輸出 6 個已知類別
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CROSR(num_known_classes=6).to(device)
    
    # 定義兩個 Loss
    criterion_cls = nn.CrossEntropyLoss() # 用於分類
    criterion_recon = nn.MSELoss()        # 用於重建誤差
    
    # 定義優化器
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 重建 Loss 的權重 (論文中需要微調的超參數)
    lambda_weight = 0.1
    
    num_epochs = 20
    
    for epoch in range(num_epochs):
        model.train() # 設定為訓練模式
        running_loss = 0.0
        running_cls_loss = 0.0
        running_recon_loss = 0.0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 1. 梯度歸零
            optimizer.zero_grad()
            
            # 2. 前向傳播 (Forward Pass)：取得分類 Logits 與重建圖片
            logits, recon_x = model(inputs)
            
            # 3. 計算雙重 Loss
            loss_cls = criterion_cls(logits, labels)
            loss_recon = criterion_recon(recon_x, inputs) # 注意：重建是跟原圖 (inputs) 比較
            
            # 4. 總和 Loss
            loss = loss_cls + (lambda_weight * loss_recon)
            
            # 5. 反向傳播與權重更新 (Backward & Optimize)
            loss.backward()
            optimizer.step()
            
            # 紀錄 Loss
            running_loss += loss.item()
            running_cls_loss += loss_cls.item()
            running_recon_loss += loss_recon.item()
            
        # 每個 Epoch 印出一次訓練狀況
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Total Loss: {running_loss/len(train_loader):.4f} | "
              f"Cls Loss: {running_cls_loss/len(train_loader):.4f} | "
              f"Recon Loss: {running_recon_loss/len(train_loader):.4f}")
    
