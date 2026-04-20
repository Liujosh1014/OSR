import torch
import torch.nn as nn

from decoder import Decoder
from encoder import Encoder

# 這裡假設你已經定義好了剛剛的 CROSREncoder
# class CROSREncoder(nn.Module): ...

class CROSR(nn.Module):
    def __init__(self, num_known_classes, latent_dim=256):
        super(CROSR, self).__init__()
        
        # 1. 載入你剛寫好的 Encoder
        self.encoder = Encoder(latent_dim=latent_dim)
        
        # ==========================================
        # 接下來是你現在要加上的部分：
        # ==========================================
        
        # 2. 分類器 (Classifier)
        # 輸入維度是 latent_dim，輸出維度是你的已知類別數量
        self.classifier = nn.Linear(latent_dim, num_known_classes)
        
        # 3. 瓶頸層 (Bottlenecks)
        # 使用 1x1 卷積 (kernel_size=1) 來做通道降維
        compress_dim = 32  # 限制畫家的「顏料數量」，數值可調
        
        self.bottleneck1 = nn.Conv2d(64, compress_dim, kernel_size=1)
        self.bottleneck2 = nn.Conv2d(128, compress_dim, kernel_size=1)
        self.bottleneck3 = nn.Conv2d(256, compress_dim, kernel_size=1)
        self.bottleneck4 = nn.Conv2d(512, compress_dim, kernel_size=1)
        
        # 4. 解碼器 (Decoder) -> 這是下一步的大魔王，先預留位置
        self.decoder = Decoder(compress_dim=compress_dim)

    def forward(self, x):
        # 讓圖片通過 Encoder，拿到多層特徵與最終特徵 z
        features, z = self.encoder(x)
        f1, f2, f3, f4 = features
        
        # --- 任務一：分類 ---
        logits = self.classifier(z)
        
        # --- 任務二：為重建做準備 (經過瓶頸層) ---
        c1 = self.bottleneck1(f1)  # (Batch, 32, 32, 32)
        c2 = self.bottleneck2(f2)  # (Batch, 32, 16, 16)
        c3 = self.bottleneck3(f3)  # (Batch, 32, 8, 8)
        c4 = self.bottleneck4(f4)  # (Batch, 32, 4, 4)
        
        compact_features = [c1, c2, c3, c4]
        
        # --- 任務三：重建 ---
        recon_x = self.decoder(compact_features)
        
        # 目前我們先回傳 logits 和 compact_features
        return logits, recon_x