import torch
import torch.nn as nn
import torch.nn.functional as F

class AdvancedVirtualTryonNet(nn.Module):
    def __init__(self, num_keypoints=12, output_points=12, img_size=(192,256)):
        """
        num_keypoints: 输入关键点数量
        output_points: 输出关键点数量
        img_size: 图像输入尺寸 (H,W)
        """
        super().__init__()
        self.output_points = output_points

        # ----------------- 轻量 CNN 图像编码器 -----------------
        # 对衣服和模特图像分别编码
        def make_cnn():
            return nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # H/2
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # H/4
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # H/8
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1,1))  # 输出 [batch,128,1,1]
            )

        self.cloth_cnn = make_cnn()
        self.person_cnn = make_cnn()

        # 图像 CNN 输出特征维度
        self.cnn_feat_dim = 128

        # ----------------- 关键点编码器 -----------------
        self.keypoint_encoder = nn.Sequential(
            nn.Linear(num_keypoints*2, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU()
        )

        # ----------------- Transformer 特征融合 -----------------
        # 输入维度 = 2*CNN特征 + 2*关键点特征
        transformer_input_dim = 2*self.cnn_feat_dim + 2*256
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_input_dim,
            nhead=4,
            dim_feedforward=512,
            dropout=0.2,
            activation='relu',
            batch_first=True
        )
        self.feature_fusion_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # ----------------- 回归头 -----------------
        self.keypoint_regressor = nn.Linear(transformer_input_dim, output_points*2)  # [batch, 24]

    def forward(self, cloth_img, person_img, cloth_points, person_points):
        # ---------------- 图像特征 ----------------
        cloth_feat_img = self.cloth_cnn(cloth_img).view(cloth_img.size(0), -1)  # [batch,128]
        person_feat_img = self.person_cnn(person_img).view(person_img.size(0), -1)  # [batch,128]

        # ---------------- 关键点特征 ----------------
        cloth_points_flat = cloth_points.view(cloth_points.size(0), -1)
        cloth_points_feat = self.keypoint_encoder(cloth_points_flat)

        person_points_flat = person_points.view(person_points.size(0), -1)
        person_points_feat = self.keypoint_encoder(person_points_flat)

        # ---------------- 特征融合 ----------------
        combined_feat = torch.cat([
            cloth_feat_img, person_feat_img,
            cloth_points_feat, person_points_feat
        ], dim=1).unsqueeze(1)  # [batch,1,feature_dim]

        fused_feat = self.feature_fusion_transformer(combined_feat)  # [batch,1,feature_dim]
        fused_feat = fused_feat.squeeze(1)  # [batch,feature_dim]

        # ---------------- 回归关键点 ----------------
        keypoints = self.keypoint_regressor(fused_feat)  # [batch,24]
        keypoints = keypoints.view(keypoints.size(0), self.output_points, 2)  # [batch,12,2]

        return keypoints
