import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from src.model import AdvancedVirtualTryonNet  # 新模型
from src.dataset import create_data_loaders

def complex_loss(pred_points, label_diff, person_points, alpha=1.0, beta=0.1):
    """
    pred_points: 模型预测的4维坐标 [B,4] -> [x0,y0,x11,y11]
    label_diff: 真实差值 [B,4] -> [x0,y0,x11,y11]
    person_points: 原始模特关键点 [B,12,2]
    alpha, beta: 权重超参数
    """
    device = pred_points.device
    label_diff = label_diff.to(device)
    person_points = person_points.to(device)

    # ---------------- MSE loss ----------------
    mse_loss = nn.MSELoss()(pred_points, label_diff)

    # ---------------- 距离 loss ----------------
    # 计算模特0和11点的欧氏距离
    true_dist = torch.norm(person_points[:,0,:] - person_points[:,-1,:], dim=1)  # [B]

    # 预测的0和11点坐标
    pred_p0 = pred_points[:,0:2]   # [B,2]
    pred_p11 = pred_points[:,2:4]  # [B,2]

    pred_dist = torch.norm(pred_p0 - pred_p11, dim=1)  # [B]

    # print("pred:", pred_dist.shape)
    # print("true:",true_dist.shape)
    dist_loss = nn.MSELoss()(pred_dist, true_dist)

    # ---------------- 综合损失 ----------------
    total_loss = alpha * mse_loss + beta * dist_loss

    return total_loss, mse_loss, dist_loss



def train(config):
    # 创建检查点目录
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_data_loaders(config)

    # 初始化模型
    model = AdvancedVirtualTryonNet(num_keypoints=config.NUM_KEYPOINTS, output_points=config.OUTPUT_POINTS_1).to(config.DEVICE)

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )

    best_val_loss = float('inf')
    print("开始训练...")

    for epoch in range(config.EPOCHS):
        # --------- 训练阶段 ---------
        model.train()
        train_loss = 0

        with tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}") as pbar:
            for cloth_img, person_img, cloth_points, person_points, pair_points in pbar:
                cloth_img = cloth_img.to(config.DEVICE)
                person_img = person_img.to(config.DEVICE)
                cloth_points = cloth_points.to(config.DEVICE)
                person_points = person_points.to(config.DEVICE)
                pair_points = pair_points.to(config.DEVICE)
                optimizer.zero_grad()
                pred_points = model(cloth_img, person_img, cloth_points, person_points).view(pair_points.size(0), -1)
                pair_points = pair_points.view(pair_points.size(0), -1).to(config.DEVICE)

                loss = criterion(pred_points, pair_points)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix({
                    'loss': loss .item(),
                })

            avg_train_loss = train_loss / len(train_loader)

        # --------- 验证阶段 ---------
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for cloth_img, person_img, cloth_points, person_points, pair_points in val_loader:
                cloth_img = cloth_img.to(config.DEVICE)
                person_img = person_img.to(config.DEVICE)
                cloth_points = cloth_points.to(config.DEVICE)
                person_points = person_points.to(config.DEVICE)
                pair_points = pair_points.to(config.DEVICE)
                pred_points = model(cloth_img, person_img, cloth_points, person_points).view(pair_points.size(0), -1)
                pair_points = pair_points.view(pair_points.size(0), -1).to(config.DEVICE)

                loss= criterion(pred_points, pair_points)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1}/{config.EPOCHS}, "
              f"Train Loss: {avg_train_loss:.4f}, "
              f"Val Loss: {avg_val_loss:.4f}")

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss
            }, config.BEST_MODEL_PATH)
            print(f"模型已保存 - 当前最佳验证损失: {best_val_loss:.4f}")

    # 测试阶段
    evaluate_model(config, test_loader, model)


def evaluate_model(config, test_loader, model=None):
    """在测试集上评估模型性能"""
    if model is None:
        model = AdvancedVirtualTryonNet(num_keypoints=config.NUM_KEYPOINTS, output_points=config.OUTPUT_POINTS_1).to(config.DEVICE)
        checkpoint = torch.load(config.BEST_MODEL_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    criterion = nn.MSELoss()
    test_loss = 0


    with torch.no_grad():
        for cloth_img, person_img, cloth_points, person_points, pair_points in test_loader:
            cloth_img = cloth_img.to(config.DEVICE)
            person_img = person_img.to(config.DEVICE)
            cloth_points = cloth_points.to(config.DEVICE)
            person_points = person_points.to(config.DEVICE)
            pair_points = pair_points.to(config.DEVICE)
            pred_points = model(cloth_img, person_img, cloth_points, person_points).view(pair_points.size(0), -1)
            pair_points = pair_points.view(pair_points.size(0), -1).to(config.DEVICE)

            total_loss= criterion(pred_points,pair_points)
            test_loss += total_loss.item()

    avg_test_loss = test_loss / len(test_loader)

    print(f"\n测试结果:")
    print(f"测试损失: {avg_test_loss:.4f}")
