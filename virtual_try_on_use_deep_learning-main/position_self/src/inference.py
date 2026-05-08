import os
import torch
import cv2
import numpy as np
from .model import AdvancedVirtualTryonNet

def predict_keypoints(config, cloth_img, person_img, cloth_points, human_points, model_path):
    device = config.DEVICE

    # resize & RGB -> 训练时一致
    cloth_img_resized = cv2.resize(cloth_img, config.INPUT_SIZE)
    person_img_resized = cv2.resize(person_img, config.INPUT_SIZE)
    cloth_img_rgb = cv2.cvtColor(cloth_img_resized, cv2.COLOR_BGR2RGB)
    person_img_rgb = cv2.cvtColor(person_img_resized, cv2.COLOR_BGR2RGB)

    # tensor & 归一化到 [0,1]
    cloth_tensor = torch.from_numpy(cloth_img_rgb.transpose(2,0,1)).float().unsqueeze(0)/255.0
    person_tensor = torch.from_numpy(person_img_rgb.transpose(2,0,1)).float().unsqueeze(0)/255.0

    cloth_tensor = cloth_tensor.to(device)
    person_tensor = person_tensor.to(device)

    # 关键点归一化到 [0,1] （如果训练时是归一化的）
    cloth_points = np.array(cloth_points, dtype=np.float32)
    human_points = np.array(human_points, dtype=np.float32)

    h, w = config.INPUT_SIZE
    cloth_points_norm = cloth_points.copy()
    cloth_points_norm[:,0] /= w
    cloth_points_norm[:,1] /= h
    human_points_norm = human_points.copy()
    human_points_norm[:,0] /= w
    human_points_norm[:,1] /= h

    cloth_points_tensor = torch.tensor(cloth_points_norm, dtype=torch.float32).unsqueeze(0).to(device)
    human_points_tensor = torch.tensor(human_points_norm, dtype=torch.float32).unsqueeze(0).to(device)

    # 加载模型
    model = AdvancedVirtualTryonNet(num_keypoints=len(cloth_points), output_points=12).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        pred_keypoints = model(cloth_tensor, person_tensor, cloth_points_tensor, human_points_tensor)

    pred_keypoints = pred_keypoints[0].cpu().numpy().reshape(-1,2)

    # 反归一化到原始图像尺寸
    pred_keypoints[:,0] *= w
    pred_keypoints[:,1] *= h

    print("预测关键点坐标:")
    for i, (x,y) in enumerate(pred_keypoints):
        print(f"Point {i}: x={x:.2f}, y={y:.2f}")

    return pred_keypoints



def show_and_save_results(config, cloth_img, persona_img, pred_keypoints, sample_json):
    """
    可视化 12 个关键点预测结果，并保存对比图。
    输入:
        cloth_img: 衣服图像 (H,W,3)
        persona_img: 模特图像 (H,W,3)
        pred_keypoints: 模型预测的关键点 [12,2] 或展平 [24,]
        sample_json: 对应的 JSON 注释，包括 cloth_points, human_points, pair_points
    """
    # ------------------ 原始关键点 ------------------
    human_points = np.array(sample_json['human_points'], dtype=np.float32)   # [12,2]
    cloth_points = np.array(sample_json['cloth_points'], dtype=np.float32)   # [12,2]
    pair_points = np.array(sample_json['pair_points'], dtype=np.float32)     # [12,2]

    # ------------------ 预测关键点 ------------------
    pred_points = np.array(pred_keypoints, dtype=np.float32)
    if pred_points.ndim == 1:  # 展平 [24,] -> [12,2]
        pred_points = pred_points.reshape(-1, 2)

    # ------------------ 可视化函数 ------------------
    def draw_points(img, points, color, label_prefix):
        img_vis = img.copy()
        for idx, pt in enumerate(points):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(img_vis, (x, y), 4, color, -1)
            cv2.putText(img_vis, f"{label_prefix}{idx}", (x+2, y-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        return img_vis

    cloth_img_vis = draw_points(cloth_img, cloth_points, (0,0,255), "C")
    human_img_vis = draw_points(persona_img, human_points, (255,0,0), "H")
    pair_img_vis = draw_points(persona_img, pair_points, (0,255,0), "P")
    pred_img_vis = draw_points(persona_img, pred_points, (0,255,255), "Pred")

    # ------------------ 拼接图像 ------------------
    min_h = min(cloth_img_vis.shape[0], human_img_vis.shape[0])
    min_w = min(cloth_img_vis.shape[1], human_img_vis.shape[1])
    cloth_crop = cloth_img_vis[:min_h, :min_w]
    human_crop = human_img_vis[:min_h, :min_w]
    pair_crop = pair_img_vis[:min_h, :min_w]
    pred_crop = pred_img_vis[:min_h, :min_w]

    combined_img = np.hstack((cloth_crop, human_crop, pair_crop, pred_crop))

    # ------------------ 显示 & 保存 ------------------
    window_name = f"Results: {sample_json['pair']}"
    cv2.imshow(window_name, combined_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    output_dir = os.path.join(config.DATA_DIR, 'results')
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{sample_json['pair']}_result.jpg")
    cv2.imwrite(save_path, combined_img)
    print(f"✅ 结果已保存: {save_path}")
