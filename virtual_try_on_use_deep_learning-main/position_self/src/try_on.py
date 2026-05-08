import json
import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from src.model import ClothKeyPointNet

# 读取 JSON 文件
with open(r".\\data_old\\annotations\\point.json", 'r') as f:
    annotations = json.load(f)

# 获取 raw_point 和 processed_point
raw_points = np.array(annotations['raw_point'], dtype=np.float32)
processed_points = np.array(annotations['processed_point'], dtype=np.float32)

# 假设衣服图像和人物图像的文件名为 001_c.jpg 和 001_h.jpg
cloth_image = Image.open('001_c.jpg').convert('RGB')  # 衣服图像
person_image = Image.open('001_h.jpg').convert('RGB')  # 人物图像

# 图片预处理
transform = T.Compose([
    T.Resize((224, 224)),  # 调整为模型所需输入大小
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 将图片转换为Tensor
cloth_tensor = transform(cloth_image).unsqueeze(0)  # Batch维度
person_tensor = transform(person_image).unsqueeze(0)

# 加载训练好的模型
model = ClothKeyPointNet(num_keypoints=8)
checkpoint_path = "C:/Users/ZSXPC/Desktop/position/checkpoints/try_on_model.pth"  # 模型权重路径
checkpoint = torch.load(checkpoint_path, map_location='cpu')  # 加载模型
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 使用模型预测关键点
with torch.no_grad():
    predicted_keypoints = model(cloth_tensor, person_tensor)  # [batch, num_keypoints, 2]

# 获取预测的关键点
predicted_keypoints = predicted_keypoints.squeeze(0).cpu().numpy()
print("Predicted keypoints:", predicted_keypoints)

# 获取衣服图像的宽高
cloth_w, cloth_h = cloth_image.size

# 选择使用的关键点（假设使用 4 个点进行透视变换）
src_pts = np.array([
    [0, 0], [cloth_w-1, 0], [cloth_w-1, cloth_h-1], [0, cloth_h-1]  # 衣服四个角
], dtype=np.float32)

# 将预测的关键点映射为目标点（假设前4个点对应衣服位置）
dst_pts = processed_points[:4]  # 取 processed_point 中的前4个点

# 计算透视变换矩阵
matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

# 对衣服图像进行透视变换
cloth_image = np.array(cloth_image)  # 转为 NumPy 数组
transformed_cloth = cv2.warpPerspective(cloth_image, matrix, (person_image.width, person_image.height))

# 将变形后的衣服图像与人物图像进行融合
final_image = person_image.copy()
final_image.paste(Image.fromarray(transformed_cloth), (0, 0), mask=Image.fromarray(transformed_cloth))

# 显示结果
final_image.show()
