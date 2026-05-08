import os
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import json

class VirtualTryonDataset(Dataset):
    def __init__(self, config, annotations, transform=None):
        self.config = config
        self.transform = transform
        self.annotations = annotations

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]

        # 文件名
        pair_name = ann['pair']  # 例如 '01_c_07_h'
        cloth_file = f"{pair_name.split('_')[0]}_c.jpg"
        human_file = f"{pair_name.split('_')[2]}_h.jpg"

        cloth_path = os.path.join(self.config.RAW_CLOTH_DIR, cloth_file)
        person_path = os.path.join(self.config.RAW_HUMAN_DIR, human_file)

        # 加载图像
        cloth_img = cv2.imread(cloth_path)
        person_img = cv2.imread(person_path)

        # 图像加载失败处理
        if cloth_img is None or person_img is None:
            print(f"Error loading {cloth_path} or {person_path}")
            cloth_img = np.zeros((192, 256, 3), dtype=np.uint8)
            person_img = np.zeros((192, 256, 3), dtype=np.uint8)

        # 统一大小
        cloth_img = cv2.resize(cloth_img, self.config.INPUT_SIZE)
        person_img = cv2.resize(person_img, self.config.INPUT_SIZE)

        # 转 RGB
        cloth_img = cv2.cvtColor(cloth_img, cv2.COLOR_BGR2RGB)
        person_img = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)

        # 获取关键点
        cloth_points = np.array(ann['cloth_points'], dtype=np.float32)  # [12,2]
        human_points = np.array(ann['human_points'], dtype=np.float32)  # [12,2]
        pair_points = np.array(ann['pair_points'], dtype=np.float32)    # [12,2]

        # 归一化到 [0,1]
        h, w = self.config.INPUT_SIZE
        for pts in [cloth_points, human_points, pair_points]:
            pts[:, 0] /= w
            pts[:, 1] /= h

        # 转 tensor
        cloth_img = torch.from_numpy(cloth_img.transpose(2, 0, 1)).float() / 255.0
        person_img = torch.from_numpy(person_img.transpose(2, 0, 1)).float() / 255.0
        cloth_points = torch.tensor(cloth_points, dtype=torch.float32)   # [12,2]
        human_points = torch.tensor(human_points, dtype=torch.float32)   # [12,2]
        pair_points = torch.tensor(pair_points, dtype=torch.float32)     # [12,2] 作为标签

        return cloth_img, person_img, cloth_points, human_points, pair_points


def create_data_loaders(config):
    """创建训练、验证和测试数据加载器"""
    with open(config.ANNOTATION_FILE, 'r') as f:
        annotations = json.load(f)

    n_samples = len(annotations)
    print(f"Sample:{len(annotations)}")
    n_train = int(n_samples * config.TRAIN_RATIO)
    n_val = int(n_samples * config.VAL_RATIO)
    n_test = n_samples - n_train - n_val

    # 划分数据集
    train_data, temp_data = train_test_split(
        annotations,
        test_size=(n_val + n_test) / n_samples,
        random_state=42
    )
    val_data, test_data = train_test_split(
        temp_data,
        test_size=n_test / (n_val + n_test),
        random_state=42
    )

    # 创建 Dataset
    train_dataset = VirtualTryonDataset(config, train_data)
    val_dataset = VirtualTryonDataset(config, val_data)
    test_dataset = VirtualTryonDataset(config, test_data)

    # 创建 DataLoader
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )

    print(f"数据集划分完成 - 训练: {len(train_dataset)}, 验证: {len(val_dataset)}, 测试: {len(test_dataset)}")
    return train_loader, val_loader, test_loader
