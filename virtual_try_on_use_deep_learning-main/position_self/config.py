import os
import torch


class Config:
    # 数据相关配置
    DATA_DIR = r'data'
    RAW_CLOTH_DIR = os.path.join(DATA_DIR, 'raw_images', 'clothes')
    RAW_HUMAN_DIR = os.path.join(DATA_DIR, 'raw_images', 'humans')
    ANNOTATION_FILE = os.path.join(DATA_DIR, 'final_combined_pairs.json')

    # 数据集划分比例
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1

    # 模型相关配置
    NUM_KEYPOINTS = 12  # 你之前提到每个衣服/人体有12个点
    OUTPUT_POINTS_1 = 12
    INPUT_SIZE = (192, 256)

    # 训练相关配置
    BATCH_SIZE = 36
    LEARNING_RATE = 1e-4
    EPOCHS = 50

    # 保存模型配置
    CHECKPOINT_DIR = os.path.join(DATA_DIR, 'checkpoints')
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'try_on_model.pth')

    # 设备配置
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
