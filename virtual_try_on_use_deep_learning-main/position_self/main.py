import os
import cv2
import json

import numpy as np

from config import Config
from src.inference import predict_keypoints, show_and_save_results
from src.train import train


cloth_dir = r"C:\Users\ZSXPC\Desktop\position_self\data\raw_images\clothes"
human_dir = r"C:\Users\ZSXPC\Desktop\position_self\data\raw_images\humans"

def main():
    config = Config()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.DATA_DIR, 'results'), exist_ok=True)

    # print("Begin training:")
    # train(config)

    # 加载注释文件
    with open(config.ANNOTATION_FILE, 'r') as f:
        annotations = json.load(f)

    N = min(10, len(annotations))  # 只演示前 10 个样本
    for i in range(N):
        sample = annotations[i]
        pair_id = sample['pair']

        cloth_path = os.path.join(cloth_dir, f"{pair_id.split('_')[0]}_c.jpg")
        person_path = os.path.join(human_dir, f"{pair_id.split('_')[2]}_h.jpg")

        if not os.path.exists(cloth_path) or not os.path.exists(person_path):
            print(f"Error: 图像不存在: {cloth_path} 或 {person_path}")
            continue

        cloth_img = cv2.imread(cloth_path)
        person_img = cv2.imread(person_path)

        if cloth_img is None or person_img is None:
            print(f"Error: 无法加载图像: {cloth_path} 或 {person_path}")
            continue



        cloth_points_array = np.array(sample["cloth_points"])  # shape [12,2]
        human_points_array = np.array(sample["human_points"])

        # 预测前两个关键点
        pred_keypoints = predict_keypoints(
            config,
            cloth_img,
            person_img,
            cloth_points_array,
            human_points_array,
            config.BEST_MODEL_PATH
        )  # 返回 numpy [2,2]

        # 添加到 sample 中
        sample['predict_first_two_points_x_y'] = pred_keypoints.tolist()

        # 可视化并保存
        show_and_save_results(config, cloth_img, person_img, pred_keypoints,  sample)

    # 保存新的 JSON
    # new_json_path = os.path.join(config.DATA_DIR, 'annotations_with_fisrt_two_points.json')
    # with open(new_json_path, 'w') as f:
    #     json.dump(annotations, f, indent=2)
    #
    # print(f"新 JSON 已保存: {new_json_path}")


if __name__ == '__main__':
    main()
