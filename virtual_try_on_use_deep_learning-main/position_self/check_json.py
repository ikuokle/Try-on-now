import json

# JSON 文件路径
json_file = f"C:\\Users\ZSXPC\Desktop\ position\data\\final_combined_pairs.json"

# 加载 JSON 数据
with open(json_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

error_count = 0

for i, sample in enumerate(data):
    pair_id = sample.get("pair", f"index_{i}")

    # 获取关键点列表
    cloth_points = sample.get("cloth_points", [])
    human_points = sample.get("human_points", [])
    pair_points = sample.get("pair_points", [])

    # 检查每个部分是否有 12 个点
    if not (len(cloth_points) == 12 and len(human_points) == 12 and len(pair_points) == 12):
        print(f"[ERROR] Sample {pair_id} does not have 12 points in one of the fields:")
        print(
            f"    cloth_points: {len(cloth_points)}, human_points: {len(human_points)}, pair_points: {len(pair_points)}")
        error_count += 1

if error_count == 0:
    print("所有样本的关键点数量都正确，每个部分都是 12 个点！")
else:
    print(f"共有 {error_count} 个样本关键点数量不正确。")
