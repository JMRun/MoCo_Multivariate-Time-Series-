import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
import numpy as np
import random
# import matplotlib.pyplot as plt



'''
    本脚本主要用于读取并拼接子数据集，不做数据增强和转换
    PulseDataset: 自定义数据集，加载 .mat 文件
'''
TARGET_LEN = 200

# 统一样本长度
def unify_length(sample, target_len=TARGET_LEN):
    c, l = sample.shape
    if l >= target_len:
        return sample[:, :target_len]
    else:
        pad_width = target_len - l
        pad = np.zeros((c, pad_width), dtype=sample.dtype)
        return np.concatenate([sample, pad], axis=1)
    
# ====== Dataset ======
class PulseDataset(Dataset):
    def __init__(self, root_dir, subset='lost'):
        self.root_dir = root_dir
        self.subset = subset
        self.samples = []
        # self.augment = TimeSeriesAugmentation()
        # self.normalize = Normalize1D()
        # self.transform = To2DTransform(n=15)  

        subset_path = os.path.join(root_dir, subset)
        if not os.path.exists(subset_path):
            raise ValueError(f'子数据集 {subset} 不存在')

        for folder in os.listdir(subset_path):
            file_path = os.path.join(subset_path, folder, 'data.mat')
            if not os.path.isfile(file_path):
                continue

            mat_data = loadmat(file_path)
            for key in mat_data.keys():
                if key.startswith('mode_scene'):
                    arr = mat_data[key]
                    label = int(key[10:]) - 1  # 提取标签
                    if arr.dtype == object:
                        for sample in arr.flat:
                            sample = np.array(sample, dtype=np.float32)  # (3, L)
                            self.samples.append((sample, label))
                    else:
                        sample = np.array(arr, dtype=np.float32)
                        self.samples.append((sample, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data, label = self.samples[idx]
        if isinstance(data, np.ndarray):
            data = unify_length(data)
            data = torch.tensor(data, dtype=torch.float32)
        # if self.augment:
        #     data = self.augment(data)
        # if self.normalize:
        #     data = self.normalize(data)
        # if self.transform:
        #     data = self.transform(data)

        if idx == 0:
            print("DEBUG sample mean:", data.mean().item(), "std:", data.std().item())

        return data, label

# ====== 保存处理后的数据 ======
def save_processed_dataset(dataset, save_path):
    all_data = []
    all_labels = []

    loader = DataLoader(dataset, batch_size=64, shuffle=False,collate_fn=lambda x:x)
    for batch in loader:
        for sample in batch:
            data,label = sample
            all_data.append(data)
            all_labels.append(label)
    
    # 保存为列表形式
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({'data': all_data, 'labels': all_labels}, save_path)
    print(f"处理后的数据集已保存到 {save_path}")
    print(f"数据样本数量: {len(all_data)}, 标签数量: {len(all_labels)}")

# ====== 使用示例 ======
if __name__ == "__main__":
    dataset_root = r"D:\my_moco\dataset"
    subset = 'lost'
    train_dataset = PulseDataset(dataset_root, subset=subset)
    print(f"原始数据集大小: {len(train_dataset)}")
    '''
    检查数据集的均值和标准差
    '''
    # loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
    # sample_means,sample_stds = [],[]

    # for i, (data, _) in enumerate(loader):
    #     # data: (B, C, H, W)
    #     b, c, h, w = data.shape
    #     data = data.view(b, c, -1)  # (B, C, L)

    #     # 逐样本计算
    #     mean_per_sample = data.mean(dim=2).mean(dim=1)  # 每个样本所有通道均值
    #     std_per_sample = data.std(dim=2).mean(dim=1)    # 每个样本所有通道标准差

    #     sample_means.extend(mean_per_sample.tolist())
    #     sample_stds.extend(std_per_sample.tolist())

    #     if i >= 100:  # 只检查前 100 个 batch
    #         break

    # print(f"逐样本统计：Mean ≈ {np.mean(sample_means):.4f}, Std ≈ {np.mean(sample_stds):.4f}") 
    # '''
    # # 可视化样本增强'''
    # os.makedirs("./visualizations", exist_ok=True)

    # # 假设 train_dataset 已经构造好
    # for i in range(3):
    #     data, label = train_dataset[i]  # data: (C, n, n)
        
    #     for ch in range(data.shape[0]):  # 遍历每个通道
    #         plt.imshow(data[ch].numpy(), cmap='viridis')
    #         plt.axis('off')
    #         save_path = f"./visualizations/sample{i}_ch{ch}.png"
    #         plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    #         plt.close()
    #     print(f"Sample {i} saved, label={label}")

    save_path = f"./processed_dataset/{subset}_dataset.pt"
    save_processed_dataset(train_dataset, save_path)
