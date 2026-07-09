import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import nibabel as nib
import numpy as np
import torch.optim as optim
from tqdm import tqdm
from scipy.ndimage import zoom
import random
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.ndimage import zoom, rotate, affine_transform
import sys
# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径
sys.path.append(parent_dir)
from NewUNet_model.baselineECAdoubleMPLA import *
# from monai.networks.nets.segresnet import SegResNet
# -------------------
# 1. 多模态 Dataset
# -------------------
class MMWHSDataset(Dataset):
    def __init__(self, ct_dir, mr_dir, image_files, label_files):
        """
        多模态输入（CT + MRI），单模态标签（MRI）
        """
        self.ct_dir = ct_dir
        self.mr_dir = mr_dir
        self.image_files = image_files
        self.label_files = label_files

        # 标签映射表
        self.label_map = {
            0: 0,     # 背景
            205: 1,   # 左心室心肌
            420: 2,   # 左心房血腔
            421: 2,   # 合并到左心房
            500: 3,   # 左心室血腔
            550: 4,   # 右心房血腔
            600: 5,   # 右心室血腔
            820: 6,   # 升主动脉
            850: 7    # 肺动脉
        }

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # MRI 路径
        mr_img_path = os.path.join(self.mr_dir, self.image_files[idx])
        mr_lbl_path = os.path.join(self.mr_dir, self.label_files[idx])

        # 对应的 CT 文件名（只需替换目录）
        ct_img_path = os.path.join(self.ct_dir, self.image_files[idx].replace("mr_train", "ct_train"))

        # --- 加载 MRI 与 CT ---
        mr_img = nib.load(mr_img_path).get_fdata().astype(np.float32)
        ct_img = nib.load(ct_img_path).get_fdata().astype(np.float32)
        mr_lbl = nib.load(mr_lbl_path).get_fdata().astype(np.int64)

        # --- 归一化 ---
        mr_img = (mr_img - np.min(mr_img)) / (np.max(mr_img) - np.min(mr_img) + 1e-8)
        ct_img = (ct_img - np.min(ct_img)) / (np.max(ct_img) - np.min(ct_img) + 1e-8)

        # --- resize 到 (128, 128, 64) ---
        scale_factors = (128 / mr_img.shape[0], 128 / mr_img.shape[1], 64 / mr_img.shape[2])
        mr_img = zoom(mr_img, scale_factors, order=1)
        ct_img = zoom(ct_img, scale_factors, order=1)
        mr_lbl = zoom(mr_lbl, scale_factors, order=0)

        # --- 标签映射 ---
        lbl_mapped = np.zeros_like(mr_lbl, dtype=np.int64)
        for orig_val, new_val in self.label_map.items():
            lbl_mapped[mr_lbl == orig_val] = new_val

        # --- 拼接多模态输入 ---
        img_multi = np.stack([ct_img, mr_img], axis=0)  # (2, H, W, D)

        # --- 转 tensor ---
        img_tensor = torch.from_numpy(img_multi.copy())
        lbl_tensor = torch.from_numpy(lbl_mapped.copy())

        return img_tensor, lbl_tensor

# -------------------
# 3. 评价指标相关
# -------------------
# 使用映射后的标签值 (0-7)
LABELS = {
    0: "Background",
    1: "MYO",    # Myocardium of the left ventricle
    2: "LA",     # Left atrium blood cavity  
    3: "LV",     # Left ventricle blood cavity
    4: "RA",     # Right atrium blood cavity
    5: "RV",     # Right ventricle blood cavity
    6: "AO",     # Ascending aorta
    7: "PA"      # Pulmonary artery
}

def dice_coef(y_pred, y_true):
    intersection = np.sum(y_pred * y_true)
    size_sum = np.sum(y_pred) + np.sum(y_true)
    if size_sum == 0:
        return 1.0
    return 2.0 * intersection / size_sum

def dice_loss(pred, target, epsilon=1e-6):
    """
    pred: [N, C, H, W, D] softmax概率
    target: [N, C, H, W, D] one-hot标签
    """
    # 计算每个类别的dice系数
    intersection = (pred * target).sum(dim=(2,3,4))
    pred_sum = pred.sum(dim=(2,3,4))
    target_sum = target.sum(dim=(2,3,4))
    dice = (2 * intersection + epsilon) / (pred_sum + target_sum + epsilon)
    dice_loss = 1 - dice
    return dice_loss.mean()

def combined_loss(outputs, labels, weight_ce=0.5, weight_dice=0.5):
    """
    outputs: [N, C, H, W, D] logits
    labels: [N, H, W, D] integer labels
    """
    num_classes = outputs.shape[1]

    # 保险：截断非法标签值
    labels = torch.clamp(labels, 0, num_classes - 1)

    # 交叉熵损失
    ce_loss = F.cross_entropy(outputs, labels)

    # Dice loss
    probs = F.softmax(outputs, dim=1)
    labels_one_hot = F.one_hot(labels, num_classes=num_classes)
    labels_one_hot = labels_one_hot.permute(0, 4, 1, 2, 3).float()

    # 🔍 调试输出
    # 只打印一个 batch 的唯一值（防止过多输出）
    # print(f"probs unique (batch 0): {torch.unique(torch.argmax(probs[0], dim=0))}")
    # print(f"labels unique (batch 0): {torch.unique(labels[0])}")
    # print(f"labels_one_hot unique (batch 0): {torch.unique(labels_one_hot)}")

    d_loss = dice_loss(probs, labels_one_hot)

    total_loss = weight_ce * ce_loss + weight_dice * d_loss
    return total_loss

def dice_per_class(pred, target, num_classes=8):  # 改为8个类别（包括背景）
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    results = {}
    for c in range(num_classes):  # 遍历0-7
        if c == 0: 
            continue  # 跳过背景
        pred_c = (pred == c).astype(np.uint8)
        target_c = (target == c).astype(np.uint8)
        results[LABELS[c]] = dice_coef(pred_c, target_c)
    return results

def hd95(y_pred, y_true):
    """
    使用 KD-tree 快速计算 95% Hausdorff 距离（HD95）
    y_pred, y_true: 二值 numpy 数组
    """
    if np.sum(y_pred) == 0 or np.sum(y_true) == 0:
        return np.nan

    pred_points = np.array(np.where(y_pred)).T
    true_points = np.array(np.where(y_true)).T

    # 建立KD树
    tree_pred = cKDTree(pred_points)
    tree_true = cKDTree(true_points)

    # pred 到 true 最近距离
    dist_pred_to_true, _ = tree_true.query(pred_points, k=1)
    # true 到 pred 最近距离
    dist_true_to_pred, _ = tree_pred.query(true_points, k=1)

    hd95_pred_true = np.percentile(dist_pred_to_true, 95)
    hd95_true_pred = np.percentile(dist_true_to_pred, 95)

    return max(hd95_pred_true, hd95_true_pred)

def hd95_per_class(pred, target, num_classes=8):
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    results = {}
    for c in range(num_classes):
        if c == 0: 
            continue  # 跳过背景
        pred_c = (pred == c).astype(np.uint8)
        target_c = (target == c).astype(np.uint8)
        results[LABELS[c]] = hd95(pred_c, target_c)
    return results

def mean_metric(metric_dict):
    vals = [v for v in metric_dict.values() if not np.isnan(v)]
    return np.mean(vals) if vals else np.nan

def evaluate(model, loader, device, desc, log_file=None):
    model.eval()
    dice_all = {LABELS[c]: [] for c in LABELS if c != 0}
    hd_all = {LABELS[c]: [] for c in LABELS if c != 0}

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=desc):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            dice_dict = dice_per_class(preds, labels)
            hd_dict = hd95_per_class(preds, labels)

            for k in dice_dict:
                dice_all[k].append(dice_dict[k])
            for k in hd_dict:
                hd_all[k].append(hd_dict[k])

    dice_avg = {k: np.nanmean(v) for k, v in dice_all.items()}
    hd_avg = {k: np.nanmean(v) for k, v in hd_all.items()}

    msg = f"{desc} Dice per class: " + ", ".join([f"{k}: {v:.3f}" for k, v in dice_avg.items()]) + "\n"
    msg += f"{desc} HD95 per class: " + ", ".join([f"{k}: {v:.3f}" for k, v in hd_avg.items()]) + "\n"
    msg += f"{desc} Mean Dice: {mean_metric(dice_avg):.3f}\n"
    msg += f"{desc} Mean HD95: {mean_metric(hd_avg):.3f}\n"

    print(msg)
    if log_file is not None:
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    return mean_metric(dice_avg)

def orthogonality_loss(features1, features2):
    B, C, H, W, D = features1.shape
    f1 = features1.view(B, C, -1)  # [B,C,N]
    f2 = features2.view(B, C, -1)  # [B,C,N]
    
    f1 = F.normalize(f1, dim=2)
    f2 = F.normalize(f2, dim=2)
    
    corr = torch.bmm(f1, f2.transpose(1,2))  # [B,C,C]
    identity = torch.eye(C, device=features1.device).unsqueeze(0)
    return F.mse_loss(corr, identity)

# -------------------
# 4. 设置随机种子确保复现
# -------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -------------------
# 2. 参数解析
# -------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Training on MMWHS Multi-Modal Dataset")
    parser.add_argument('--ct_data_root', type=str, default='ct_train', help='CT 数据路径')
    parser.add_argument('--mr_data_root', type=str, default='mr_train', help='MR 数据路径')
    parser.add_argument('--batch_size', type=int, default=1, help='批大小')
    parser.add_argument('--epochs', type=int, default=300, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--train_log', type=str, default='results/train_ecadoublempla.txt', help='训练日志路径')
    parser.add_argument('--test_log', type=str, default='results/test_ecadoublempla.txt', help='测试日志路径')
    parser.add_argument('--weight_dir', type=str, default='weights', help='模型权重保存目录')
    parser.add_argument('--best_model_name', type=str, default='best_ecadoublempla.pth', help='最佳模型文件名')
    return parser.parse_args()


# -------------------
# 3. 主流程
# -------------------
def main(args):
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    os.makedirs(os.path.dirname(args.train_log), exist_ok=True)
    os.makedirs(os.path.dirname(args.test_log), exist_ok=True)
    os.makedirs(args.weight_dir, exist_ok=True)

    # MRI 与 CT 数据路径
    mr_data_dir = os.path.join(args.mr_data_root)          # e.g., 'mr_train'
    ct_data_dir = os.path.join(args.ct_data_root)                              # 新增 CT 文件夹

    # 获取所有 MRI image 文件
    image_files = sorted([f for f in os.listdir(mr_data_dir) if f.endswith("image.nii")])
    label_files = [f.replace("image.nii", "label.nii") for f in image_files]

    assert all(os.path.exists(os.path.join(mr_data_dir, l)) for l in label_files), "部分label文件缺失！"

    # 数据划分：70% 训练，15% 验证，15% 测试
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        image_files, label_files, test_size=0.3, random_state=123, shuffle=True
    )
    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images, temp_labels, test_size=0.5, random_state=123, shuffle=True
    )

    # --- 多模态 Dataset ---
    train_loader = DataLoader(
        MMWHSDataset(ct_data_dir, mr_data_dir, train_images, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        MMWHSDataset(ct_data_dir, mr_data_dir, val_images, val_labels),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    test_loader = DataLoader(
        MMWHSDataset(ct_data_dir, mr_data_dir, test_images, test_labels),
        batch_size=1,
        shuffle=False,
        num_workers=2
    )

    # -------------------
    # 模型定义：输入通道为 2（CT + MRI）
    model = msdkmamba(in_channels=2, num_classes=8, device=device).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_dice = 0
    # 初始化权重参数
    

    # 清空训练日志
    with open(args.train_log, 'w') as f:
        f.write('Training Log\n\n')

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} Train"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            # loss = 
            # outputs = model(imgs)
            loss = combined_loss(outputs, labels)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        val_dice_mean = evaluate(model, val_loader, device, desc="Validation", log_file=args.train_log)

        epoch_log = f"Epoch {epoch+1} | Train Loss: {train_loss:.3f} | Val Mean Dice: {val_dice_mean:.3f}\n"
        print(epoch_log)
        with open(args.train_log, 'a') as f:
            f.write(epoch_log + '\n')

        if val_dice_mean > best_dice:
            best_dice = val_dice_mean
            best_model_path = os.path.join(args.weight_dir, args.best_model_name)
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model saved: {best_model_path} with Mean Dice: {best_dice:.3f}")
            with open(args.train_log, 'a') as f:
                f.write(f"New best model saved: {best_model_path} with Mean Dice: {best_dice:.3f}\n")

    print("\n=== Testing Best Model ===")
    best_model_path = os.path.join(args.weight_dir, args.best_model_name)
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        with open(args.test_log, 'a') as f:
            f.write("\nTesting Best Model\n\n")
        evaluate(model, test_loader, device, desc="Test (Best)", log_file=args.test_log)
    else:
        print("No best model found.")

if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    main(args)
