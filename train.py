import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm 

# 关键点：这里导入了我们在 model.py 里定义的 ParaNet
from model import ParaNet

# ================= 配置区域 =================
# 请确保这里填的是你解压后的 Kaggle 数据集路径
# 路径下应该包含 'Engaged' 和 'Not engaged' 文件夹 (或者其他类名)
DATA_DIR = r"C:\Users\LSQ\Desktop\GraProject\archive\Student-engagement-dataset"

BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 20 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ===========================================

# 1. 自定义数据集读取逻辑 (比原作者的 pandas 方法更直接)
class EngagementDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # 必须转为灰度图 ('L')，因为我们的模型只接受单通道输入
        image = Image.open(img_path).convert('L')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# 2. 遍历文件夹寻找图片
def load_data(root_dir):
    image_paths = []
    labels = []
    
    print(f"正在扫描文件夹: {root_dir}")
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(root, file)
                path_lower = full_path.lower()
                
                # 根据文件夹名字自动打标签
                # 0 = 专注 (Engaged), 1 = 不专注 (Not Engaged)
                if "not engaged" in path_lower or "distracted" in path_lower:
                    labels.append(1)
                    image_paths.append(full_path)
                elif "engaged" in path_lower:
                    labels.append(0)
                    image_paths.append(full_path)
    
    return image_paths, labels

# ================= 主程序 =================
if __name__ == '__main__':
    # A. 读取数据
    all_paths, all_labels = load_data(DATA_DIR)
    print(f"共找到 {len(all_paths)} 张图片")
    
    if len(all_paths) == 0:
        print("错误：未找到图片！请检查 DATA_DIR 路径是否正确。")
        exit()

    # B. 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(all_paths, all_labels, test_size=0.2, random_state=42)

    # C. 定义预处理 (必须与 main.py 保持一致)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_dataset = EngagementDataset(X_train, y_train, transform=transform)
    val_dataset = EngagementDataset(X_val, y_val, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # D. 初始化模型
    model = ParaNet(num_emotions=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # E. 开始训练
    best_acc = 0.0
    print(f"开始在 {DEVICE} 上训练...")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        # 进度条显示
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            loop.set_postfix(loss=loss.item())
            
        train_acc = 100 * correct / total
        
        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1} 结束: 训练准确率 {train_acc:.2f}%, 验证准确率 {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model_state.bin")
            print(f"--> 模型性能提升，已保存为 best_model_state.bin")

    print("训练完成！")