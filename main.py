import cv2
import torch
import numpy as np
import mediapipe as mp
from torchvision import transforms
from PIL import Image

# 1. 导入你之前保存的 model.py 中的模型结构
from model import ParaNet 

# ==================== 模块一：初始化设置 ====================
# 设置设备：如果有显卡就用显卡，没有就用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"正在使用设备: {device}")

# 加载模型架构
# 注意：num_emotions=2 对应你的二分类（专注/不专注）
model = ParaNet(num_emotions=2).to(device)

# 加载训练好的权重 (如果你还没有训练，先把这行注释掉，用随机权重跑测试)
try:
    model.load_state_dict(torch.load("best_model_state.bin", map_location=device))
    print("成功加载模型权重！")
except FileNotFoundError:
    print("警告：未找到 'best_model_state.bin'。将使用随机初始化的模型进行演示。")

model.eval() # 切换到评估模式（固定参数，不进行训练）

# 初始化 MediaPipe 人脸检测器 (比 OpenCV 哈尔级联更稳)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# ==================== 模块二：定义预处理流水线 ====================
# 这个过程必须和训练时保持一模一样：转灰度 -> 缩放 -> 转Tensor
data_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), # 变成黑白 (因为你的模型只吃单通道)
    transforms.Resize((224, 224)),               # 缩放到 224x224 (模型要求的尺寸)
    transforms.ToTensor(),                       # 变成 0-1 之间的张量
])

# 类别标签映射
classes = {0: 'Engaged (Focus)', 1: 'Not Engaged (Distracted)'}

# ==================== 模块三：主循环 (系统启动) ====================
def main():
    # 打开摄像头 (0 通常是默认摄像头)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("系统启动中... 按 'q' 键退出")

    while True:
        # 1. 读取一帧画面
        ret, frame = cap.read()
        if not ret: break

        # 2. 转换颜色空间 BGR -> RGB (MediaPipe 需要 RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 3. 检测人脸
        results = face_detection.process(frame_rgb)

        if results.detections:
            for detection in results.detections:
                # 获取人脸的边界框 (Bounding Box)
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                             int(bboxC.width * iw), int(bboxC.height * ih)

                # 稍微扩大一点框，防止把下巴或额头切掉了
                x, y = max(0, x), max(0, y)
                w, h = min(w, iw - x), min(h, ih - y)

                # 4. 截取人脸区域 (ROI - Region of Interest)
                face_img = frame[y:y+h, x:x+w]
                
                if face_img.size == 0: continue

                # ==================== 模块四：模型推理 ====================
                # OpenCV (numpy) 转 PIL Image
                pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                
                # 预处理
                input_tensor = data_transform(pil_img).unsqueeze(0).to(device)
                
                # 送入模型预测
                with torch.no_grad():
                    outputs = model(input_tensor)
                    # 获取概率最大的那个类别的索引 (0 或 1)
                    _, predicted = torch.max(outputs, 1)
                    class_id = predicted.item()

                # 5. 在画面上绘制结果
                label_text = classes[class_id]
                color = (0, 255, 0) if class_id == 0 else (0, 0, 255) # 专注绿，不专注红
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label_text, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 显示画面
        cv2.imshow('Student Concentration Analysis System', frame)

        # 按 'q' 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()