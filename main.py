# 导入必要的库
import cv2
import numpy as np
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ---------------------- 1. 数据集准备（新手先手动整理文件夹） ----------------------
# 数据集结构建议：
# dataset/
#   ├── bee/          （蜜蜂图片）
#   ├── butterfly/    （蝴蝶图片）
#   ├── ant/          （蚂蚁图片）
#   └── ...           （其他昆虫）

# 定义数据集路径和类别
DATASET_PATH = "dataset"  # 本地数据集文件夹路径，需手动创建
INSECT_CLASSES = [cls for cls in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, cls))]
print(f"识别的昆虫类别：{INSECT_CLASSES}")

# ---------------------- 2. 图像预处理与特征提取 ----------------------
def extract_features(image_path):
    """提取图像的HOG特征（简单且适合新手，无需深度学习）"""
    # 读取图片并转为灰度图
    img = cv2.imread(image_path)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 统一图片尺寸（避免尺寸不一致影响特征）
    img_resized = cv2.resize(img_gray, (64, 64))
    
    # 计算HOG特征（方向梯度直方图，描述图像纹理特征）
    hog = cv2.HOGDescriptor((64,64), (16,16), (8,8), (8,8), 9)
    features = hog.compute(img_resized).flatten()
    return features

# 加载所有图片的特征和标签
features_list = []
labels_list = []
for label, insect_cls in enumerate(INSECT_CLASSES):
    cls_path = os.path.join(DATASET_PATH, insect_cls)
    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)
        try:
            features = extract_features(img_path)
            features_list.append(features)
            labels_list.append(label)
        except Exception as e:
            print(f"处理图片 {img_path} 失败：{e}")

# ---------------------- 3. 训练分类模型 ----------------------
# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    np.array(features_list), np.array(labels_list), test_size=0.2, random_state=42
)

# 训练SVM分类器（简单、适合小数据集）
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# 测试模型准确率
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"模型测试准确率：{accuracy:.2f}")

# ---------------------- 4. 单张图片识别 ----------------------
def recognize_insect(image_path):
    """识别单张图片中的昆虫"""
    features = extract_features(image_path)
    pred_label = model.predict([features])[0]
    pred_insect = INSECT_CLASSES[pred_label]
    return pred_insect

# 测试识别功能（替换成你的测试图片路径）
TEST_IMAGE_PATH = "test_insect.jpg"  # 手动放一张测试图片
if os.path.exists(TEST_IMAGE_PATH):
    result = recognize_insect(TEST_IMAGE_PATH)
    print(f"识别结果：{result}")
else:
    print("测试图片不存在，请检查路径！")