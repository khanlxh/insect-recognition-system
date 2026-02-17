# 昆虫识别系统
基于Python和机器学习的轻量级昆虫识别系统，适合新手学习和入门。

## 功能
- 支持蜜蜂、蝴蝶、蚂蚁等常见昆虫的图像识别；
- 基于HOG特征+SVM分类器，无需深度学习框架；
- 简单易部署，适合入门学习。

## 环境要求
- Python 3.7+
- 依赖库：opencv-python、scikit-learn、pillow、numpy

## 使用步骤
1. 安装依赖：`pip install -r requirements.txt`（可新建requirements.txt，列出所有依赖）；
2. 整理数据集：按 `dataset/昆虫名/图片.jpg` 结构存放图片；
3. 运行代码：`python main.py`；
4. 替换 `TEST_IMAGE_PATH` 为自己的测试图片路径，查看识别结果。

## 后续优化方向
- 增加更多昆虫类别；
- 改用深度学习模型（如CNN、ResNet）提升准确率；
- 制作简单的GUI界面。
