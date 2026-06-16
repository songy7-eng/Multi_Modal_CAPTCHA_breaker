#!/usr/bin/env python3
import cv2
import numpy as np
from PIL import Image
import os

class IconFeatureProcessor:
    def __init__(self, standard_size=(64, 64), similarity_threshold=0.7):  # 阈值调高到0.7
        self.standard_size = standard_size
        self.similarity_threshold = similarity_threshold
        
        # 1. 保留ORB提取局部特征
        self.orb = cv2.ORB_create(
            nfeatures=800,  # 增加特征点数量
            edgeThreshold=5,
            patchSize=5,
            fastThreshold=5
        )
        # 2. 新增HOG提取全局形状特征（忽略位置/旋转）
        self.hog = cv2.HOGDescriptor(
            _winSize=(64,64),
            _blockSize=(16,16),
            _blockStride=(8,8),
            _cellSize=(8,8),
            _nbins=9
        )
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def extract_contour(self, img_path_or_pil, bg_color_range=None):
        # 原代码不变
        if isinstance(img_path_or_pil, str):
            if not os.path.exists(img_path_or_pil):
                raise FileNotFoundError(f"图片路径不存在：{img_path_or_pil}")
            img = Image.open(img_path_or_pil).convert("RGB")
        elif isinstance(img_path_or_pil, Image.Image):
            img = img_path_or_pil.convert("RGB")
        else:
            raise TypeError("输入必须是图片路径或PIL.Image对象")
        
        if bg_color_range is None:
            bg_color_range = {
                "r_min": 150, "g_max": 100, "b_max": 100,
                "line_rgb_max": 80
            }
        
        img_rgb = np.array(img)
        r, g, b = img_rgb.T
        bg_mask = (r > bg_color_range["r_min"]) & (g < bg_color_range["g_max"]) & (b < bg_color_range["b_max"])
        line_mask = (r < bg_color_range["line_rgb_max"]) & (g < bg_color_range["line_rgb_max"]) & (b < bg_color_range["line_rgb_max"])
        
        rgba_data = np.zeros((img_rgb.shape[0], img_rgb.shape[1], 4), dtype=np.uint8)
        rgba_data[line_mask] = [0, 0, 0, 255]
        rgba_data[bg_mask] = [255, 255, 255, 0]
        rgba_data[~(line_mask | bg_mask)] = [255, 255, 255, 0]
        
        return Image.fromarray(rgba_data)

    def detect_and_compute_features(self, contour_img):
        # 原局部特征提取
        img_gray = contour_img.convert("L")
        img_resized = img_gray.resize(self.standard_size)
        img_np = np.array(img_resized)
        orb_kp, orb_des = self.orb.detectAndCompute(img_np, None)
        
        # 新增：提取全局HOG特征（描述整体形状）
        hog_des = self.hog.compute(img_np).flatten()
        return orb_kp, orb_des, hog_des

    def calculate_similarity(self, contour_img1, contour_img2):
        # 提取局部+全局特征
        kp1, orb_des1, hog_des1 = self.detect_and_compute_features(contour_img1)
        kp2, orb_des2, hog_des2 = self.detect_and_compute_features(contour_img2)

        # 1. 计算局部ORB特征的相似度
        orb_similarity = 0.0
        if orb_des1 is not None and orb_des2 is not None and len(orb_des1)>=2 and len(orb_des2)>=2:
            matches = self.bf_matcher.knnMatch(orb_des1, orb_des2, k=2)
            good_matches = [m for m,n in matches if m.distance < 0.9*n.distance and m.distance < 40]
            orb_similarity = len(good_matches) / min(len(orb_des1), len(orb_des2))
            # 匹配质量加分
            if good_matches:
                avg_dist = sum([m.distance for m in good_matches])/len(good_matches)
                if avg_dist < 25:
                    orb_similarity *= 1.5

        # 2. 计算全局HOG特征的相似度（余弦相似度，越接近1越像）
        hog_similarity = np.dot(hog_des1, hog_des2) / (np.linalg.norm(hog_des1)*np.linalg.norm(hog_des2))
        # 把HOG相似度缩放到0-1（已满足，直接用）

        # 3. 融合局部+全局相似度（全局形状更重要，权重更高）
        final_similarity = (orb_similarity * 0.3) + (hog_similarity * 0.7)
        # 确保相似度不超过1
        final_similarity = min(final_similarity, 1.0)
        return final_similarity

    def is_same_icon(self, contour_img1, contour_img2):
        similarity = self.calculate_similarity(contour_img1, contour_img2)
        return similarity >= self.similarity_threshold

# 测试代码
if __name__ == "__main__":
    try:
        processor = IconFeatureProcessor(standard_size=(64, 64), similarity_threshold=0.7)
        print("✅ 处理器初始化成功！")
    except Exception as e:
        print(f"❌ 处理器初始化失败：{e}")
        exit(1)
    
    contour1_path = "1_line.png"
    contour2_path = "5_line.png"
    if os.path.exists(contour1_path) and os.path.exists(contour2_path):
        try:
            contour1 = Image.open(contour1_path)
            contour2 = Image.open(contour2_path)
            similarity = processor.calculate_similarity(contour1, contour2)
            is_same = processor.is_same_icon(contour1, contour2)
            print(f"\n📊 相似度：{similarity:.3f}")
            print(f"🤔 是否为相同图标：{'是' if is_same else '否'}")
        except Exception as e:
            print(f"❌ 相似度计算失败：{e}")
    else:
        print(f"ℹ️  缺少测试图，跳过相似度测试")