#!/usr/bin/env python3
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from PIL import Image, ImageFilter
from io import BytesIO
import time
import json
import os
import numpy as np
import hashlib

from icon_feature_processor import IconFeatureProcessor
from typing import Dict, List
from gemini_engine import GeminiAutoLabelEngine

# ----------------------
# Config
# ----------------------
WEBSITE_URL = "http://127.0.0.1:5000/"
REFRESH_COUNT = 100
ICON_SAVE_ROOT = "all_icons"
PROMPT_MAPPING_FILE = "prompt_targets.json"
PROMPT_FOLDER_MAPPING = "prompt_folder_mapping.json"
ICON_VISIBLE_TIMEOUT = 20
MIDDLE_AREA_MIN = 0.3
MIDDLE_AREA_MAX = 0.7
# 线条提取参数（可微调）
EDGE_THRESHOLD = 30  # 边缘强度阈值（越小线条越细）
BLUR_RADIUS = 1  # 模糊降噪半径（渐变背景复杂可增大）
# 新增：去重参数
DUPLICATE_SIMILARITY_THRESHOLD = 0.8  # 相似度≥0.8判定为重复
STANDARD_SIZE = (64, 64)  # 适配60×60原始图标，避免放大模糊

# Create root folders
for folder in [ICON_SAVE_ROOT, "templates"]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# ----------------------
# Helper Functions
# ----------------------
def get_current_prompt(driver):
    """Get the current prompt from the page (lowercase for consistency)"""
    prompt_element = driver.find_element(By.ID, "prompt")
    return prompt_element.text.strip().lower()

def get_prompt_folder_name(prompt):
    """将prompt转为唯一数字文件夹名（MD5哈希取前8位数字）"""
    prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
    digit_str = ''.join([c for c in prompt_hash if c.isdigit()])[:8]
    if len(digit_str) < 8:
        digit_str = digit_str.ljust(8, '0')
    return digit_str

def save_prompt_folder_mapping(prompt_folder_dict):
    """保存prompt→文件夹名映射到JSON"""
    with open(PROMPT_FOLDER_MAPPING, "w") as f:
        json.dump(prompt_folder_dict, f, indent=2)
    print(f"\nPrompt-folder mapping saved to: {PROMPT_FOLDER_MAPPING}")

def extract_icon_lines(icon_image):
    """适配红色背景+黑色线条的图标：提取线条，去除背景"""
    # 1. 转为RGB数组，定位红色背景区域
    img_rgb = np.array(icon_image.convert("RGB"))
    r, g, b = img_rgb.T

    # 2. 筛选红色背景（调整RGB阈值适配你的图标背景）
    # 红色背景特征：R值高，G/B值低
    red_bg_mask = (r > 150) & (g < 100) & (b < 100)
    # 黑色线条特征：R/G/B值都低
    black_line_mask = (r < 80) & (g < 80) & (b < 80)

    # 3. 只保留黑色线条，背景设为透明
    rgba_data = np.zeros((img_rgb.shape[0], img_rgb.shape[1], 4), dtype=np.uint8)
    # 线条区域：黑色不透明
    rgba_data[black_line_mask] = [0, 0, 0, 255]
    # 背景区域：透明
    rgba_data[red_bg_mask] = [255, 255, 255, 0]
    # 其他区域（若有）也设为透明
    rgba_data[~(black_line_mask | red_bg_mask)] = [255, 255, 255, 0]

    # 4. 转为PIL图像返回
    return Image.fromarray(rgba_data)

def save_unique_icon(icon_image, prompt, prompt_folder_dict):
    """按prompt分类保存原始图标（直接存新格式字典）"""
    folder_name = get_prompt_folder_name(prompt)
    # 核心修改：值直接设为字典（新格式），correct_icons先留空（标定后填充）
    prompt_folder_dict[folder_name] = {
        "prompt": prompt,
        "correct_icons": []  # 初始为空，Gemini标定后会更新
    }
    prompt_folder_path = os.path.join(ICON_SAVE_ROOT, folder_name)
    if not os.path.exists(prompt_folder_path):
        os.makedirs(prompt_folder_path)
    
    existing_icons = [f for f in os.listdir(prompt_folder_path) if f.endswith(".png") and not f.endswith("_line.png")]
    icon_num = len(existing_icons) + 1
    icon_filename = f"{icon_num}.png"
    icon_path = os.path.join(prompt_folder_path, icon_filename)
    
    # 基于原始图片哈希去重（初步去重）
    img_hash = hash(icon_image.tobytes())
    hash_record_path = os.path.join(prompt_folder_path, ".icon_hashes")
    saved_hashes = set()
    if os.path.exists(hash_record_path):
        with open(hash_record_path, "r") as f:
            saved_hashes = set(f.read().splitlines())
    
    if img_hash not in saved_hashes:
        icon_image.save(icon_path)
        with open(hash_record_path, "a") as f:
            f.write(f"{img_hash}\n")
        print(f"Saved original icon to {prompt_folder_path}/{icon_filename} (prompt: {prompt})")
    return icon_filename, icon_path

def is_icon_in_target_area(icon_element, driver):
    """判断图标是否完全处于屏幕的1/2 ~ 3/4区域内"""
    screen_height = driver.execute_script("return window.innerHeight;")
    icon_rect = icon_element.rect
    icon_top = icon_rect["y"]       # 图标顶部的y坐标
    icon_bottom = icon_top + icon_rect["height"]  # 图标底部的y坐标

    # 1. 确保图标完全在窗口内（不超出屏幕）
    is_fully_visible = icon_bottom <= screen_height

    # 2. 目标区域：屏幕高度的1/2 到 3/4之间
    area_top = screen_height * (1/3)   # 区域顶部
    area_bottom = screen_height * (1/2) # 区域底部

    # 3. 确保图标完全处于目标区域内（顶部≥区域顶，底部≤区域底）
    is_in_target_area = (icon_top >= area_top) and (icon_bottom <= area_bottom)

    return is_fully_visible and is_in_target_area


def collect_prompts_and_icons(driver):
    """Collect unique prompts and original icons（只截取屏幕1/2~3/4区域的完整图标）"""
    collected_prompts = set()
    all_unique_icons = {}
    prompt_folder_dict = {}
    global_captured_hashes = set()
    
    print(f"Collecting prompts (refreshing {REFRESH_COUNT} times)...")
    for i in range(REFRESH_COUNT):
        current_prompt = get_current_prompt(driver)
        if not current_prompt:
            time.sleep(0.5)
            continue
        
        collected_prompts.add(current_prompt)
        print(f"Found prompt: {current_prompt} (refresh {i+1})")
        
        try:
            stage_element = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.ID, "captcha-stage"))
            )
            
            end_time = time.time() + ICON_VISIBLE_TIMEOUT
            while time.time() < end_time:
                icon_elements = stage_element.find_elements(By.CLASS_NAME, "falling-icon")
                if not icon_elements:
                    time.sleep(0.2)
                    continue
                
                for icon in icon_elements:
                    if not icon.is_displayed():
                        continue
                    
                    # 调用新的“目标区域判断函数”
                    if is_icon_in_target_area(icon, driver):
                        icon_screenshot = icon.screenshot_as_png
                        icon_image = Image.open(BytesIO(icon_screenshot)).convert("RGB")
                        icon_hash = hash(icon_image.tobytes())
                        
                        if icon_hash not in global_captured_hashes:
                            icon_filename, icon_path = save_unique_icon(icon_image, current_prompt, prompt_folder_dict)
                            all_unique_icons[icon_path] = (current_prompt, get_prompt_folder_name(current_prompt))
                            global_captured_hashes.add(icon_hash)
                
                if len(global_captured_hashes) > len(all_unique_icons):
                    break
                
                time.sleep(0.3)
        
        except Exception as e:
            print(f"Failed to collect icons on refresh {i+1}: {e}")
        
        driver.refresh()
        time.sleep(2)
    
    if prompt_folder_dict:
        save_prompt_folder_mapping(prompt_folder_dict)
    
    return collected_prompts, all_unique_icons, prompt_folder_dict

# ----------------------
# 批量处理接口：生成去渐变线条图（采集后自动调用）
# ----------------------
def process_icons_to_line_features():
    """
    批量处理所有prompt文件夹下的原始图标，生成去渐变线条图
    命名规则：原文件名_line.png（如1.png→1_line.png），保存在同一文件夹
    """
    if not os.path.exists(ICON_SAVE_ROOT):
        print(f"Warning: {ICON_SAVE_ROOT} 根目录不存在，无图标可处理！")
        return
    
    # 读取prompt-文件夹映射
    prompt_folder_dict = {}
    if os.path.exists(PROMPT_FOLDER_MAPPING):
        with open(PROMPT_FOLDER_MAPPING, "r") as f:
            raw_dict = json.load(f)
            # 转换为 {文件夹名: prompt} 格式（兼容原有逻辑）
            prompt_folder_dict = {
                folder: data["prompt"] for folder, data in raw_dict.items()
            }
    
    
    # 遍历所有prompt文件夹
    prompt_folders = [f for f in os.listdir(ICON_SAVE_ROOT) if os.path.isdir(os.path.join(ICON_SAVE_ROOT, f))]
    if not prompt_folders:
        print("Warning: No prompt folders found!")
        return
    
    print(f"\n" + "-"*60)
    print("开始自动批量处理：提取线条特征 + 去除渐变背景")
    print("-"*60)
    for folder in prompt_folders:
        folder_path = os.path.join(ICON_SAVE_ROOT, folder)
        prompt = prompt_folder_dict.get(folder, "unknown_prompt")
        
        # 筛选原始图标（排除线条图和隐藏文件）
        original_icons = [
            f for f in os.listdir(folder_path) 
            if f.endswith(".png") and not f.endswith("_line.png") and not f.startswith(".")
        ]
        
        if not original_icons:
            print(f"文件夹 {folder} (prompt: {prompt}) 无原始图标，跳过...")
            continue
        
        print(f"\n处理文件夹 {folder} (prompt: {prompt})，共 {len(original_icons)} 个图标：")
        for icon_file in original_icons:
            original_path = os.path.join(folder_path, icon_file)
            line_icon_path = original_path.replace(".png", "_line.png")
            
            # 避免重复处理
            if os.path.exists(line_icon_path):
                print(f"  ✅ 已存在线条图：{icon_file} → {os.path.basename(line_icon_path)}")
                continue
            
            # 提取线条并保存
            try:
                original_img = Image.open(original_path).convert("RGB")
                line_img = extract_icon_lines(original_img)
                line_img.save(line_icon_path, "PNG")
                print(f"  ✅ 生成线条图：{icon_file} → {os.path.basename(line_icon_path)}")
            except Exception as e:
                print(f"  ❌ 处理 {icon_file} 失败：{e}")
    
    print(f"\n✅ 批量处理完成！所有线条图已保存在对应prompt文件夹下（后缀_line.png）")

def get_black_ratio(line_img_path):
    # 打开图片并转为灰度图（灰度图中0代表黑色）
    img = Image.open(line_img_path).convert("L")
    img_np = np.array(img)
    # 计算黑色像素数（灰度值=0）
    black_pixels = np.sum(img_np == 0)
    # 计算总像素数
    total_pixels = img_np.size
    # 计算占比
    ratio = black_pixels / total_pixels
    return ratio

def remove_duplicate_icons():
    if not os.path.exists(ICON_SAVE_ROOT):
        print(f"Warning: {ICON_SAVE_ROOT} 根目录不存在，无图标可去重！")
        return
    
    # 初始化相似度处理器（适配小图标）
    processor = IconFeatureProcessor(
        standard_size=STANDARD_SIZE,
        similarity_threshold=DUPLICATE_SIMILARITY_THRESHOLD
    )
    print(f"\n" + "-"*60)
    print(f"开始自动去重：相似度阈值={DUPLICATE_SIMILARITY_THRESHOLD}，标准化尺寸={STANDARD_SIZE}")
    print("-"*60)
    
    # 读取prompt-文件夹映射
    prompt_folder_dict = {}
    if os.path.exists(PROMPT_FOLDER_MAPPING):
        with open(PROMPT_FOLDER_MAPPING, "r") as f:
            raw_dict = json.load(f)
            # 转换为 {文件夹名: prompt} 格式（兼容原有逻辑）
            prompt_folder_dict = {
                folder: data["prompt"] for folder, data in raw_dict.items()
            }
    
    # 遍历所有prompt文件夹
    prompt_folders = [f for f in os.listdir(ICON_SAVE_ROOT) if os.path.isdir(os.path.join(ICON_SAVE_ROOT, f))]
    if not prompt_folders:
        print("Warning: No prompt folders found!")
        return
    
    total_removed = 0
    for folder in prompt_folders:
        folder_path = os.path.join(ICON_SAVE_ROOT, folder)
        prompt = prompt_folder_dict.get(folder, "unknown_prompt")
        
        # 筛选原始图标和线条图（按数字序号排序，确保处理顺序一致）
        original_icons = sorted([
            f for f in os.listdir(folder_path)
            if f.endswith(".png") and not f.endswith("_line.png") and not f.startswith(".")
        ], key=lambda x: int(x.split(".")[0]))  # 按文件名数字排序
        
        if not original_icons:
            print(f"\n文件夹 {folder} (prompt: '{prompt}') 无原始图标，跳过...")
            continue
        
        # 存储已保留的线条图（避免重复加载）
        kept_line_imgs = []
        # 存储待删除的文件路径
        to_delete = []
        
        print(f"\n处理文件夹 {folder} (prompt: '{prompt}')，共 {len(original_icons)} 个图标...")
        for idx, icon_file in enumerate(original_icons, 1):
            original_path = os.path.join(folder_path, icon_file)
            line_icon_path = original_path.replace(".png", "_line.png")
            
            # 确保线条图存在
            if not os.path.exists(line_icon_path):
                print(f"  ⚠️  线条图不存在，跳过：{icon_file} → {os.path.basename(line_icon_path)}")
                continue
            
            black_ratio = get_black_ratio(line_icon_path)
            if black_ratio >= 0.5:
                print(f"  ⚠️  线条图黑色占比过高（{black_ratio:.2f}≥0.5），跳过：{icon_file} → {os.path.basename(line_icon_path)}")
                to_delete.append((original_path, line_icon_path))
                total_removed += 1
                continue

            # 直接加载线条图（无需 Icon 类，直接用 PIL 打开）
            try:
                current_line_img = Image.open(line_icon_path)
            except Exception as e:
                print(f"  ❌ 加载线条图 {icon_file} 失败：{e}")
                continue
            
            # 与已保留的线条图对比相似度
            is_duplicate = False
            for kept_line_img, kept_original_path, kept_line_path in kept_line_imgs:
                # 直接用 IconFeatureProcessor 计算相似度
                # current_line_img.show()
                # kept_line_img.show()
                # time.sleep(5)  # 暂停以便查看图像
                similarity = processor.calculate_similarity(current_line_img, kept_line_img)
                if similarity >= DUPLICATE_SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    print(f"  🚫 发现重复：{icon_file} 与 {os.path.basename(kept_original_path)} 相似度={similarity:.3f}≥{DUPLICATE_SIMILARITY_THRESHOLD}")
                    to_delete.append((original_path, line_icon_path))
                    total_removed += 1
                    break
                else:
                    print(f"  ℹ️ 比较：{icon_file} 与 {os.path.basename(kept_original_path)} 相似度={similarity:.3f} < {DUPLICATE_SIMILARITY_THRESHOLD}")
            
            # 若不重复，加入已保留列表
            if not is_duplicate:
                kept_line_imgs.append((current_line_img, original_path, line_icon_path))
                print(f"  ✅ 保留图标：{icon_file}（无重复或相似度不达标）")
        
        # 执行删除操作
        for original_path, line_path in to_delete:
            try:
                if os.path.exists(original_path):
                    os.remove(original_path)
                    print(f"  🗑️ 删除原始图：{os.path.basename(original_path)}")
                if os.path.exists(line_path):
                    os.remove(line_path)
                    print(f"  🗑️ 删除线条图：{os.path.basename(line_path)}")
            except Exception as e:
                print(f"  ❌ 删除文件失败 {os.path.basename(original_path)}：{e}")
        
        # 更新哈希记录文件（删除重复图的哈希）
        hash_record_path = os.path.join(folder_path, ".icon_hashes")
        if os.path.exists(hash_record_path) and to_delete:
            # 读取保留的图标哈希
            kept_hashes = set()
            for _, kept_original_path, _ in kept_line_imgs:
                kept_img = Image.open(kept_original_path)
                kept_hash = hash(kept_img.tobytes())
                kept_hashes.add(str(kept_hash))
            
            # 重新写入哈希文件
            with open(hash_record_path, "w") as f:
                f.write("\n".join(kept_hashes))
            print(f"  ✏️ 更新哈希记录：{folder_path}/.icon_hashes")
    
    print(f"\n" + "-"*60)
    print(f"去重完成！共删除 {total_removed} 组重复图标（每组含原始图+线条图）")
    print("-"*60)

def auto_label_icons_by_gemini(prompt_folder_dict: Dict[str, dict], output_file: str = "prompt_targets.json") -> Dict[str, List[str]]:
    print("\n===== 开始Gemini自动标定 =====")
    engine = GeminiAutoLabelEngine()
    
    # 关键修改：从data字典中提取真正的prompt字符串（适配新格式）
    gemini_input = {}
    for folder_name, data in prompt_folder_dict.items():
        prompt = data["prompt"]  # 提取字典里的prompt字段（字符串类型，可哈希）
        folder_path = os.path.join(ICON_SAVE_ROOT, folder_name)
        gemini_input[prompt] = folder_path
    
    # 调用Gemini Engine批量标定（逻辑不变）
    final_label_mapping = engine.batch_judge_labels(gemini_input)
    
    # 核心修改1：更新prompt_folder_dict，填充correct_icons字段（适配新格式循环）
    updated_prompt_folder_dict = {}
    for folder_name, data in prompt_folder_dict.items():
        prompt = data["prompt"]  # 同样从字典提取prompt
        updated_prompt_folder_dict[folder_name] = {
            "prompt": prompt,
            "correct_icons": final_label_mapping.get(prompt, [])  # 关联该prompt的正确文件
        }
    
    # 核心修改2：覆盖保存prompt_folder_mapping.json（逻辑不变）
    with open(PROMPT_FOLDER_MAPPING, "w") as f:
        json.dump(updated_prompt_folder_dict, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 已更新 {PROMPT_FOLDER_MAPPING}，包含正确答案列表")
    
    # 保留原保存逻辑（可选）
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_label_mapping, f, ensure_ascii=False, indent=2)
    print(f"✅ 自动标定完成，标签结果已保存到：{output_file}")
    print(f"📊 标定统计：共处理{len(final_label_mapping)}个prompt")
    for prompt, icons in final_label_mapping.items():
        print(f"  - {prompt}：{len(icons)}个正确图标 → {icons}")
    
    return final_label_mapping

if __name__ == "__main__":
    from selenium import webdriver
    import time
    import traceback

    # 加载全局配置（需确保与原文件中Config部分一致）
    WEBSITE_URL = "http://127.0.0.1:5000/"
    ICON_SAVE_ROOT = "all_icons"
    REFRESH_COUNT = 20
    ICON_VISIBLE_TIMEOUT = 10

    driver = webdriver.Chrome()
    driver.get(WEBSITE_URL)
    driver.maximize_window()
    time.sleep(2)
    
    try:
        print("="*60)
        print("步骤1/4：开始采集图标和Prompt...")
        print("="*60)
        collected_prompts, all_unique_icons, prompt_folder_dict = collect_prompts_and_icons(driver)
        
        if not collected_prompts:
            print("❌ 未采集到任何Prompt！请检查网页结构或增加REFRESH_COUNT")
        elif not all_unique_icons:
            print("❌ 未采集到任何图标！请检查图标元素选择器")
        else:
            print(f"\n✅ 采集完成：共采集 {len(collected_prompts)} 个Prompt，{len(all_unique_icons)} 个唯一图标")
            
            # 步骤2/4：批量生成线条图
            process_icons_to_line_features()
            
            # 步骤3/4：自动去重（基于线条图相似度）
            remove_duplicate_icons()
            
            # 步骤4/4：调用Gemini自动标定（传递prompt_folder_dict参数）
            auto_label_icons_by_gemini(prompt_folder_dict)
    except Exception as e:
        print(f"\n❌ 流程执行失败：{e}")
        traceback.print_exc()
    finally:
        driver.quit()
        print("\n" + "="*60)
        print("浏览器已关闭，所有操作结束！")
        print("="*60)