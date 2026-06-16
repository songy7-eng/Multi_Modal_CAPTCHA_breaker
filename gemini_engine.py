#!/usr/bin/env python3
import os
import json
import base64
import requests
from typing import Dict, List, Tuple
import time
from PIL import Image
from io import BytesIO
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

GEMINI_API_KEY = "AIzaSyAIf8fO5uQas-s_RzXIiN-7F0tkXamUmmM"
GEMINI_API_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
API_RETRIES = 3
API_TIMEOUT = 30

class GeminiAutoLabelEngine:
    def __init__(self, method: str = "batch"):
        """
        Initialize Gemini Auto Label Engine
        
        Args:
            method: Labeling method, options: "batch" (batch processing) or "per_image" (single image processing)
        """
        self.label_cache_file = "gemini_label_mapping.json"
        self.method = method  # "batch" or "per_image"

    def set_method(self, method: str):
        """Set labeling method"""
        valid_methods = ["batch", "per_image"]
        if method not in valid_methods:
            raise ValueError(f"Method must be one of {valid_methods}")
        self.method = method
        print(f"🔧 Set labeling method to: {method}")

    def create_resilient_session(self):
        session = requests.Session()
        session.headers.update({
            "Connection": "keep-alive", 
            "Accept-Encoding": "gzip, deflate",
            "Content-Type": "application/json"
        })
        retry_strategy = Retry(
            total=API_RETRIES,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=5,
            pool_maxsize=5
        )
        session.mount("https://", adapter)
        return session

    def compress_image(self, image):
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    def image_to_base64(self, image):
        compressed_data = self.compress_image(image)
        return base64.b64encode(compressed_data).decode("utf-8")

    def validate_image(self, image, filename):
        """Validate if image is valid"""
        try:
            if image.mode != 'RGB':
                image = image.convert('RGB')
            width, height = image.size
            print(f"📊 Image {filename}: {width}x{height}, mode: {image.mode}")
            return image
        except Exception as e:
            print(f"❌ Image validation failed for {filename}: {e}")
            return None

    def load_cached_labels(self) -> Dict[str, List[str]]:
        if os.path.exists(self.label_cache_file):
            with open(self.label_cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def save_label_to_cache(self, prompt: str, correct_icon_filenames: List[str]):
        cached = self.load_cached_labels()
        cached[prompt] = correct_icon_filenames
        with open(self.label_cache_file, "w", encoding="utf-8") as f:
            json.dump(cached, f, ensure_ascii=False, indent=2)

    def get_all_original_icons(self, folder_path: str) -> List[Tuple[str, Image.Image]]:
        valid_extensions = (".png",)
        icon_list = []
        if not os.path.exists(folder_path):
            print(f"❌ Directory {folder_path} does not exist!")
            return icon_list
        if not os.path.isdir(folder_path):
            print(f"❌ {folder_path} is not a valid directory!")
            return icon_list
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(valid_extensions) and "water" not in filename.lower() and not filename.lower().endswith("_line.png"):
                file_path = os.path.join(folder_path, filename)
                try:
                    img = Image.open(file_path)
                    icon_list.append((filename, img))
                except Exception as e:
                    print(f"❌ Failed to open image {filename}: {e}")
        return icon_list

    def parse_gemini_response(self, response_data):
        """Parse Gemini response"""
        print(f"🔍 Starting to parse Gemini response...")
        
        if not response_data.get("candidates"):
            print("❌ No candidates in response")
            return None
        
        candidate = response_data["candidates"][0]
        print(f"🔍 Candidate keys: {candidate.keys()}")
        
        # Check finish reason
        if "finishReason" in candidate:
            finish_reason = candidate["finishReason"]
            print(f"🔍 Finish reason: {finish_reason}")
            if finish_reason in ["SAFETY", "RECITATION"]:
                print("❌ Content blocked by safety filters")
                return None
            elif finish_reason == "MAX_TOKENS":
                print("❌ Response truncated due to token limit")
        
        if "content" not in candidate:
            print("❌ No content in candidate")
            return None
        
        content = candidate["content"]
        print(f"🔍 Content keys: {content.keys()}")
        
        if "parts" not in content or not content["parts"]:
            print("❌ No parts in content")
            return None
        
        text = content["parts"][0].get("text", "").strip()
        print(f"🔍 Raw response text: '{text}'")
        
        if not text:
            print("❌ Empty response text")
            return None
        
        return text

    def judge_single_image(self, prompt: str, filename: str, image: Image.Image) -> bool:
        """
        Judge if a single image matches the prompt
        """
        print(f"🔍 Judging single image: {filename}")
        
        session = self.create_resilient_session()
        
        # 更严格的提示词，限制模型思考
        prompt_text = f"""Answer ONLY with "YES" or "NO": Does this image match "{prompt}"?"""
        
        parts = [
            {"text": prompt_text},
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": self.image_to_base64(image)
                }
            }
        ]

        payload = {
            "contents": [{"parts": parts}],
            "generation_config": {
                "temperature": 0.0,  # 更低的温度，减少随机性
                "max_output_tokens": 1000,  # 增加到50
                "top_p": 0.1,  # 更严格的top_p
                "top_k": 1,    # 最严格的top_k
            }
        }

        try:
            response = session.post(
                f"{GEMINI_API_ENDPOINT}?key={GEMINI_API_KEY}",
                json=payload,
                timeout=API_TIMEOUT
            )
            
            print(f"📡 Response status: {response.status_code}")
            
            if response.status_code != 200:
                print(f"❌ API Error for {filename}: {response.status_code}")
                print(f"❌ Response text: {response.text}")
                return False
            
            response_data = response.json()
            
            # 添加详细的响应日志
            print(f"🔍 Full response for {filename}:")
            print(json.dumps(response_data, indent=2))
            
        except Exception as e:
            print(f"❌ Request failed for {filename}: {type(e).__name__}: {e}")
            return False
        finally:
            session.close()

        # 解析响应
        text = self.parse_gemini_response(response_data)
        if text is None:
            return False
            
        # 更灵活的YES检查
        text_upper = text.upper().strip()
        if "YES" in text_upper or "TRUE" in text_upper or "1" in text_upper:
            print(f"✅ {filename} matches the prompt")
            return True
        elif "NO" in text_upper or "FALSE" in text_upper or "0" in text_upper:
            print(f"❌ {filename} does not match the prompt")
            return False
        else:
            print(f"⚠️  Unexpected response for {filename}: '{text}'")
            return False

    def judge_correct_icons_per_image(self, prompt: str, folder_path: str) -> List[str]:
        """
        Per-image processing mode: Ask separately for each image if it matches the prompt
        
        Args:
            prompt: The prompt
            folder_path: Image folder path
            
        Returns:
            List[str]: List of matching image filenames
        """
        # Check cache
        cached_labels = self.load_cached_labels()
        cache_key = f"{prompt}_per_image"
        if cache_key in cached_labels:
            print(f"✅ Loaded labeled results for {prompt} from cache (per_image method)")
            return cached_labels[cache_key]

        icon_list = self.get_all_original_icons(folder_path)
        if not icon_list:
            print(f"⚠️  No valid original images in directory {folder_path}")
            return []

        print(f"📋 Processing {len(icon_list)} images one by one for: {prompt}")

        correct_filenames = []
        total_images = len(icon_list)
        
        for i, (filename, img) in enumerate(icon_list, 1):
            print(f"\n📊 Processing image {i}/{total_images}: {filename}")
            
            # Validate image
            validated_img = self.validate_image(img, filename)
            if not validated_img:
                continue
                
            # Judge single image
            if self.judge_single_image(prompt, filename, validated_img):
                correct_filenames.append(filename)
            
            # Add delay to avoid frequent requests
            if i < total_images:
                time.sleep(0.5)

        print(f"✅ Correct images for '{prompt}': {correct_filenames}")
        self.save_label_to_cache(cache_key, correct_filenames)
        return correct_filenames

    def judge_correct_icons(self, prompt: str, folder_path: str) -> List[str]:
        """
        Batch processing mode: Ask once for all images which ones match the prompt
        
        Args:
            prompt: The prompt
            folder_path: Image folder path
            
        Returns:
            List[str]: List of matching image filenames
        """
        # Check cache
        cached_labels = self.load_cached_labels()
        if prompt in cached_labels:
            print(f"✅ Loaded labeled results for {prompt} from cache (batch method)")
            return cached_labels[prompt]

        icon_list = self.get_all_original_icons(folder_path)
        if not icon_list:
            print(f"⚠️  No valid original images in directory {folder_path}")
            return []

        print(f"📋 Files to process: {[filename for filename, _ in icon_list]}")

        # Validate all images
        validated_icons = []
        for filename, img in icon_list:
            validated_img = self.validate_image(img, filename)
            if validated_img:
                validated_icons.append((filename, validated_img))
        
        icon_list = validated_icons
        if not icon_list:
            print("❌ No valid images after validation")
            return []

        session = self.create_resilient_session()
        
        # Simplified prompt to reduce token usage
        prompt_text = f"""Select images matching: {prompt}
Files: {[filename for filename, _ in icon_list]}
Return only comma-separated filenames, no other text.
Answer:"""
    
        parts = [{"text": prompt_text}]
        
        for filename, img in icon_list:
            img_base64 = self.image_to_base64(img)
            print(f"📏 {filename}: {len(img_base64)} chars, size: {img.size}")
            parts.append({
                "inline_data": {
                    "mime_type": "image/png",
                    "data": img_base64
                }
            })

        payload = {
            "contents": [{"parts": parts}],
            "generation_config": {
                "temperature": 0.1,
                "max_output_tokens": 1000,  # Increased from 100 to 500
                "top_p": 0.8,
                "top_k": 40
            }
        }

        print(f"🚀 Sending request to Gemini API...")
        print(f"📡 API Endpoint: {GEMINI_API_ENDPOINT}")
        print(f"🔑 API Key: {GEMINI_API_KEY[:10]}...")
        
        try:
            response = session.post(
                f"{GEMINI_API_ENDPOINT}?key={GEMINI_API_KEY}",
                json=payload,
                timeout=API_TIMEOUT
            )
            
            print(f"📡 Response status: {response.status_code}")
            
            if response.status_code != 200:
                print(f"❌ API Error: {response.status_code}")
                print(f"❌ Response text: {response.text}")
                return []
            
            response_data = response.json()
            
        except Exception as e:
            print(f"❌ Request failed: {type(e).__name__}: {e}")
            return []
        finally:
            session.close()

        # Parse response
        text = self.parse_gemini_response(response_data)
        if text is None:
            return []
            
        # Parse filenames
        existing_filenames = [name for name, _ in icon_list]
        correct_filenames = []
        
        # Try multiple separators
        separators = [',', '，', ' ', ';', '；', '\n']
        for sep in separators:
            if sep in text:
                names = text.split(sep)
                for name in names:
                    name = name.strip()
                    # Remove possible quotes and other symbols
                    name = name.strip('"\'`().')
                    if name and name in existing_filenames:
                        if name not in correct_filenames:
                            correct_filenames.append(name)
                            print(f"✅ Found matching filename: {name}")
        
        # If no separator found, try direct match
        if not correct_filenames and text in existing_filenames:
            correct_filenames.append(text)
            print(f"✅ Direct match: {text}")

        print(f"✅ Final results for '{prompt}': {correct_filenames}")
        self.save_label_to_cache(prompt, correct_filenames)
        return correct_filenames

    def judge_correct_icons_wrapper(self, prompt: str, folder_path: str) -> List[str]:
        """
        Wrapper method: Call the corresponding implementation based on current method setting
        
        Args:
            prompt: The prompt
            folder_path: Image folder path
            
        Returns:
            List[str]: List of matching image filenames
        """
        if self.method == "per_image":
            return self.judge_correct_icons_per_image(prompt, folder_path)
        else:  # batch
            return self.judge_correct_icons(prompt, folder_path)

    def batch_judge_labels(self, prompt_folder_dict: Dict[str, str]) -> Dict[str, List[str]]:
        """
        Batch process multiple prompts and folders
        
        Args:
            prompt_folder_dict: Mapping of prompts to folder paths
            
        Returns:
            Dict[str, List[str]]: Mapping of each prompt to its matching filenames
        """
        final_label_mapping = {}
        for prompt, folder_path in prompt_folder_dict.items():
            print(f"\n{'='*50}")
            print(f"🔍 Processing: {prompt}")
            print(f"📁 Folder: {folder_path}")
            print(f"🔧 Method: {self.method}")
            print(f"{'='*50}")
            correct_filenames = self.judge_correct_icons_wrapper(prompt, folder_path)
            final_label_mapping[prompt] = correct_filenames
            time.sleep(1)  # Avoid frequent requests
        return final_label_mapping

if __name__ == "__main__":
    # Test both methods
    test_prompt_folder = {
        "catch all the cold items": "./all_icons/90164257/"
    }
    
    print("🧪 Testing batch processing method:")
    engine_batch = GeminiAutoLabelEngine(method="batch")
    labels_batch = engine_batch.batch_judge_labels(test_prompt_folder)
    print(f"\n🎯 Batch processing results: {labels_batch}")
    
    print("\n" + "="*60)
    
    print("🧪 Testing per-image processing method:")
    engine_per_image = GeminiAutoLabelEngine(method="per_image")
    labels_per_image = engine_per_image.batch_judge_labels(test_prompt_folder)
    print(f"\n🎯 Per-image processing results: {labels_per_image}")
    
    # Compare results
    print("\n📊 Results comparison:")
    for prompt in test_prompt_folder.keys():
        batch_result = labels_batch.get(prompt, [])
        per_image_result = labels_per_image.get(prompt, [])
        print(f"Prompt: {prompt}")
        print(f"  Batch processing: {batch_result}")
        print(f"  Per-image processing: {per_image_result}")
        print(f"  Results match: {set(batch_result) == set(per_image_result)}")