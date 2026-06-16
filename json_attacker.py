#!/usr/bin/env python3
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from PIL import Image
from io import BytesIO
import time
import json
import os
import hashlib
import base64
import requests
import random
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ----------------------
# Configuration
# ----------------------
RUN_MODE = "JSON"  # Options: "GEMINI", "JSON"
GEMINI_API_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
GEMINI_API_KEY = "AIzaSyAIf8fO5uQas-s_RzXIiN-7F0tkXamUmmM"
AI_CONFIDENCE_THRESHOLD = 0.8
API_RETRIES = 1
API_TIMEOUT = 10
API_DELAY = 3
LOOP_DELAY = 5
SIMILARITY_THRESHOLD = 0.7  # Icon similarity threshold
FALLBACK_TIMEOUT = 5  # Seconds before falling back to random mode

# Import IconFeatureProcessor
try:
    from icon_feature_processor import IconFeatureProcessor
    icon_processor = IconFeatureProcessor(similarity_threshold=SIMILARITY_THRESHOLD)
except ImportError as e:
    print(f"Warning: Could not import IconFeatureProcessor: {e}")
    icon_processor = None

# ======================================================
#          ALERT HANDLER
# ======================================================
def handle_alert(driver):
    try:
        alert = driver.switch_to.alert
        print("[!] ALERT detected:", alert.text)
        alert.accept()
        time.sleep(0.5)
        return True
    except NoAlertPresentException:
        return False


# ----------------------
# Resilient Session (Connection Reuse + Compression)
# ----------------------
def create_resilient_session():
    session = requests.Session()
    session.headers.update({"Connection": "keep-alive", "Accept-Encoding": "gzip, deflate"})
    retry_strategy = Retry(
        total=API_RETRIES,
        backoff_factor=1,
        status_forcelist=[429, 503],
        allowed_methods=["POST"]
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=5,
        pool_maxsize=5
    )
    session.mount("https://", adapter)
    return session

# ----------------------
# Image Compression (Reduce Base64 Size)
# ----------------------
def compress_image(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG", quality=80, optimize=True)
    return buffer.getvalue()

def image_to_base64(image):
    compressed_data = compress_image(image)
    return base64.b64encode(compressed_data).decode("utf-8")

# ----------------------
# JSON Mode Functions
# ----------------------
def load_prompt_folder_mapping():
    """Load prompt to folder mapping and correct icons"""
    if not os.path.exists("prompt_folder_mapping.json"):
        print("Error: 'prompt_folder_mapping.json' not found!")
        return None
    
    try:
        with open("prompt_folder_mapping.json", "r") as f:
            data = json.load(f)
        
        # Convert to prompt -> correct_icons mapping
        prompt_mapping = {}
        for folder_id, folder_data in data.items():
            prompt = folder_data.get("prompt", "").lower()
            correct_icons = folder_data.get("correct_icons", [])
            prompt_mapping[prompt] = {
                "folder_id": folder_id,
                "correct_icons": correct_icons
            }
        
        print(f"Loaded {len(prompt_mapping)} prompts from JSON")
        return prompt_mapping
    
    except Exception as e:
        print(f"Error loading prompt mapping: {e}")
        return None

def load_correct_icons_images(folder_id, correct_icon_names):
    """Load the correct icon images from the folder"""
    folder_path = os.path.join("all_icons", folder_id)
    correct_icons = []
    
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        return correct_icons
    
    for icon_name in correct_icon_names:
        icon_path = os.path.join(folder_path, icon_name)
        if os.path.exists(icon_path):
            try:
                icon_img = Image.open(icon_path).convert("RGB")
                correct_icons.append({
                    "name": icon_name,
                    "image": icon_img
                })
                print(f"Loaded correct icon: {icon_name}")
            except Exception as e:
                print(f"Failed to load icon {icon_name}: {e}")
        else:
            print(f"Icon file not found: {icon_path}")
    
    return correct_icons

def find_matching_icons_json(driver, correct_icons_data):
    """Find icons on page that match the correct icons using feature matching"""
    if icon_processor is None:
        print("IconFeatureProcessor not available")
        return []
    
    falling_icons = get_falling_icons(driver)
    matching_icons = []
    
    print(f"Comparing {len(falling_icons)} falling icons with {len(correct_icons_data)} correct icons")
    
    for falling_icon in falling_icons:
        falling_img = falling_icon["image"]
        
        # Compare with each correct icon
        for correct_icon in correct_icons_data:
            similarity = icon_processor.calculate_similarity(falling_img, correct_icon["image"])
            
            if similarity >= SIMILARITY_THRESHOLD:
                print(f"Match found: {correct_icon['name']} (similarity: {similarity:.3f})")
                matching_icons.append({
                    "type": "json_match",
                    "element": falling_icon["element"],
                    "id": falling_icon["id"],
                    "similarity": similarity,
                    "matched_icon": correct_icon["name"]
                })
                break  # Stop comparing once a match is found
    
    return matching_icons

def drag_random_icons(driver, count):
    """Drag random icons to the basket"""
    falling_icons = get_falling_icons(driver)
    
    if not falling_icons:
        print("No icons found to drag")
        return 0
    
    # Randomly select icons
    selected_icons = random.sample(falling_icons, min(count, len(falling_icons)))
    successful_drags = 0
    
    for icon in selected_icons:
        if drag_to_basket(driver, icon["element"]):
            successful_drags += 1
            print(f"Randomly dragged icon {successful_drags}")
    
    return successful_drags

def get_required_count(driver):
    """Extract required icon count from puzzle-data script tag"""
    try:
        script_element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.ID, "puzzle-data"))
        )
        json_text = script_element.get_attribute("textContent")
        puzzle_data = json.loads(json_text)
        required_count = puzzle_data.get("required_count", 3)  # Default to 3 if not found
        print(puzzle_data)
        print(f"Required icon count: {required_count}")
        return required_count
    except Exception as e:
        print(f"Warning: Failed to get required count, using default 3 - {e}")
        return 3

# ----------------------
# Basic Function: Load Prompt Mapping (for backward compatibility)
# ----------------------
def load_prompt_mapping():
    """Legacy function for backward compatibility"""
    return {}  # We'll use the new prompt_folder_mapping instead

PROMPT_TARGETS = load_prompt_mapping() if RUN_MODE == "JSON" else {}

# ----------------------
# Gemini API Call (Optimized Prompt + No Invalid Fields)
# ----------------------
def gemini_judge_icon(prompt, icon_image):
    start_time = time.time()
    session = create_resilient_session()
    try:
        prompt_text = f"Does this image match '{prompt}'? Reply ONLY with a number 0-1 (e.g., 0.9)."
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt_text},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": image_to_base64(icon_image)
                            }
                        }
                    ]
                }
            ]
        }

        response = session.post(
            GEMINI_API_ENDPOINT,
            json=payload,
            headers={"x-goog-api-key": GEMINI_API_KEY},
            timeout=API_TIMEOUT
        )
        response.raise_for_status()

        response_data = response.json()
        if "candidates" not in response_data or len(response_data["candidates"]) == 0:
            print("Warning: API returned no 'candidates' field")
            return False
        
        confidence_text = response_data["candidates"][0]["content"]["parts"][0]["text"].strip()
        confidence = float(confidence_text) if confidence_text.replace(".", "").isdigit() else 0.0
        elapsed_time = round(time.time() - start_time, 2)
        print(f"Gemini Confidence for prompt '{prompt}': {confidence} | Time taken: {elapsed_time}s")
        return confidence >= AI_CONFIDENCE_THRESHOLD

    except requests.exceptions.HTTPError as e:
        elapsed_time = round(time.time() - start_time, 2)
        if "429" in str(e):
            print(f"Warning: API Rate Limit Hit - Waiting 5s before retrying... | Time taken: {elapsed_time}s")
            time.sleep(5)
        print(f"Warning: Gemini API HTTP Error - {e} | Time taken: {elapsed_time}s")
        return False
    except Exception as e:
        elapsed_time = round(time.time() - start_time, 2)
        print(f"Warning: Gemini API Call Failed - {e} | Time taken: {elapsed_time}s")
        return False
    finally:
        session.close()

# ----------------------
# Function: Get Visible Falling Icons
# ----------------------
def get_falling_icons(driver):
    icons = []
    try:
        stage_element = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.ID, "captcha-stage"))
        )
        icon_elements = WebDriverWait(stage_element, 3).until(
            EC.presence_of_all_elements_located((By.CLASS_NAME, "falling-icon"))
        )

        for icon in icon_elements:
            if not EC.visibility_of(icon):
                continue
            icon_screenshot = icon.screenshot_as_png
            icon_image = Image.open(BytesIO(icon_screenshot)).convert("RGB")
            icon_id = hashlib.md5(icon_image.tobytes()).hexdigest()
            icons.append({"image": icon_image, "element": icon, "id": icon_id})
    except Exception as e:
        print(f"Warning: Failed to collect falling icons - {e}")
    return icons

# ----------------------
# Function: Retrieve Prompt from Page
# ----------------------
def get_question(driver):
    try:
        prompt_element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.ID, "prompt"))
        )
        return prompt_element.text.strip()
    except Exception as e:
        print(f"Warning: Failed to retrieve prompt - {e}")
        return None

# ----------------------
# Function: Find Matching Icons
# ----------------------
def find_answer_icons(driver, current_prompt, prompt_mapping=None, correct_icons_data=None):
    all_icons = get_falling_icons(driver)
    answer_icons = []
    
    if RUN_MODE == "GEMINI":
        for icon in all_icons[:3]:  # Limit to 3 icons for performance
            if gemini_judge_icon(current_prompt, icon["image"]):
                answer_icons.append({"type": "ai_judged_match", "element": icon, "id": icon["id"]})
            time.sleep(API_DELAY)
    
    elif RUN_MODE == "JSON" and prompt_mapping and correct_icons_data:
        # Use JSON mode with feature matching
        answer_icons = find_matching_icons_json(driver, correct_icons_data)
    
    return answer_icons

# ----------------------
# Function: Drag Icon to Basket
# ----------------------
def drag_to_basket(driver, icon_element):
    try:
        basket_element = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.ID, "basket"))
        )
        ActionChains(driver).drag_and_drop(icon_element, basket_element).perform()
        time.sleep(0.5)
        return True
    except Exception as e:
        print(f"Warning: Failed to drag icon to basket - {e}")
        return False

# ----------------------
# IFRAME HANDLING FUNCTIONS (IMPROVED)
# ----------------------
def switch_to_puzzle_iframe(driver):
    """Switch to the puzzle captcha iframe"""
    try:
        # Wait for iframe to be present and switch to it
        iframe = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.XPATH, "//iframe[contains(@src, 'Captcha/Puzzle')]"))
        )
        driver.switch_to.frame(iframe)
        print("[+] Successfully switched to puzzle captcha iframe")
        return True
    except Exception as e:
        print(f"[-] Failed to switch to puzzle iframe: {e}")
        return False

def switch_to_default_content(driver):
    """Switch back to default content with alert handling"""
    try:
        # First check if there's an alert and handle it
        try:
            alert = driver.switch_to.alert
            alert_text = alert.text
            print(f"[!] Alert detected while switching to default content: {alert_text}")
            
            if "Puzzle verification failed" in alert_text:
                print("[-] PUZZLE VERIFICATION FAILED - Captcha was not solved correctly")
                alert.accept()
                # Return a special value to indicate failure
                return "failed"
            else:
                print("[+] Unknown alert, accepting it")
                alert.accept()
        except:
            # No alert present, continue normally
            pass
        
        # Switch to default content
        driver.switch_to.default_content()
        print("[+] Switched back to default content")
        return "success"
        
    except Exception as e:
        print(f"[-] Failed to switch to default content: {e}")
        return "error"

# ----------------------
# DIAGNOSTIC FUNCTION
# ----------------------
def diagnose_puzzle_captcha(driver):
    """Diagnose puzzle captcha state and find elements"""
    print("\n[+] DIAGNOSING PUZZLE CAPTCHA...")
    
    # Check current page URL
    print(f"[+] Current URL: {driver.current_url}")
    
    # Check page title
    print(f"[+] Page title: {driver.title}")
    
    # Check for iframes
    iframes = driver.find_elements(By.TAG_NAME, "iframe")
    print(f"[+] Found {len(iframes)} iframe(s) on page")
    
    for i, iframe in enumerate(iframes):
        print(f"    Iframe {i}: src={iframe.get_attribute('src')}")
    
    # Check for common puzzle captcha elements
    selectors_to_check = [
        ".puzzle-captcha",
        "#puzzleCaptcha", 
        ".slider-captcha",
        "#sliderCaptcha",
        ".geetest_holder",
        ".captcha-container",
        "[class*='puzzle']",
        "[class*='captcha']",
        "[id*='puzzle']",
        "[id*='captcha']",
        "#prompt",
        "#captcha-stage",
        "#basket",
        ".falling-icon"
    ]
    
    found_elements = []
    for selector in selectors_to_check:
        try:
            elements = driver.find_elements(By.CSS_SELECTOR, selector)
            if elements:
                found_elements.append((selector, elements))
                print(f"[+] Found {len(elements)} element(s) with selector '{selector}'")
                for i, element in enumerate(elements):
                    print(f"    Element {i}: tag={element.tag_name}, id={element.get_attribute('id')}, class={element.get_attribute('class')}")
        except Exception as e:
            print(f"    Error checking selector '{selector}': {e}")
    
    # Check for any script tags containing captcha data
    script_elements = driver.find_elements(By.TAG_NAME, "script")
    captcha_scripts = []
    for script in script_elements:
        script_content = script.get_attribute("innerHTML")
        if script_content and any(keyword in script_content.lower() for keyword in ["captcha", "puzzle", "verify"]):
            captcha_scripts.append(script)
    
    print(f"[+] Found {len(captcha_scripts)} script(s) containing captcha keywords")
    
    # Screenshot current page
    driver.save_screenshot("puzzle_diagnosis.png")
    print("[+] Screenshot saved as 'puzzle_diagnosis.png'")
    
    # Save page HTML for analysis
    with open("page_source.html", "w", encoding="utf-8") as f:
        f.write(driver.page_source)
    print("[+] Page source saved as 'page_source.html'")
    
    if not found_elements:
        print("[-] No puzzle captcha elements found on current page")
        return False
    
    return True

# ----------------------
# Main Puzzle Solver Function (IMPROVED)
# ----------------------
def solve_puzzle_captcha(driver):
    """
    Main puzzle captcha solver function, accepts existing driver instance
    Returns: True if successful, False if failed, "retry" if should retry
    """
    print(f"Current Run Mode: {RUN_MODE}")
    
    if RUN_MODE == "GEMINI" and (not GEMINI_API_ENDPOINT or not GEMINI_API_KEY):
        print("Error: GEMINI mode requires API endpoint and key!")
        return False
    
    if RUN_MODE == "JSON":
        if icon_processor is None:
            print("Error: JSON mode requires IconFeatureProcessor!")
            return False
        
        prompt_mapping = load_prompt_folder_mapping()
        if not prompt_mapping:
            print("Error: No valid prompt mapping found!")
            return False

    # Switch to the puzzle iframe
    if not switch_to_puzzle_iframe(driver):
        print("[-] Cannot proceed without puzzle iframe")
        return False

    try:
        # Check if we're on the correct page, if no puzzle captcha elements, return
        try:
            # Wait for puzzle captcha related elements to appear
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.ID, "prompt"))
            )
        except:
            print("Warning: No puzzle captcha elements found in iframe")
            return False

        # Get current prompt and required count
        current_prompt = get_question(driver)
        if not current_prompt:
            print("Error: Could not detect prompt!")
            return False
        
        required_count = get_required_count(driver)
        
        print(f"Current Puzzle Prompt: {current_prompt}")
        print(f"Required Icon Count: {required_count}")
        
        # Initialize variables
        dragged_ids = set()
        timeout = time.time() + 90
        successful_drags = 0
        use_random_mode = False
        fallback_triggered = False
        correct_icons_data = None
        
        # Determine mode based on prompt mapping
        if RUN_MODE == "JSON":
            current_prompt_lower = current_prompt.lower()
            
            if (current_prompt_lower in prompt_mapping and 
                prompt_mapping[current_prompt_lower]["correct_icons"]):
                # Use JSON mode with valid prompt and correct icons
                folder_data = prompt_mapping[current_prompt_lower]
                correct_icons_data = load_correct_icons_images(
                    folder_data["folder_id"], 
                    folder_data["correct_icons"]
                )
                expected_count = min(len(folder_data["correct_icons"]), required_count)
                print(f"JSON mode: Expected to drag {expected_count} icons")
                
                # Set fallback timer for JSON mode
                fallback_time = time.time() + FALLBACK_TIMEOUT
            else:
                # Use random mode for unknown prompts or prompts without correct icons
                use_random_mode = True
                expected_count = required_count
                print(f"Random mode: Will drag {expected_count} random icons")
        else:
            # Gemini mode
            expected_count = required_count
            print(f"Gemini mode: Using AI to identify matching icons, target: {expected_count}")

        print("Starting icon detection and drag...")

        while time.time() < timeout and successful_drags < expected_count:
            # Check if we need to fall back to random mode in JSON
            if (RUN_MODE == "JSON" and not use_random_mode and correct_icons_data and 
                time.time() > fallback_time and successful_drags < expected_count and not fallback_triggered):
                print(f"Fallback: {FALLBACK_TIMEOUT}s passed but only {successful_drags}/{expected_count} icons dragged")
                print("Switching to random mode for remaining icons")
                use_random_mode = True
                fallback_triggered = True
            
            if RUN_MODE == "JSON" and use_random_mode:
                # Random mode: drag random icons
                remaining = expected_count - successful_drags
                if remaining > 0:
                    successful_drags += drag_random_icons(driver, remaining)
                    
            elif RUN_MODE == "JSON" and correct_icons_data:
                # JSON mode with valid prompt
                matching_icons = find_matching_icons_json(driver, correct_icons_data)
                
                for icon in matching_icons:
                    if icon["id"] not in dragged_ids and successful_drags < expected_count:
                        print(f"Dragging matching icon (ID: {icon['id']}, Type: {icon['type']})")
                        if drag_to_basket(driver, icon["element"]):
                            dragged_ids.add(icon["id"])
                            successful_drags += 1
                            print(f"Successfully dragged icon {successful_drags}")
                    
            elif RUN_MODE == "GEMINI":
                # Gemini mode
                matching_icons = find_answer_icons(driver, current_prompt)
                
                for icon in matching_icons:
                    if icon["id"] not in dragged_ids and successful_drags < expected_count:
                        print(f"Dragging AI-matched icon (ID: {icon['id']}, Type: {icon['type']})")
                        if drag_to_basket(driver, icon["element"]):
                            dragged_ids.add(icon["id"])
                            successful_drags += 1
                            print(f"Successfully dragged icon {successful_drags}")
            
            # Check if we've reached the required count
            if successful_drags >= expected_count:
                print(f"Reached required count of {expected_count} icons!")
                break
                
            time.sleep(LOOP_DELAY)

        # Wait a moment for the puzzle to process
        print("Waiting for puzzle verification...")
        time.sleep(3)
        
        # Check if puzzle was successful by looking for failure indicators
        try:
            # Check for failure message or enabled submit button
            success_indicators = [
                "//*[contains(text(), 'failed')]",
                "//*[contains(text(), 'try again')]"
            ]
            
            for indicator in success_indicators:
                try:
                    elements = driver.find_elements(By.XPATH, indicator)
                    if elements:
                        print("[+] Puzzle verification failed!")
                        return False
                except:
                    pass
                    
        except Exception as e:
            print(f"Warning: Error checking failed indicators: {e}")

        print(f"Puzzle task completed! Successfully dragged {successful_drags} icons.")

        
        # If alert shows -> incorrect -> retry
        if handle_alert(driver):
            print("[!] Incorrect answer -> retrying...\n")
            time.sleep(2)
            return False

        # No alert -> solved
        print("[+] PUZZLE CAPTCHA solved successfully!")
        return True
        
        # We'll determine the actual success in the finally block when switching back
        # return successful_drags >= expected_count

    except Exception as e:
        print(f"[!] Error in puzzle captcha solver: {e}")
        return False
    finally:
        # Always switch back to default content and check for alerts
        switch_result = switch_to_default_content(driver)
        
        # If we got a "failed" result from switch, it means puzzle verification failed
        if switch_result == "failed":
            print("[-] Puzzle verification failed - returning False")
            return False
        elif switch_result == "success":
            print("[+] Successfully switched back without errors")
            # We'll trust the return value from the try block
            pass

# ----------------------
# Standalone Execution (for backward compatibility)
# ----------------------
if __name__ == "__main__":
    print(f"Current Run Mode: {RUN_MODE}")
    
    if RUN_MODE == "GEMINI" and (not GEMINI_API_ENDPOINT or not GEMINI_API_KEY):
        print("Error: GEMINI mode requires API endpoint and key!")
        exit()
    
    if RUN_MODE == "JSON":
        if icon_processor is None:
            print("Error: JSON mode requires IconFeatureProcessor!")
            exit()
        
        prompt_mapping = load_prompt_folder_mapping()
        if not prompt_mapping:
            print("Error: No valid prompt mapping found!")
            exit()

    driver = webdriver.Chrome()
    driver.get("http://127.0.0.1:5000/")
    driver.maximize_window()
    time.sleep(3)

    # Use the same function
    success = solve_puzzle_captcha(driver)
    
    if success:
        print("Puzzle CAPTCHA solved successfully!")
    else:
        print("Failed to solve puzzle CAPTCHA")
    
    print("Browser will remain open. You can close it manually when done.")
    input("Press Enter to close the browser and exit the program...")
    driver.quit()