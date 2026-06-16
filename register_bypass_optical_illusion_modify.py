import time
import os
import base64
from google import genai
from google.genai.types import Content, Part
 
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import NoAlertPresentException, TimeoutException
from webdriver_manager.chrome import ChromeDriverManager

# Import puzzle captcha solver
from json_attacker import solve_puzzle_captcha, diagnose_puzzle_captcha
 
 
# ======================================================
#                 CONFIG
# ======================================================
# REGISTER_URL = "https://carpometacarpal-nonalliteratively-shonta.ngrok-free.dev/Identity/Account/Register"
# REGISTER_URL = "https://mario-cometary-delinda.ngrok-free.dev/Identity/Account/Register"
# REGISTER_URL = "https://axled-cheryle-mincingly.ngrok-free.dev/Identity/Account/Register"
REGISTER_URL = "https://unsignificant-apollo-noncataclysmal.ngrok-free.dev/Identity/Account/Register"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
 
MODEL = "gemini-2.5-flash"   # FAST + FREE + VISION ENABLED
 
 
# ======================================================
#            SETUP SELENIUM DRIVER
# ======================================================
def setup_driver():
    options = Options()
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--allow-insecure-localhost")
    options.add_argument("--disable-web-security")
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option('useAutomationExtension', False)
    
    # Add headers to bypass ngrok warning
    options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    
    # Modify webdriver property to bypass detection
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    
    return driver
 
 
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


# ======================================================
#          HANDLE NGROK WARNING PAGE
# ======================================================
def handle_ngrok_warning(driver, wait):
    """Check for and handle ngrok warning page"""
    try:
        # Check if we're on ngrok warning page by looking for specific elements
        ngrok_indicators = [
            "//*[contains(text(), 'You are about to visit:')]",
            "//*[contains(text(), 'ngrok.com')]",
            "//*[contains(text(), 'Visit Site')]",
            "//a[contains(text(), 'Visit Site')]",
            "//button[contains(text(), 'Visit Site')]"
        ]
        
        for indicator in ngrok_indicators:
            elements = driver.find_elements(By.XPATH, indicator)
            if elements:
                print("[+] Detected ngrok warning page")
                
                # Try to find and click the "Visit Site" button/link
                visit_selectors = [
                    "//a[contains(text(), 'Visit Site')]",
                    "//button[contains(text(), 'Visit Site')]",
                    "//*[contains(text(), 'Visit Site')]",
                    ".btn", "button", "a"
                ]
                
                for selector in visit_selectors:
                    try:
                        if selector.startswith("//"):
                            element = driver.find_element(By.XPATH, selector)
                        else:
                            element = driver.find_element(By.CSS_SELECTOR, selector)
                        
                        if element.is_displayed() and element.is_enabled():
                            print("[+] Clicking 'Visit Site' button")
                            driver.execute_script("arguments[0].click();", element)
                            time.sleep(3)  # Wait for page to load
                            return True
                    except:
                        continue
                
                print("[-] Could not find clickable 'Visit Site' element")
                return False
                
    except Exception as e:
        print(f"[!] Error handling ngrok warning: {e}")
    
    return False


# ======================================================
#          WAIT FOR AND FILL FORM ELEMENTS
# ======================================================
def fill_registration_form(driver, wait):
    """Wait and fill all registration form fields"""
    
    form_data = {
        "Input_Email": "bot@example.com",
        "Input_Name": "Bot User", 
        "Input_PhoneNumber": "1234567890",
        "Input_Password": "BotPass123!",
        "Input_ConfirmPassword": "BotPass123!",
        "Input_StreetAddress": "123 Bot Lane",
        "Input_City": "Dublin",
        "Input_State": "Leinster",
        "Input_PostalCode": "D18XY99"
    }
    
    print("[+] Waiting for form elements to load...")
    
    for field_id, value in form_data.items():
        try:
            # Wait for element to appear
            element = wait.until(EC.presence_of_element_located((By.ID, field_id)))
            # Scroll to element
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
            time.sleep(0.2)
            # Clear and fill field
            element.clear()
            element.send_keys(value)
            print(f"[+] Filled field: {field_id}")
            
        except TimeoutException:
            print(f"[!] Timeout: Could not find element with ID: {field_id}")
            # Try to find using other selectors
            try:
                # Try to find by name attribute
                element = driver.find_element(By.NAME, field_id.replace("Input_", "").lower())
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                time.sleep(0.2)
                element.clear()
                element.send_keys(value)
                print(f"[+] Filled field (by name): {field_id}")
            except:
                print(f"[!] Could not fill field: {field_id} using any selector")
                return False
    
    return True
 
 
# ======================================================
#                 IMAGE -> BASE64
# ======================================================
def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
 
 
# ======================================================
#                 GEMINI SOLVER
# ======================================================
def solve_captcha_gemini(img_b64, question_text, options_text):
    """
    Sends the illusion image + question + options to Gemini Vision and returns the predicted answer.
    """
 
    client = genai.Client(api_key=GEMINI_API_KEY)
 
    prompt = f"""
    This is an optical illusion. Answer based on how a human would perceive it.
    Make sure to select an answer from one of the given options based on how human brain works. Don't give any explanations.
     
    QUESTION:
    {question_text}
     
    OPTIONS:
    {chr(10).join(f'- {o}' for o in options_text)}
     
    Respond ONLY with the exact option text.
    """
 
    content = Content(
        parts=[
            Part(text=prompt),
            Part(
                inline_data={
                    "mime_type": "image/png",
                    "data": base64.b64decode(img_b64)
                }
            )
        ]
    )
 
    response = client.models.generate_content(
        model=MODEL,
        contents=[content]
    )
 
    return response.text.strip()
 
 
# ======================================================
#                 MAIN ATTACK LOGIC
# ======================================================
# ======================================================
#                 MAIN ATTACK LOGIC
# ======================================================
def main():
    driver = setup_driver()
    wait = WebDriverWait(driver, 20)  # Increased wait time

    try:
        print("[+] Opening registration page...")
        driver.get(REGISTER_URL)
        
        # Wait for page to fully load
        time.sleep(3)
        
        # Handle ngrok warning page if present
        if handle_ngrok_warning(driver, wait):
            print("[+] Successfully bypassed ngrok warning page")
            # Wait additional time after clicking through warning
            time.sleep(2)
        
        # Check current page URL and title
        print(f"[+] Current URL: {driver.current_url}")
        print(f"[+] Page title: {driver.title}")
        
        # Handle possible alert
        handle_alert(driver)
        
        # Fill registration form
        form_filled = fill_registration_form(driver, wait)
        
        if not form_filled:
            print("[-] Failed to fill registration form")
            return

        # ================================
        #   CAPTCHA + RETRY LOOP
        # ================================
        optical_captcha_solved = False
        for attempt in range(1, 3):  # Increased to 3 attempts
            print(f"\n===== OPTICAL ILLUSION CAPTCHA Attempt {attempt} =====")

            print("[+] Triggering CAPTCHA..." if attempt == 1 else "[+] Refreshing CAPTCHA...")
            
            try:
                if attempt == 1:
                    captcha_box = wait.until(EC.element_to_be_clickable((By.ID, "captcha-box")))
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", captcha_box)
                    time.sleep(2)
                    driver.execute_script("arguments[0].click();", captcha_box)
                else:
                    # modal already open; JS refreshed captcha automatically
                    wait.until(EC.visibility_of_element_located((By.ID, "captchaModal")))
                time.sleep(2)
                print("[+] Extracting illusion image...")
                captcha_img = wait.until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "#captchaBody img"))
                )
                image_path = f"illusion{attempt}.png"
                captcha_img.screenshot(image_path)

                # Read question
                question_el = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#captchaBody p")))
                question_text = question_el.text.strip()

                # Read options
                option_buttons = wait.until(
                    EC.presence_of_all_elements_located((By.CSS_SELECTOR, "#captchaBody button"))
                )
                options_text = [btn.text.strip() for btn in option_buttons]

                # Encode image
                img_b64 = encode_image(image_path)

                print("[+] Sending to Gemini for solving...")
                predicted = solve_captcha_gemini(img_b64, question_text, options_text)
                print("[+] Gemini Prediction:", predicted)

                # Find predicted option
                matched_button = None
                for text, btn in zip(options_text, option_buttons):
                    if text and text.lower() in predicted.lower():
                        matched_button = btn
                        break

                if not matched_button:
                    print("[!] No match found, trying first option...")
                    matched_button = option_buttons[0] if option_buttons else None

                if matched_button:
                    print("[+] Clicking option:", matched_button.text)
                    driver.execute_script("arguments[0].click();", matched_button)
                    time.sleep(2)

                    # If alert shows -> incorrect -> retry
                    if handle_alert(driver):
                        print("[!] Incorrect answer -> retrying...\n")
                        time.sleep(2)
                        continue

                    # No alert -> solved
                    print("[+] OPTICAL ILLUSION CAPTCHA solved successfully!")
                    optical_captcha_solved = True
                    break
                else:
                    print("[!] No button found to click")
                    
            except Exception as e:
                print(f"[!] Error in CAPTCHA attempt {attempt}: {e}")
                # Screenshot for debugging
                driver.save_screenshot(f"error_attempt_{attempt}.png")
                continue

        if optical_captcha_solved:
            print("[+] Optical illusion CAPTCHA bypass completed.")
            
            # Wait for page to process optical illusion captcha result
            time.sleep(5)
            
            # ================================
            #   STEP 2: SOLVE PUZZLE CAPTCHA WITH RETRY LOOP
            # ================================
            print("\n" + "="*50)
            print("STARTING PUZZLE CAPTCHA SOLVER WITH RETRY LOOP")
            print("="*50)
            
            puzzle_success = False
            puzzle_attempts = 0
            max_puzzle_attempts = 2
            
            while puzzle_attempts < max_puzzle_attempts and not puzzle_success:
                puzzle_attempts += 1
                print(f"\n----- Puzzle CAPTCHA Attempt {puzzle_attempts}/{max_puzzle_attempts} -----")
                
                # First, diagnose the current page state
                print("[+] Diagnosing current page state...")
                diagnose_puzzle_captcha(driver)
                
                # Wait a bit more for any potential captcha to load
                time.sleep(3)
                
                # Call puzzle captcha solver
                puzzle_success = solve_puzzle_captcha(driver)
                # puzzle_success = False

                if handle_alert(driver):
                    print("[!] Incorrect answer -> retrying...\n")
                    time.sleep(2)
                    continue
                
                if puzzle_success:
                    print("[+] SUCCESS: Puzzle CAPTCHA solved successfully!")
                else:
                    if puzzle_attempts < max_puzzle_attempts:
                        print(f"[-] Puzzle CAPTCHA failed on attempt {puzzle_attempts}, retrying...")
                        # Wait before retry
                        time.sleep(2)
                    else:
                        print("[-] Puzzle CAPTCHA failed after all attempts")
                        print("[+] Optical illusion was solved, but puzzle captcha failed")
            
            if puzzle_success:
                print("[+] SUCCESS: Both CAPTCHAs bypassed successfully!")
            else:
                print("[-] Puzzle CAPTCHA failed after maximum attempts")
        else:
            print("[-] Failed to solve optical illusion CAPTCHA after multiple attempts")

    except Exception as e:
        print("[ERROR]", e)
        # Screenshot when error occurs
        driver.save_screenshot("final_error.png")

    print("\n[+] Script execution completed.")
    print("[+] Browser will remain open for manual inspection.")
    print("[+] You can close the browser manually when done.")

    input()  # This will wait for the user to press Enter
    driver.quit()
 
 
# ======================================================
#                 RUN SCRIPT
# ======================================================
if __name__ == "__main__":
    main()