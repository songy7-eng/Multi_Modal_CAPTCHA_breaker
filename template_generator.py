from selenium import webdriver
from selenium.webdriver.common.by import By
from PIL import Image
from io import BytesIO
import time
import os

# Create "templates" folder
if not os.path.exists("templates"):
    os.makedirs("templates")

driver = webdriver.Chrome()
driver.get("http://127.0.0.1:5000/")
driver.maximize_window()
time.sleep(2)


def capture_unnamed_templates():
    stage_element = driver.find_element(By.ID, "captcha-stage")
    icon_elements = stage_element.find_elements(By.CLASS_NAME, "falling-icon")
    
    # Track templates by their image content (to avoid duplicates)
    saved_icon_hashes = set()
    
    for idx, icon in enumerate(icon_elements):
        # Capture icon image
        icon_screenshot = icon.screenshot_as_png
        icon_image = Image.open(BytesIO(icon_screenshot)).convert("RGB")
        
        # Create a hash of the image (to detect duplicates)
        img_hash = hash(icon_image.tobytes())
        if img_hash not in saved_icon_hashes:
            # Save with a generic name (e.g., "template_0.png", "template_1.png")
            template_path = f"templates/template_{idx}.png"
            icon_image.save(template_path)
            saved_icon_hashes.add(img_hash)
            print(f"Saved unlabeled template: {template_path}")


# Run generator
print("Capturing unlabeled templates (ignore encoded names)...")
capture_unnamed_templates()
print("""
Next steps:
1. Open the "templates" folder.
2. Rename each template to match what it is (e.g., "template_0.png" → "template_fish.png").
""")

driver.quit()