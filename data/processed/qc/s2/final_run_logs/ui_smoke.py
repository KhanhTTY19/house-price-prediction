"""Browser smoke test of app.py: (1) ?demo=1 pre-filled listing; (2) a listing typed into the form, then Estimate."""
import sys, time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.common.keys import Keys
out = sys.argv[1]
o = webdriver.ChromeOptions(); o.add_argument("--headless=new"); o.add_argument("--window-size=1500,1250")
d = webdriver.Chrome(options=o)
try:
    d.get("http://127.0.0.1:8599/?demo=1")
    WebDriverWait(d, 300).until(lambda x: "Predicted asking price" in x.find_element(By.TAG_NAME, "body").text)
    time.sleep(2); d.save_screenshot(out + "/ui_demo.png")
    body = d.find_element(By.TAG_NAME, "body").text
    print("DEMO:", [l for l in body.splitlines() if "bn VND" in l or "VND/m²" in l or l in ("<3 ty", "3-10 ty", ">10 ty")][:4])
    print("errors on page:", any(k in body for k in ("Traceback", "Error", "Exception")))
    # second case: plain page, type a title, change land area, press Estimate
    d.get("http://127.0.0.1:8599/")
    WebDriverWait(d, 300).until(lambda x: "Fill in the form" in x.find_element(By.TAG_NAME, "body").text)
    area = [e for e in d.find_elements(By.CSS_SELECTOR, "input[type='number']")][0]
    area.send_keys(Keys.CONTROL, "a"); area.send_keys("80"); area.send_keys(Keys.ENTER); time.sleep(2)
    title = [e for e in d.find_elements(By.CSS_SELECTOR, "input[type='text']") if e.get_attribute("aria-label") and "title" in e.get_attribute("aria-label").lower()][0]
    title.send_keys("Bán nhà mặt tiền kinh doanh, sổ hồng riêng"); title.send_keys(Keys.ENTER); time.sleep(2)
    [b for b in d.find_elements(By.TAG_NAME, "button") if b.text.strip() == "Estimate"][0].click()
    WebDriverWait(d, 300).until(lambda x: "Predicted asking price" in x.find_element(By.TAG_NAME, "body").text)
    time.sleep(2); d.save_screenshot(out + "/ui_form.png")
    body = d.find_element(By.TAG_NAME, "body").text
    print("FORM:", [l for l in body.splitlines() if "bn VND" in l or "VND/m²" in l][:3])
    print("errors on page:", any(k in body for k in ("Traceback", "Error", "Exception")))
finally:
    d.quit()
