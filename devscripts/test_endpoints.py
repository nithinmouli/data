from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import time

def test_endpoints():
    options = Options()
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    
    endpoints = [
        "https://xeno-canto.org/api/2/recordings?query=cnt:Netherlands",
        "https://www.xeno-canto.org/api/2/recordings?query=cnt:Netherlands",
        "https://xeno-canto.org/api/3/recordings?query=cnt:Netherlands",
        "https://xeno-canto.org/api/v3/recordings?query=cnt:Netherlands",
        "https://xeno-canto.org/api/recordings?query=cnt:Netherlands"
    ]
    
    try:
        print("Opening Homepage to pass bot check...")
        driver.get("https://xeno-canto.org/")
        time.sleep(10)
        
        for url in endpoints:
            print(f"\nTesting: {url}")
            driver.get(url)
            time.sleep(3)
            try:
                body = driver.find_element("tag name", "body").text
                print(f"Content: {body[:200]}")
            except:
                print("Could not read body")
                
    except Exception as e:
        print(e)
    finally:
        driver.quit()

if __name__ == "__main__":
    test_endpoints()
