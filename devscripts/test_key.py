import requests

def test_key():
    url = "https://xeno-canto.org/api/3/recordings"
    params = {
        'query': 'cnt:Netherlands',
        'key': '3af50e3424af8159f34cfd1a703c4b8df9bff06f'
    }
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    print(f"Testing {url} with key...")
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        print(f"Status: {response.status_code}")
        print(f"Headers: {response.headers['content-type']}")
        print(f"Content: {response.text[:500]}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_key()
