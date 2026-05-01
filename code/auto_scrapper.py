import os
import time
from urllib.parse import urljoin, urlparse
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from groq import Groq
from dotenv import load_dotenv

# 1. Initialize Credentials
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SUPPORT_SITES = {
    "visa_support": "https://www.visa.co.in/support.html",
    "hackerrank_support": "https://support.hackerrank.com/",
    "claude_support": "https://support.claude.com/en/"
}

def get_driver():
    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    # Using a high-quality User-Agent to reduce bot-blocking
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36")
    service = Service(ChromeDriverManager().install())
    return webdriver.Chrome(service=service, options=chrome_options)

def deep_crawl_site(start_url, max_depth=2, max_pages=30):
    """
    Recursively follows links to build a massive text corpus.
    max_depth=2 means it follows links on the landing page, 
    and then follows links on those sub-pages.
    """
    driver = get_driver()
    visited = set()
    to_visit = [(start_url, 0)]
    all_extracted_content = ""
    domain = urlparse(start_url).netloc

    while to_visit and len(visited) < max_pages:
        current_url, depth = to_visit.pop(0)
        
        if current_url in visited or depth > max_depth:
            continue
            
        print(f"🕵️  Crawling ({len(visited)+1}/{max_pages}): {current_url}")
        visited.add(current_url)
        
        try:
            driver.get(current_url)
            time.sleep(3) # Let JS render
            
            # 1. Grab everything on the page
            page_text = driver.find_element(By.TAG_NAME, "body").text
            all_extracted_content += f"\n\n--- DOCUMENT START: {current_url} ---\n{page_text}"

            # 2. If we haven't hit max depth, find more links
            if depth < max_depth:
                links = driver.find_elements(By.TAG_NAME, "a")
                for link in links:
                    href = link.get_attribute("href")
                    if href and domain in href: # Stay on the same domain
                        # Filter for likely article/faq paths
                        if any(x in href.lower() for x in ["article", "faq", "help", "guide", "support"]):
                            if href not in visited:
                                to_visit.append((href, depth + 1))
        except Exception as e:
            print(f"⚠️  Skipping {current_url} due to error.")

    driver.quit()
    return all_extracted_content
def distill_and_save(name, mega_text):
    print(f"🧠 Groq is organizing the {name} dataset using Llama-3.1-8B...")
    
    # Keeping chunks small to ensure we stay under the 100k daily limit
    chunk_size = 8000 
    chunks = [mega_text[i:i + chunk_size] for i in range(0, len(mega_text), chunk_size)]
    final_kb_content = ""
    for i, chunk in enumerate(chunks):
        print(f"📦 Processing chunk {i+1}/{len(chunks)}...")
        model_to_use = "llama-3.1-8b-instant" 
        prompt = f"Extract every unique support phone number, email, and specific rule from this part of {name}'s site. Format as a list of facts. DATA: {chunk}"
        for attempt in range(3):
            try:
                completion = client.chat.completions.create(
                    model=model_to_use,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                final_kb_content += completion.choices[0].message.content + "\n\n"
                time.sleep(1) # Small delay to be safe
                break # Success, move to next chunk
            except Exception as e:
                if "429" in str(e):
                    print(f"⏳ Rate limit hit. Waiting 10 seconds (Attempt {attempt+1}/3)...")
                    time.sleep(10)
                else:
                    print(f"❌ Chunk {i+1} failed: {e}")
                    break
    kb_path = f"knowledge_base/{name}.txt"
    with open(kb_path, "w", encoding="utf-8") as f:
        f.write(final_kb_content)
    print(f"✅ Full Knowledge Base saved: {kb_path}")
if __name__ == "__main__":
    if not os.path.exists("knowledge_base"):
        os.makedirs("knowledge_base")

    for name, url in SUPPORT_SITES.items():
        # Start the Deep Crawl
        massive_data = deep_crawl_site(url)
        # Process and Save
        distill_and_save(name, massive_data)

    print("\n🚀 CRAWL COMPLETE. Now run: python3 rag_pipeline.py")