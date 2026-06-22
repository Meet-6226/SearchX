"""
Crawler Module
This module simulates a distributed crawling architecture.
"""

import json
import logging
import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CrawlerNode:
    def __init__(self, node_id):
        self.node_id = node_id
        
    def is_valid_url(self, url):
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except ValueError:
            return False

    def fetch_page(self, url):
        try:
            headers = {'User-Agent': f'SearchXCrawlerNode/{self.node_id}'}
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            return response.text
        except requests.exceptions.RequestException as e:
            logger.error(f"[Node {self.node_id}] Failed to fetch {url}: {e}")
            return None

    def extract_content(self, html, url):
        soup = BeautifulSoup(html, 'html.parser')
        title = soup.title.string.strip() if soup.title and soup.title.string else ''
        for element in soup(["script", "style"]):
            element.decompose()
        text_content = soup.get_text(separator=' ')
        lines = (line.strip() for line in text_content.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = ' '.join(chunk for chunk in chunks if chunk)
        
        return {
            "url": url,
            "title": title,
            "content": clean_text
        }

    def crawl(self, urls):
        logger.info(f"[Node {self.node_id}] Received {len(urls)} URLs to process.")
        documents = []
        for url in urls:
            if not self.is_valid_url(url):
                continue
            logger.info(f"[Node {self.node_id}] Crawling: {url}")
            html = self.fetch_page(url)
            if html:
                doc = self.extract_content(html, url)
                documents.append(doc)
        return documents

class CrawlerCoordinator:
    def __init__(self, num_nodes=3, storage_path='storage/documents.json'):
        self.num_nodes = num_nodes
        self.storage_path = storage_path
        self.visited_urls = set()
        self.documents = []
        os.makedirs(os.path.dirname(os.path.abspath(self.storage_path)), exist_ok=True)
        self._load_existing_documents()
        
        # Initialize nodes
        self.nodes = [CrawlerNode(i+1) for i in range(num_nodes)]

    def _load_existing_documents(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
                        self.documents = data if isinstance(data, list) else list(data.values())
                        for doc in self.documents:
                            if 'url' in doc:
                                self.visited_urls.add(doc['url'])
            except Exception as e:
                logger.error(f"[Coordinator] Error loading existing documents: {e}")

    def save_documents(self):
        try:
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, indent=4, ensure_ascii=False)
            logger.info(f"[Coordinator] Successfully saved {len(self.documents)} documents.")
        except Exception as e:
            logger.error(f"[Coordinator] Failed to save documents: {e}")

    def partition_urls(self, urls):
        # Filter duplicates first
        new_urls = [u for u in urls if u not in self.visited_urls]
        for u in new_urls:
            self.visited_urls.add(u)
            
        # Distribute across nodes
        partitions = [[] for _ in range(self.num_nodes)]
        for i, url in enumerate(new_urls):
            partitions[i % self.num_nodes].append(url)
        return partitions

    def start_crawl(self, start_urls):
        logger.info(f"[Coordinator] Distributing {len(start_urls)} seed URLs across {self.num_nodes} nodes.")
        partitions = self.partition_urls(start_urls)
        
        new_docs = []
        for i, node in enumerate(self.nodes):
            if partitions[i]:
                node_docs = node.crawl(partitions[i])
                new_docs.extend(node_docs)
                
        self.documents.extend(new_docs)
        self.save_documents()
        logger.info("[Coordinator] Distributed crawl completed.")

if __name__ == '__main__':
    seeds = [
        "https://en.wikipedia.org/wiki/Search_engine",
        "https://en.wikipedia.org/wiki/Web_crawler",
        "https://en.wikipedia.org/wiki/Distributed_computing"
    ]
    current_dir = os.path.dirname(os.path.abspath(__file__))
    storage_path = os.path.join(current_dir, '..', 'storage', 'documents.json')
    
    coordinator = CrawlerCoordinator(num_nodes=3, storage_path=storage_path)
    coordinator.start_crawl(seeds)
