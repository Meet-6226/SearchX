"""
Indexer Module
This module simulates a distributed indexing architecture.
"""

import json
import logging
import os
import re
from collections import defaultdict, Counter
import nltk
from nltk.corpus import stopwords

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IndexerNode:
    def __init__(self, node_id):
        self.node_id = node_id
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess(self, text):
        if not text:
            return []
        text = text.lower()
        tokens = re.findall(r'\b[a-z0-9]+\b', text)
        return [token for token in tokens if token not in self.stop_words]

    def build_partial_index(self, documents):
        logger.info(f"[Indexer Node {self.node_id}] Building partial index for {len(documents)} documents.")
        partial_index = defaultdict(lambda: {"df": 0, "postings": []})
        
        for doc_tuple in documents:
            doc_id, doc = doc_tuple
            title = doc.get('title', '')
            content = doc.get('content', '')
            full_text = f"{title} {content}"
            
            tokens = self.preprocess(full_text)
            term_counts = Counter(tokens)
            
            for term, tf in term_counts.items():
                partial_index[term]["df"] += 1
                partial_index[term]["postings"].append({"doc_id": doc_id, "tf": tf})
                
        return partial_index

class IndexerCoordinator:
    def __init__(self, num_nodes=2, docs_path='storage/documents.json', index_path='storage/inverted_index.json'):
        self.num_nodes = num_nodes
        self.docs_path = docs_path
        self.index_path = index_path
        self.documents = []
        self.nodes = [IndexerNode(i+1) for i in range(num_nodes)]
        os.makedirs(os.path.dirname(os.path.abspath(self.index_path)), exist_ok=True)

    def load_documents(self):
        if os.path.exists(self.docs_path):
            try:
                with open(self.docs_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        self.documents = json.loads(content)
                logger.info(f"[Coordinator] Loaded {len(self.documents)} documents.")
                return True
            except Exception as e:
                logger.error(f"[Coordinator] Error loading documents: {e}")
        return False

    def merge_indexes(self, partial_indexes):
        logger.info(f"[Coordinator] Merging {len(partial_indexes)} partial indexes.")
        global_index = defaultdict(lambda: {"df": 0, "postings": []})
        
        for p_idx in partial_indexes:
            for term, data in p_idx.items():
                global_index[term]["df"] += data["df"]
                global_index[term]["postings"].extend(data["postings"])
                
        return dict(global_index)

    def run(self):
        if not self.load_documents():
            return
            
        logger.info(f"[Coordinator] Partitioning {len(self.documents)} documents across {self.num_nodes} nodes.")
        
        # Partition documents keeping track of global doc_id
        partitions = [[] for _ in range(self.num_nodes)]
        for doc_id, doc in enumerate(self.documents):
            partitions[doc_id % self.num_nodes].append((doc_id, doc))
            
        partial_indexes = []
        for i, node in enumerate(self.nodes):
            if partitions[i]:
                p_idx = node.build_partial_index(partitions[i])
                partial_indexes.append(p_idx)
                
        global_index = self.merge_indexes(partial_indexes)
        
        try:
            with open(self.index_path, 'w', encoding='utf-8') as f:
                json.dump(global_index, f, indent=4, ensure_ascii=False)
            logger.info(f"[Coordinator] Successfully saved global inverted index.")
        except Exception as e:
            logger.error(f"[Coordinator] Failed to save inverted index: {e}")

if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    docs_path = os.path.join(current_dir, '..', 'storage', 'documents.json')
    index_path = os.path.join(current_dir, '..', 'storage', 'inverted_index.json')
    
    coordinator = IndexerCoordinator(num_nodes=2, docs_path=docs_path, index_path=index_path)
    coordinator.run()
