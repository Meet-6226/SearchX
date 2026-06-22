"""
Query Engine Module
Simulates distributed search querying over partitioned document chunks.
"""

import json
import logging
import os
import re
import nltk
from collections import defaultdict
from nltk.corpus import stopwords
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from ranking.ranker import Ranker

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SearchNode:
    def __init__(self, node_id, local_index, local_docs):
        self.node_id = node_id
        self.local_index = local_index
        # local_docs maps global doc_id to doc data
        self.local_docs = local_docs
        
    def search(self, tokens):
        logger.info(f"[Search Node {self.node_id}] Searching local partition for tokens: {tokens}")
        candidate_scores = defaultdict(float)
        
        for token in tokens:
            if token in self.local_index:
                postings = self.local_index[token].get("postings", [])
                for posting in postings:
                    doc_id = posting["doc_id"]
                    if doc_id in self.local_docs:
                        candidate_scores[doc_id] += posting["tf"]
                        
        candidates = list(candidate_scores.keys())
        logger.info(f"[Search Node {self.node_id}] Found {len(candidates)} local candidates.")
        return candidates

class QueryProcessor:
    def __init__(self, num_nodes=3, index_path='storage/inverted_index.json', docs_path='storage/documents.json'):
        self.num_nodes = num_nodes
        self.index_path = index_path
        self.docs_path = docs_path
        self.global_index = {}
        self.documents = []
        self.stop_words = set(stopwords.words('english'))
        self.ranker = Ranker()
        self.nodes = []
        
        self.load_and_partition_data()

    def load_and_partition_data(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    self.global_index = json.loads(content)
                    
        if os.path.exists(self.docs_path):
            with open(self.docs_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    self.documents = json.loads(content)
                    
        logger.info(f"[Coordinator] Partitioning index across {self.num_nodes} Search Nodes...")
        for i in range(self.num_nodes):
            local_docs = {}
            for doc_id, doc in enumerate(self.documents):
                if doc_id % self.num_nodes == i:
                    local_docs[doc_id] = doc
            self.nodes.append(SearchNode(i+1, self.global_index, local_docs))

    def preprocess(self, query):
        if not query:
            return []
        query = query.lower()
        tokens = re.findall(r'\b[a-z0-9]+\b', query)
        return [token for token in tokens if token not in self.stop_words]

    def search(self, query):
        tokens = self.preprocess(query)
        logger.info(f"[Coordinator] Broadcast query '{query}' to {self.num_nodes} nodes.")
        
        if not tokens or not self.global_index or not self.documents:
            return []

        # Broadcast to nodes
        global_candidate_ids = []
        for node in self.nodes:
            candidates = node.search(tokens)
            global_candidate_ids.extend(candidates)
            
        logger.info(f"[Coordinator] Aggregated {len(global_candidate_ids)} candidates globally.")
        
        results = self.ranker.rank_results(tokens, self.global_index, self.documents, candidate_ids=set(global_candidate_ids))
        return results

if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(current_dir, '..', 'storage', 'inverted_index.json')
    docs_path = os.path.join(current_dir, '..', 'storage', 'documents.json')
    
    engine = QueryProcessor(num_nodes=3, index_path=index_path, docs_path=docs_path)
    
    test_queries = ["python search", "web crawler"]
    for q in test_queries:
        print(f"\nResults for '{q}':")
        res = engine.search(q)
        for r in res:
            print(f" - {r['title']} ({r['url']}) | Score: {r['relevance_score']}")
