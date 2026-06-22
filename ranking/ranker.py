"""
Ranking Module
This module is responsible for scoring and ordering search results based on relevance.
It uses techniques like TF-IDF to determine the best results for a query.
"""

import math
import logging

logger = logging.getLogger(__name__)

def compute_tf(term_count, total_terms):
    """
    Compute Term Frequency (TF).
    Formula: term count in document / total terms
    """
    if total_terms == 0:
        return 0.0
    return float(term_count) / float(total_terms)
    
def compute_idf(total_docs, doc_frequency):
    """
    Compute Inverse Document Frequency (IDF).
    Formula: log(total documents / document frequency)
    """
    if doc_frequency == 0:
        return 0.0
    return math.log(float(total_docs) / float(doc_frequency))

def compute_tfidf(term_count, total_terms, total_docs, doc_frequency):
    """Compute the full TF-IDF score."""
    tf = compute_tf(term_count, total_terms)
    idf = compute_idf(total_docs, doc_frequency)
    return tf * idf

class Ranker:
    def __init__(self):
        pass
        
    def rank_results(self, query_tokens, inverted_index, documents, candidate_ids=None):
        """
        Score and rank the retrieved documents using TF-IDF.
        
        Args:
            query_tokens (list): Tokens from the user query.
            inverted_index (dict): The search index mapping terms to postings.
            documents (list): The original document store.
            candidate_ids (set): Set of document IDs retrieved by search nodes to rank.
            
        Returns:
            list: Ranked list of document dictionaries.
        """
        if not query_tokens or not inverted_index or not documents:
            return []
            
        total_docs = len(documents)
        scores = {}
        
        for token in query_tokens:
            if token in inverted_index:
                posting_data = inverted_index[token]
                df = posting_data.get("df", 0)
                postings = posting_data.get("postings", [])
                
                for posting in postings:
                    doc_id = posting["doc_id"]
                    if candidate_ids is not None and doc_id not in candidate_ids:
                        continue
                        
                    term_count = posting["tf"]
                    
                    doc = documents[doc_id]
                    title = doc.get("title", "")
                    content = doc.get("content", "")
                    # Approximation of total terms 
                    total_terms = len(f"{title} {content}".split())
                    
                    tfidf = compute_tfidf(term_count, total_terms, total_docs, df)
                    
                    if doc_id not in scores:
                        scores[doc_id] = 0.0
                    scores[doc_id] += tfidf

        results = []
        for doc_id, score in scores.items():
            doc = documents[doc_id]
            content = doc.get("content", "")
            snippet = content[:150] + "..." if len(content) > 150 else content
            results.append({
                "title": doc.get("title", "Untitled"),
                "url": doc.get("url", ""),
                "snippet": snippet,
                "relevance_score": score
            })
            
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results
