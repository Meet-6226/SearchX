# SearchX

SearchX is a distributed search engine implementation in Python inspired by Google. This project serves as an educational model demonstrating the core components of a search engine: web crawling, document indexing, querying, and relevance ranking.

## Project Structure

- `app.py`: Main Flask application handling the web interface.
- `crawler/`: Responsible for fetching web pages and extracting links/content.
- `indexer/`: Processes crawled documents and builds an inverted index.
- `query_engine/`: Parses search queries and retrieves matching documents.
- `ranking/`: Scores and orders search results based on relevance (e.g., TF-IDF).
- `storage/`: JSON files acting as the database for documents and indexes.

## Technologies Used

- **Python & Flask**: Backend web framework
- **BeautifulSoup & Requests**: Web crawling and HTML parsing
- **NLTK & Scikit-Learn**: Natural Language Processing and Ranking algorithms
- **JSON**: Lightweight document and index storage

## Setup

1. Create a virtual environment: `python3 -m venv venv`
2. Activate the virtual environment: `source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run the application: `python app.py`

## Status

Currently in the foundation setup phase. Implementations for crawling, indexing, and ranking will be added soon.
