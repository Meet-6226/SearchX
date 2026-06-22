"""
SearchX - Main Flask Application
This module serves as the entry point for the SearchX distributed search engine.
It handles routing, HTTP requests, and rendering the web interface.
"""

from flask import Flask, render_template, request
from query_engine.search import QueryProcessor
import os

app = Flask(__name__)

# Initialize the query engine globally so it loads the index into memory once
current_dir = os.path.dirname(os.path.abspath(__file__))
index_path = os.path.join(current_dir, 'storage', 'inverted_index.json')
docs_path = os.path.join(current_dir, 'storage', 'documents.json')
engine = QueryProcessor(num_nodes=3, index_path=index_path, docs_path=docs_path)

@app.route('/')
def index():
    """Render the main search homepage."""
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """
    Handle search queries.
    Retrieves the user query, processes it through the query engine,
    and returns ranked results to the results template.
    """
    query = request.form.get('q', '')
    
    # Process query and get ranked results
    results = engine.search(query) if query else []
    
    return render_template('results.html', query=query, results=results)

if __name__ == '__main__':
    app.run(debug=True)
