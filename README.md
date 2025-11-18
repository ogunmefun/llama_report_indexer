SkySearch is a document indexing pipeline built to process NTSB aviation accident reports and allow natural-language querying using an embedded LLM (currently MockLLM, with plans to integrate a production model).
The project includes:

PDF extraction and metadata tagging

LlamaIndex-based document chunking

A query engine with source-aware responses

Optional FastAPI backend (WIP)

Web interface (WIP)

This project is designed for experimentation, learning, and practical use of LLMs with real-world documents.

Indexes NTSB accident reports and extracts relevant sections

Supports natural-language querying

Uses MockLLM for testing (upgrade planned)

CLI flags for fast loading, filtering, and pretty printing

Ability to run targeted queries or full-index searches

API server that exposes /query and /health endpoints 

Here is how to run the code 

git clone https://github.com/USERNAME/REPO_NAME.git
cd REPO_NAME

Create a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

Install the dependencies 
pip install -r requirements.txt

If you don't have a requirements.txt, run:
pip install llama-index fastapi uvicorn pydantic python-dotenv


Put your NTSB PDFs anywhere you want.

Then update your path inside:
indexer_with_llama_v3.py

Run a Query Through the CLI
From the repo folder:
python indexer_with_llama_v3.py --llm mock --query "List the top 5 most common causes of accidents."

another example with faster loading
python indexer_with_llama_v3.py --fast --query "Summarize this dataset."

Start the FastAPI server:
uvicorn api:app --reload --port 8000

Test the API:

curl -X POST "http://127.0.0.1:8000/query" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What caused the most accidents?\"}"

  Here is the project structure
  .
├── indexer_with_llama_v3.py   # Main indexing & query engine
├── api.py                     # FastAPI server (optional)
├── ui.html                    # Browser interface (optional)
├── requirements.txt
├── README.md
└── data/                      # PDF folder (you choose location)

Quick troubleshooting tips in case of common issues I encountered 

“No such file or directory”

You must cd into the folder containing
indexer_with_llama_v3.py
before running commands.

"query_engine is not defined"

Run the script at least once or ensure the import path is correct.

PDFs not loading

Check your path in the script and confirm the PDF directory exists.






