# On-device document Q&A

Answers questions about one PDF and shows the page and passage used. After setup, no internet or paid API is needed.

## Setup
1. Install Python 3.10+ and Ollama (https://ollama.com).
2. `ollama pull qwen2.5:1.5b` and `ollama pull nomic-embed-text`
3. `pip install -r requirements.txt`
4. Put your PDF (40+ pages) here as `doc.pdf`.

## Run
- Web app: `streamlit run app.py`
- Terminal: `python rag.py doc.pdf --retrieval hybrid`

## Evaluate (before and after)
1. Fill `questions.csv`.
2. `python evaluate.py doc.pdf --retrieval bm25` (before)
3. `python evaluate.py doc.pdf --retrieval hybrid` (after)
4. Mark `score` and `made_up` as 1 or 0 in both result files.
5. `python evaluate.py --report results_bm25.csv results_hybrid.csv`
