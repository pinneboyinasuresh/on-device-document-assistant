# On-device document Q&A

Answers questions about one PDF and shows the passages used. After setup it needs no internet or paid API.

Model: qwen2.5:1.5b (under 4B parameters) via Ollama. Document: AICTE AI and Data Science curriculum (157 pages, included as `doc.pdf`).

## Run it
1. Install Python 3.10+ and Ollama (https://ollama.com).
2. `ollama pull qwen2.5:1.5b`
3. `ollama pull nomic-embed-text`
4. `python -m pip install -r requirements.txt`
5. `python -m streamlit run app.py`

## Results (25 questions, scored by hand with AI help)

| Run | Accuracy | Made something up | Avg time | Memory |
|---|---|---|---|---|
| Before: BM25 keyword search | 80% | 16% | 9.4 s | 1805 MB |
| After: hybrid (BM25 + embeddings) | 64% | 32% | 11.9 s | 2206 MB |

The change made results worse, so BM25 is the better choice here. Both runs refused all 5 questions not in the document.

## Three worst failures
1. Operating Systems + Computer Networks credits: answered 54 instead of 8. Fix: do arithmetic in code.
2. Semester IV practical courses: wrong course lists. Fix: keep table rows with their semester heading.
3. Applied AI course code (hybrid): EEC401 instead of PC305; the right page was not retrieved. Fix: give exact keyword matches more weight.

The PDF also contradicts itself: Project II is 7 credits on page 19 and 7.5 on page 125.

## Run the evaluation again
First rename or delete the two results files. Then:

`python evaluate.py doc.pdf --retrieval bm25`

`python evaluate.py doc.pdf --retrieval hybrid`

Mark `score` and `made_up` as 1 or 0, then run `python evaluate.py --report results_bm25.csv results_hybrid.csv`
