"""On-device Q&A over one PDF with page citations. Needs Ollama running locally."""
import argparse, math, re, time
from collections import Counter
import pdfplumber, requests

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text"
PROMPT = """Answer using ONLY the passages below. Cite the page like [p. 12].
If the passages do not contain the answer, reply exactly: NOT IN DOCUMENT

{context}

Question: {q}
Answer:"""

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def load_chunks(path, size=180, overlap=40):
    """Split each page separately, so every chunk has one true page number."""
    chunks = []
    with pdfplumber.open(path) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            words = (page.extract_text() or "").split()
            for i in range(0, len(words), size - overlap):
                chunks.append({"page": n, "text": " ".join(words[i:i + size])})
                if i + size >= len(words):
                    break
    if not chunks:
        raise SystemExit("No text found. Is this a scanned PDF?")
    return chunks

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED, "input": texts}, timeout=600)
    r.raise_for_status()
    return r.json()["embeddings"]

def cosine(a, b):
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / (norm or 1)

class Assistant:
    def __init__(self, pdf, model="qwen2.5:1.5b", retrieval="bm25", k=4):
        self.model, self.retrieval, self.k = model, retrieval, k
        self.chunks = load_chunks(pdf)
        self.tf = [Counter(tokens(c["text"])) for c in self.chunks]
        self.df = Counter(w for tf in self.tf for w in tf)
        self.avg = sum(sum(t.values()) for t in self.tf) / len(self.tf)
        if retrieval == "hybrid":
            docs = ["search_document: " + c["text"] for c in self.chunks]
            self.vecs = [v for i in range(0, len(docs), 32) for v in embed(docs[i:i + 32])]

    def bm25(self, q):
        N, scores = len(self.chunks), []
        for tf in self.tf:
            length, s = sum(tf.values()), 0
            for w in set(tokens(q)):
                if w in tf:
                    idf = math.log(1 + (N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * length / self.avg))
            scores.append(s)
        return sorted(range(N), key=lambda i: -scores[i])

    def retrieve(self, q):
        ranked = self.bm25(q)
        if self.retrieval == "hybrid":
            qv = embed(["search_query: " + q])[0]
            dense = sorted(range(len(self.vecs)), key=lambda i: -cosine(qv, self.vecs[i]))
            fused = Counter()  # reciprocal rank fusion of keyword and meaning search
            for order in (ranked, dense):
                for rank, i in enumerate(order):
                    fused[i] += 1 / (60 + rank)
            ranked = [i for i, _ in fused.most_common()]
        return [self.chunks[i] for i in ranked[:self.k]]

    def ask(self, q):
        start = time.time()
        hits = self.retrieve(q)
        context = "\n\n".join(f"[p. {h['page']}] {h['text']}" for h in hits)
        r = requests.post(f"{OLLAMA}/api/generate", timeout=600, json={
            "model": self.model, "prompt": PROMPT.format(context=context, q=q),
            "stream": False, "options": {"temperature": 0, "num_ctx": 4096}})
        r.raise_for_status()
        return r.json()["response"].strip(), hits, time.time() - start

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--model", default="qwen2.5:1.5b")
    p.add_argument("--retrieval", choices=["bm25", "hybrid"], default="bm25")
    a = p.parse_args()
    bot = Assistant(a.pdf, a.model, a.retrieval)
    while q := input("\nQuestion (blank to quit): ").strip():
        answer, hits, secs = bot.ask(q)
        print(f"\n{answer}\n\n({secs:.1f}s) Passages used:")
        for h in hits:
            print(f"- p. {h['page']}: {h['text'][:250]}...")
