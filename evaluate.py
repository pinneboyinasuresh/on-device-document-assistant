"""run: python evaluate.py doc.pdf --retrieval bm25
   then fill score and made_up (1/0) by hand
   report: python evaluate.py --report results_bm25.csv results_hybrid.csv"""
import argparse, csv, os
import psutil, requests
from rag import Assistant, OLLAMA

def report(files):
    print("| Run | Accuracy | Made up | Avg time (s) | Memory (MB) |\n|---|---|---|---|---|")
    for f in files:
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        if any(r[k] not in ("0", "1") for r in rows for k in ("score", "made_up")):
            raise SystemExit(f"{f}: fill every score and made_up cell with 1 or 0")
        n = len(rows)
        print(f"| {f} | {sum(int(r['score']) for r in rows)/n:.0%} | "
              f"{sum(int(r['made_up']) for r in rows)/n:.0%} | "
              f"{sum(float(r['seconds']) for r in rows)/n:.1f} | {max(float(r['memory_mb']) for r in rows):.0f} |")

p = argparse.ArgumentParser()
p.add_argument("pdf", nargs="?")
p.add_argument("--model", default="qwen2.5:1.5b")
p.add_argument("--retrieval", choices=["bm25", "hybrid"], default="bm25")
p.add_argument("--report", nargs="+")
a = p.parse_args()

if a.report:
    report(a.report)
else:
    out = f"results_{a.retrieval}.csv"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists. Rename it so your manual scores are not lost.")
    questions = [r for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig")) if r["question"].strip()]
    if not questions:
        raise SystemExit("Write your questions in questions.csv first.")
    bot = Assistant(a.pdf, a.model, a.retrieval)
    bot.ask("warm up")  # so model loading does not distort the first timing
    rows = []
    for r in questions:
        answer, hits, secs = bot.ask(r["question"])
        loaded = requests.get(f"{OLLAMA}/api/ps").json()["models"]
        memory = (sum(m["size"] for m in loaded) + psutil.Process().memory_info().rss) / 1e6
        out_of_doc = r["type"] == "out"
        refused = "NOT IN DOCUMENT" in answer.upper()
        rows.append({**r, "answer": answer, "pages_used": " ".join(str(h["page"]) for h in hits),
                     "seconds": round(secs, 2), "memory_mb": round(memory),
                     "score": int(refused) if out_of_doc else "",
                     "made_up": int(not refused) if out_of_doc else ""})
        print(r["id"], f"{secs:.1f}s")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Saved", out)
