"""Measured speed of a running server. Every text is unique, so the cache never answers.

  python scripts/bench.py http://127.0.0.1:8000
"""
import json, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

base = sys.argv[1].rstrip("/")
def post(body):
    r = urllib.request.Request(base + "/embed", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))

n = [0]
def uniq(t):
    n[0] += 1
    return f"{t} #{n[0]}"

QUERIES = ["What are your opening hours?", "क्या आप बैटरी पॉड्स भी लगाते हैं?", "Do you install solar panels for apartments?", "सोलर पैनल की कीमत कितनी है?"]
PASSAGE = ("Waaree Solar Systems installs rooftop solar panels for homes and offices. The team surveys the roof, designs the system, "
           "handles subsidy paperwork and provides five years of maintenance. Customers can ask about battery storage options. " * 2)

post({"inputs": ["warm up"], "input_type": "query"})
lat = []
for i in range(24):
    t = time.perf_counter(); post({"inputs": [uniq(QUERIES[i % 4])], "input_type": "query"}); lat.append((time.perf_counter() - t) * 1000)
lat.sort()
print(f"single query, sequential: median {statistics.median(lat):.0f} ms, p95 {lat[int(len(lat)*0.95)-1]:.0f} ms, max {lat[-1]:.0f} ms")

texts = [uniq(PASSAGE) for _ in range(48)]
t = time.perf_counter()
post({"inputs": texts[:24], "input_type": "passage"}); post({"inputs": texts[24:], "input_type": "passage"})
dt = time.perf_counter() - t
print(f"passages (~90 words each), batches of 24: {48/dt:.1f} passages/s")

with ThreadPoolExecutor(4) as ex:
    t = time.perf_counter()
    list(ex.map(lambda q: post({"inputs": [uniq(q)], "input_type": "query"}), [QUERIES[i % 4] for i in range(24)]))
    dt = time.perf_counter() - t
print(f"queries, 4 at a time: {24/dt:.1f} queries/s")

t = time.perf_counter(); post({"inputs": ["What are your opening hours? #1"], "input_type": "query"}); 
print(f"repeat of a cached query: {(time.perf_counter()-t)*1000:.1f} ms (includes HTTP)")
