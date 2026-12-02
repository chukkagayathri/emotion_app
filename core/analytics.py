"""Session-based expression history and aggregate analytics."""
import csv
import io
import threading
import time
from collections import Counter, deque


class SessionAnalytics:
    def __init__(self, labels, max_events=20000, min_interval=0.5):
        self.labels, self.min_interval = labels, min_interval
        self.events = deque(maxlen=max_events)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.events.clear()
            self.start, self._last = time.time(), 0.0

    def log(self, results):
        """results: list of dicts with id/label/confidence. Throttled to one batch per min_interval seconds."""
        now = time.time()
        if not results or now - self._last < self.min_interval:
            return
        self._last = now
        with self.lock:
            for r in results:
                self.events.append({"t": round(now - self.start, 2), "clock": time.strftime("%H:%M:%S"),
                                    "face": r["id"], "label": r["label"], "confidence": r["confidence"]})

    def summary(self):
        with self.lock:
            ev = list(self.events)
        counts = Counter(e["label"] for e in ev)
        n = len(ev)
        return {"total": n, "duration": round(time.time() - self.start, 1),
                "counts": {l: counts.get(l, 0) for l in self.labels},
                "share": {l: round(counts.get(l, 0) / n, 3) if n else 0 for l in self.labels},
                "avg_confidence": round(sum(e["confidence"] for e in ev) / n, 3) if n else 0,
                "dominant": counts.most_common(1)[0][0] if n else None,
                "faces_seen": len({e["face"] for e in ev})}

    def trend(self, bucket=10):
        """Share of each expression per time bucket (seconds)."""
        with self.lock:
            ev = list(self.events)
        buckets = {}
        for e in ev:
            buckets.setdefault(int(e["t"] // bucket), Counter())[e["label"]] += 1
        keys = sorted(buckets)
        return {"t": [k * bucket for k in keys],
                "series": {l: [round(buckets[k][l] / sum(buckets[k].values()), 3) for k in keys] for l in self.labels}}

    def history(self, n=50):
        with self.lock:
            return list(self.events)[-n:][::-1]

    def to_csv(self):
        with self.lock:
            ev = list(self.events)
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=["t", "clock", "face", "label", "confidence"])
        w.writeheader()
        w.writerows(ev)
        return out.getvalue()
