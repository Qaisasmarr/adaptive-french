import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import List, Sequence

from models import Review, Schedule


def summarize(schedule: Sequence[Schedule], reviews: Sequence[Review]) -> List[dict]:
    """Join current vocabulary to history, keeping unseen scores missing."""
    by_word = defaultdict(list)
    for review in reviews:
        by_word[review.word_id].append(review)
    rows = []
    for item in schedule:
        history = by_word[item.word.id]
        count = len(history)
        correct = sum(review.result for review in history)
        rows.append({
            "word_id": item.word.id,
            "french": item.word.french,
            "attempts": count,
            "correct": correct,
            "accuracy_pct": round(100 * correct / count, 1) if count else None,
            "avg_response_seconds": round(mean(r.response_time for r in history), 2) if count else None,
            "last_review_utc": max(r.timestamp for r in history).isoformat() if count else "",
            "next_review_utc": item.due_at.isoformat() if count else "",
            "interval_minutes": item.interval_minutes,
        })
    return rows


def export_stats(path: Path, rows: Sequence[dict]) -> None:
    """Create a new CSV without replacing an existing export."""
    fields = ["word_id", "french", "attempts", "correct", "accuracy_pct",
              "avg_response_seconds", "last_review_utc", "next_review_utc", "interval_minutes"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
