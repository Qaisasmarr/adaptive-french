from collections import defaultdict
from datetime import datetime, timedelta
from typing import List, Sequence

from models import Review, Schedule, Word

DAY = 24 * 60
MAX_INTERVAL = 30 * DAY


def next_interval(previous: float, review: Review, fast_seconds: float) -> float:
    """Return minutes until the next review, given the previous interval."""
    if review.result == 0:
        return 10.0
    if review.response_time > fast_seconds:
        return min(MAX_INTERVAL, max(DAY, previous * 1.5))
    # First fast success -> 1 day; second -> 3 days; then double.
    if previous < DAY:
        return float(DAY)
    if previous == DAY:
        return float(3 * DAY)
    return min(MAX_INTERVAL, previous * 2)


def build_schedule(words: Sequence[Word], reviews: Sequence[Review],
                   now: datetime, fast_seconds: float = 5.0) -> List[Schedule]:
    """Replay each word's history instead of maintaining a second state file."""
    by_word = defaultdict(list)
    for review in sorted(reviews, key=lambda item: item.timestamp):
        by_word[review.word_id].append(review)
    schedule = []
    for word in words:
        history = by_word[word.id]
        if not history:
            schedule.append(Schedule(word, 0, 0.0, now, "new word"))
            continue
        interval = 0.0
        for review in history:
            interval = next_interval(interval, review, fast_seconds)
        latest = history[-1]
        if latest.result == 0:
            reason = "last answer incorrect"
        elif latest.response_time > fast_seconds:
            reason = "last answer correct but slow"
        else:
            reason = "last answer correct and fast"
        schedule.append(Schedule(word, len(history), interval,
                                 latest.timestamp + timedelta(minutes=interval), reason))
    return schedule


def select_due(schedule: Sequence[Schedule], now: datetime, limit: int, recall=None) -> List[Schedule]:
    """Review overdue words first, then introduce new words in CSV order."""
    due = [item for item in schedule if item.attempts and item.due_at <= now]
    due.sort(key=lambda item: item.due_at)
    if recall is not None:
        # Python's stable sort keeps the oldest due date first on a tie.
        due.sort(key=lambda item: recall[item.word.id])
    new = [item for item in schedule if not item.attempts]
    return (due + new)[:limit]
