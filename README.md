# Adaptive French

When I was studying French, I kept reviewing words I already knew as often as
the ones I struggled with. I built this terminal quiz to give tricky words
more practice and space out the easy ones.

## Try it

From the project folder, run this with Python 3.9 or newer. There are no
packages to install. On Windows, use `py` in place of `python3`.

```bash
python3 quiz.py --limit 5
python3 quiz.py schedule
python3 quiz.py stats
```

Type the English translation. For example, both `home` and `house` count for
`maison`. Use `:skip` to pass or `:q` to finish. A blank answer counts as a miss.
The quiz saves each answer immediately in `data/reviews.csv`.

## When will I see a word again?

If I miss *maison* at 9:00, it's due at 9:10 in a new session. If I get it
right then, it's due the next day. After that, speed matters.

| Answer | Next review |
| --- | --- |
| Wrong | In 10 minutes |
| First correct answer, including after a miss | In 1 day |
| Correct in 5 seconds or less | A 1-day interval becomes 3 days, then doubles |
| Correct in over 5 seconds | Previous interval × 1.5 |

Intervals stop growing at 30 days. The quiz takes the oldest due words first,
then fills empty spots with new words in CSV order. Each word appears at most
once per session. Changing `--fast-seconds` also recalculates past intervals.

The starting list has 20 words. To add more, edit [words.csv](data/words.csv).
Keep each ID tied to the same word because that's how the quiz finds its
history. See [the CSV format](data/README.md) for accepted answers and timestamps.

For extra practice, random mode draws from the whole list and saves answers
to the same history. Stats can also be exported to a new file.

```bash
python3 quiz.py quiz --strategy random --limit 5
python3 quiz.py stats --export exports/summary.csv
```

## Optional recall model

I wanted to see if past answers could predict which due word I'd miss next.
The regular quiz works from day one. Training needs at least 40 repeat
attempts across distinct review times, with both hits and misses in the
training period. The first attempt for each word has no history, so it
doesn't count toward the 40.

```bash
python3 quiz.py train --model models/recall.json
python3 quiz.py schedule --model models/recall.json
python3 quiz.py quiz --strategy predictive --model models/recall.json
```

[recall_model.py](recall_model.py) implements logistic regression with batch
gradient descent and L2 regularization. It uses time since the last review,
prior accuracy, attempt count, last result and last response time. Predictive
mode asks about the lowest estimated recall first. [scheduler.py](scheduler.py)
still decides which words are due.

Training uses roughly the first 80% of examples to predict the last 20%.
The comparison is a constant prediction equal to the training accuracy.
Lower Brier score and log loss mean better predictions on that history.
These scores don't tell me whether I'm learning French faster.

The saved model is refit on all examples. Use a fresh filename for each run.
The repository includes synthetic tests and no personal review history.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
