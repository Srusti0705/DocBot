"""Measure retrieval quality on labelled questions instead of eyeballing answers.

labels file: {"questions": [{"q": "...", "page": 1, "phrase": "30 days"}, {"q": "...", "answerable": false}, ...]}
 - hit@k: for answerable questions, does one of the top-k chunks contain the phrase on the right page?
 - abstain accuracy: for unanswerable questions, did DocBot correctly refuse to answer?
 - false abstain rate: for answerable questions, how often did it wrongly refuse?
"""
import json


def evaluate(index, labels_path: str, k: int = 3, min_score: float = 0.0) -> dict:
    with open(labels_path, encoding="utf-8") as fh:
        questions = json.load(fh)["questions"]
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]

    hit1 = hitk = false_abstain = 0
    misses = []
    for q in answerable:
        hits = index.search(q["q"], k)
        good = [h["chunk"]["page"] == q["page"] and q["phrase"].lower() in h["chunk"]["text"].lower() for h in hits]
        hit1 += good[0]
        hitk += any(good)
        false_abstain += hits[0]["score"] < min_score
        if not any(good):
            misses.append(q["q"])
    correct_abstain = sum(index.search(q["q"], 1)[0]["score"] < min_score for q in unanswerable)

    return {
        "answerable": len(answerable), "unanswerable": len(unanswerable),
        "hit@1": hit1 / len(answerable) if answerable else None,
        f"hit@{k}": hitk / len(answerable) if answerable else None,
        "abstain_accuracy": correct_abstain / len(unanswerable) if unanswerable else None,
        "false_abstain_rate": false_abstain / len(answerable) if answerable else None,
        "retrieval_misses": misses,
    }
