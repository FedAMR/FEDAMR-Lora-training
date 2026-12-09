
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, List, Optional

# ----------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------
N_SAMPLES = 10            # generations sampled per case
ENTROPY_THRESHOLD = 0.40  # normalised entropy above this -> "Low" confidence
LOG_FILE = Path("inference_log.jsonl")


# ----------------------------------------------------------------------------
# 2. Semantic equivalence (decides which sampled answers "mean the same")
# ----------------------------------------------------------------------------
def extract_label(text: str) -> str:
    """Reduce a generated answer to S / I / R (susceptible/intermediate/resistant)."""
    t = text.lower()
    if re.search(r"\b(resistant|resistance)\b", t) or re.search(r"\bR\b", text):
        return "R"
    if re.search(r"\bintermediate\b", t) or re.search(r"\bI\b", text):
        return "I"
    if re.search(r"\b(susceptible|sensitive)\b", t) or re.search(r"\bS\b", text):
        return "S"
    return "UNKNOWN"


def cluster_by_label(answers: List[str]) -> List[List[str]]:
    """Cheap clustering: answers with the same S/I/R label are semantically equal."""
    groups: dict = {}
    for a in answers:
        groups.setdefault(extract_label(a), []).append(a)
    return list(groups.values())


def cluster_by_nli(answers: List[str], nli_model_name: str = "microsoft/deberta-large-mnli"):
    """
    Full semantic-entropy clustering using bidirectional entailment (for free-text
    explanations). Needs: pip install transformers torch
    """
    from transformers import pipeline  # imported lazily
    nli = pipeline("text-classification", model=nli_model_name)

    def entails(a: str, b: str) -> bool:
        out = nli({"text": a, "text_pair": b})
        out = out[0] if isinstance(out, list) else out
        return out["label"].upper().startswith("ENTAIL")

    clusters: List[List[str]] = []
    for ans in answers:
        for c in clusters:
            if entails(c[0], ans) and entails(ans, c[0]):
                c.append(ans)
                break
        else:
            clusters.append([ans])
    return clusters


# ----------------------------------------------------------------------------
# 3. Semantic entropy + confidence flag
# ----------------------------------------------------------------------------
def semantic_entropy(clusters: List[List[str]], max_clusters: int = 3) -> float:
    """
    Shannon entropy over cluster probabilities, normalised to [0, 1].
    max_clusters = number of distinct meanings possible (3 for S/I/R).
    """
    total = sum(len(c) for c in clusters)
    k = min(max_clusters, total)
    if total <= 1 or k <= 1:
        return 0.0
    probs = [len(c) / total for c in clusters]
    h = -sum(p * math.log(p) for p in probs)
    return abs(h) / math.log(k)         # divide by max possible entropy


@dataclass
class Prediction:
    case_id: str
    prediction: str          # S / I / R
    confidence_flag: str     # "High" | "Low"
    entropy: float
    confidence_score: float  # 1 - entropy
    explanation: str
    fallback: Optional[str]  # "Confirm with culture" when Low
    model_version: str = "m3-v0.1"


class HallucinationDetector:
    def __init__(
        self,
        sample_fn: Callable[[str, int], List[str]],
        cluster_fn: Callable[[List[str]], List[List[str]]] = cluster_by_label,
        threshold: float = ENTROPY_THRESHOLD,
        n_samples: int = N_SAMPLES,
    ):
        self.sample_fn = sample_fn
        self.cluster_fn = cluster_fn
        self.threshold = threshold
        self.n_samples = n_samples

    def predict(self, case_id: str, prompt: str) -> Prediction:
        answers = self.sample_fn(prompt, self.n_samples)          # 1. sample
        clusters = self.cluster_fn(answers)                       # 2. cluster
        h = semantic_entropy(clusters)                            # 3. entropy
        majority = max(clusters, key=len)                         # 4. answer
        label = extract_label(majority[0])
        low = h > self.threshold                                  # 5. flag
        pred = Prediction(
            case_id=case_id,
            prediction=label,
            confidence_flag="Low" if low else "High",
            entropy=round(h, 4),
            confidence_score=round(1 - h, 4),
            explanation=f"{len(majority)}/{len(answers)} samples agree on '{label}' "
                        f"across {len(clusters)} meaning-cluster(s).",
            fallback="Confirm with culture" if low else None,
        )
        self._log(pred)                                           # FR-12
        return pred

    @staticmethod
    def _log(pred: Prediction) -> None:
        with LOG_FILE.open("a") as f:
            f.write(json.dumps({"ts": time.time(), **asdict(pred)}) + "\n")


# ----------------------------------------------------------------------------
# 4. Evaluation: ECE + accuracy per confidence bucket (Objective O3)
# ----------------------------------------------------------------------------
def expected_calibration_error(confidences, correct, n_bins: int = 5) -> float:
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences)
               if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(correct[i] for i in idx) / len(idx)
        conf = sum(confidences[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return ece


# ----------------------------------------------------------------------------
# 5. Stand-in model (replace with MedGemma 4B sampling once M1 is ready)
# ----------------------------------------------------------------------------
class MockAMRModel:
    """Samples answers; 'hard' cases produce inconsistent (hallucination-like) output."""
    WORDS = {"S": "Susceptible", "I": "Intermediate", "R": "Resistant"}

    def __init__(self, truth: dict, hard: set, seed: int = 42):
        self.truth, self.hard = truth, hard
        self.rng = random.Random(seed)

    def __call__(self, prompt: str, n: int) -> List[str]:
        case_id = prompt.split("|")[0]
        true = self.truth[case_id]
        out = []
        for _ in range(n):
            if case_id in self.hard:      # unsure model -> scattered answers
                lab = self.rng.choice(["S", "I", "R"])
            else:                         # confident model -> mostly the true label
                lab = true if self.rng.random() < 0.95 else self.rng.choice(["S", "I", "R"])
            out.append(f"The isolate is {self.WORDS[lab]} to the antibiotic.")
        return out


# ----------------------------------------------------------------------------
# 6. Optional FastAPI wrapper -> GET /api/predictions/{caseId}
# ----------------------------------------------------------------------------
def create_app(detector: HallucinationDetector):
    from fastapi import FastAPI
    app = FastAPI(title="FedAMR-Guard M3")

    @app.get("/api/predictions/{case_id}")
    def get_prediction(case_id: str, organism: str = "E. coli", antibiotic: str = "ciprofloxacin"):
        return asdict(detector.predict(case_id, f"{case_id}|{organism}|{antibiotic}"))
    return app


# ----------------------------------------------------------------------------
# 7. Demo
# ----------------------------------------------------------------------------
def demo():
    LOG_FILE.unlink(missing_ok=True)
    rng = random.Random(7)
    cases = [(f"C{i:03d}", rng.choice(["S", "I", "R"])) for i in range(60)]
    truth = dict(cases)
    hard = {cid for cid, _ in rng.sample(cases, 20)}           # ~1/3 uncertain cases

    detector = HallucinationDetector(sample_fn=MockAMRModel(truth, hard))

    confs, correct, buckets = [], [], {"High": [], "Low": []}
    print(f"{'Case':<6}{'Pred':<6}{'Truth':<7}{'Entropy':<9}{'Flag':<6}Explanation")
    for cid, true in cases:
        p = detector.predict(cid, f"{cid}|E. coli|ciprofloxacin")
        ok = int(p.prediction == true)
        confs.append(p.confidence_score); correct.append(ok)
        buckets[p.confidence_flag].append(ok)
        if len(confs) <= 8:
            print(f"{cid:<6}{p.prediction:<6}{true:<7}{p.entropy:<9}{p.confidence_flag:<6}{p.explanation}")

    print("\n=== Evaluation (Objective O3) ===")
    for flag, res in buckets.items():
        if res:
            print(f"{flag:>4}-confidence bucket: n={len(res):>2}  accuracy={sum(res)/len(res):.2%}")
    print(f"ECE = {expected_calibration_error(confs, correct):.3f}")
    print(f"All predictions logged to {LOG_FILE.resolve()}")


if __name__ == "__main__":
    demo()
   
