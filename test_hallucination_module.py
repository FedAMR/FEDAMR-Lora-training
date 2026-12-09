"""Unit tests - run with: python -m pytest -q   (or python test_hallucination_module.py)"""
import math
from hallucination_module import (semantic_entropy, cluster_by_label, extract_label,
                                  HallucinationDetector)

def test_extract_label():
    assert extract_label("The isolate is Resistant") == "R"
    assert extract_label("Susceptible to drug") == "S"

def test_entropy_zero_when_all_agree():
    assert semantic_entropy(cluster_by_label(["Resistant"] * 10)) == 0.0

def test_entropy_max_when_all_differ():
    ans = ["Resistant", "Susceptible", "Intermediate"]
    assert math.isclose(semantic_entropy(cluster_by_label(ans)), 1.0, rel_tol=1e-6)

def test_flags():
    hi = HallucinationDetector(lambda p, n: ["Resistant"] * n).predict("A", "x")
    mixed = lambda p, n: (["Resistant", "Susceptible", "Intermediate"] * n)[:n]
    lo = HallucinationDetector(mixed).predict("B", "x")
    assert hi.confidence_flag == "High" and lo.confidence_flag == "Low"
    assert lo.fallback == "Confirm with culture"

if __name__ == "__main__":
    test_extract_label(); test_entropy_zero_when_all_agree()
    test_entropy_max_when_all_differ(); test_flags()
    print("All tests passed")
