# main.py
import random
from hallucination_module import HallucinationDetector, MockAMRModel, create_app

# Same sample cases as the demo: C000 to C059
rng = random.Random(7)
truth = {f"C{i:03d}": rng.choice(["S", "I", "R"]) for i in range(60)}
hard = set(rng.sample(list(truth), 20))   # cases where the mock model is unsure

app = create_app(HallucinationDetector(MockAMRModel(truth, hard)))

#http://127.0.0.1:8000/api/predictions/C005 returns the prediction, entropy and High/Low flag as JSON.
#http://127.0.0.1:8000/docs opens FastAPI's built-in interactive page, which is good for showing the endpoint live in your review.