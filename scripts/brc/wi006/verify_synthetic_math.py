"""Independent mathematical cross-check for WI006. No Rust runtime execution."""
import json
import math
import random

from reference_oracle import evaluate


def unfolded_formula(token, k, gate, previous=None):
    """Compute the synthetic projection through a fresh folded activation."""
    h = [token[0] + 1., token[1] - 1.]
    prior = [0., 0.]
    outputs, states = [], []
    for i in range(k):
        msg = [0., 0.] if gate is None else [prior[0] * gate, prior[1] * gate]
        activation = [h[0] + msg[0], h[1] + msg[1]]
        folded = [(activation[0] + activation[1]) / 2.,
                  (activation[0] - activation[1]) / 2.]
        bonus = 0.125 * sum(previous[i] if previous is not None
                            else (0., 0., 0., 0.))
        y = (2. * folded[0] + bonus, 2. * folded[1] + bonus)
        outputs.append(y)
        states.append((y[0], y[1], y[0] + .25, y[1] - .25))
        prior = y
    return (h[0] + prior[0], h[1] + prior[1]), tuple(outputs), tuple(states)


def run():
    random.seed(115006)
    verified, trials = 0, []
    for k in (1, 2, 3):
        for gate in (None, 0., .5):
            for i in range(128):
                token = (random.randint(-10, 10), random.randint(-10, 10))
                actual = evaluate(token, k, gate)
                expected = unfolded_formula(token, k, gate)
                assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                           for x, y in zip(actual[0], expected[0])), (k, gate, i)
                for observed, reference in zip(actual[1], expected[1]):
                    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                               for x, y in zip(observed, reference))
                verified += 1
                second = (random.randint(-10, 10), random.randint(-10, 10))
                observed = evaluate(second, k, gate, actual[2])
                reference = unfolded_formula(second, k, gate, expected[2])
                assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                           for x, y in zip(observed[0], reference[0])), (k, gate, i)
                verified += 1
            trials.append({"passes": k, "gate": gate, "one_and_two_token_cases": 256})
    return {"status": "PASS",
            "verified_oracle_vs_independent_folded_formula": verified,
            "cases": trials, "rust_compilation": "NOT RUN",
            "limitations": "math only; not model or kernel", "seed": 115006}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
