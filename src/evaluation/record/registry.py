"""
The registered tests : one entry per test record. TestRecord and new-context refuse names not listed here.

Add a test here first, then write its context with `/run-tests context <suite>/<test>`.
Planned, not registered yet: position / range_w1, position / angle_w1 (src/evaluation/range_tests.py, angle_tests.py)
"""
TESTS = {
    "detection" : {
        "brier" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "Brier score with Murphy decomposition, AUROC, noise floor and BSS vs constant rate, "
                        "per branch with scene bootstrap CIs",
        },
        "ece_mc_null" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "ECE per branch against a Monte Carlo null of labels simulated from the predicted probabilities",
        },
        "c2st" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "Classifier two-sample test, real vs simulated detections, null from simulated vs simulated",
        },
        "pd_vs_distance" : {
            "script" : "scripts/pd_vs_distance.py",
            "summary" : "Detection probability vs distance, models against ISAC truth with Wilson CIs",
        },
    },
    "position" : {
        "w1_crps" : {
            "script" : "scripts/position_testing.py",
            "summary" : "Pooled W1 of 3D position error with MC null, CRPS and CRPSS vs climatology, scene bootstrap CIs",
        },
        "slices" : {
            "script" : "scripts/position_testing.py",
            "summary" : "W1 / CRPS of 3D position error sliced by geometry and neighbour separation",
        },
        "c2st" : {
            "script" : "scripts/position_testing.py",
            "summary" : "Classifier two-sample test, real vs simulated 3D position error",
        },
        "cdf" : {
            "script" : "scripts/cdf.py",
            "summary" : "3D position error CDFs and percentiles, models against ISAC truth",
        },
    },
}


class UnknownTest(ValueError):
    pass


def lookup(suite : str, test : str) -> dict:
    if suite not in TESTS or test not in TESTS[suite]:
        known = ", ".join(f"{s}/{t}" for s, tests in TESTS.items() for t in tests)
        raise UnknownTest(f"{suite}/{test} is not registered in src/evaluation/record/registry.py (known: {known})")
    return TESTS[suite][test]


def all_tests():
    "(suite, test, entry) for every registered test"
    return [(s, t, e) for s, tests in TESTS.items() for t, e in tests.items()]
