"""
The registered tests : one entry per test record. TestRecord and new-context refuse names not listed here.

Add a test here first, then write its context with `/run-tests context <suite>/<test>`.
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
        "combined_detection" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "brier, ece_mc_null and c2st in one record, with the MLP's neighbour separations max filled "
                        "instead of mean imputed",
        },
        "combined_extreme" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "brier, ece_mc_null and c2st in one record on the feature cache where isolated targets' "
                        "neighbour features take extreme (infinitely far) values, every model retrained on it",
        },
        "pair_dependence" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "Joint Brier on mutual pairs: Ours against its pair joint rebuilt as the product of its own "
                        "marginals, the MLP and the constant, overall and per separation quartile with the real "
                        "detection correlation",
        },
        "feature_ablation" : {
            "script" : "scripts/detection_testing.py",
            "summary" : "Table II: Ours retrained without the SNR/channel or NN distance features, and with the "
                        "SNR/channel block as its only inputs (link quality abstraction); Brier per branch, AUROC and "
                        "joint Brier with paired deltas against the full model",
        },
        "pd_vs_distance" : {
            "script" : "scripts/pd_vs_distance.py",
            "summary" : "Detection probability vs distance, models against ISAC truth with Wilson CIs",
        },
    },
    "position_error" : {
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
            "summary" : "One overlaid ECDF figure of 3D position error: ISAC truth, position model, climatology, quantile regressor",
        },
        "angle_w1" : {
            "script" : "src/evaluation/angle_tests.py",
            "summary" : "Azimuth and elevation error: pooled W1 with scene bootstrap CIs and MC null p for "
                        "climatology, no slip and the angle model, plus W1 sliced by geometry and neighbour separation",
        },
        "range_w1" : {
            "script" : "src/evaluation/range_tests.py",
            "summary" : "Range error: pooled W1 with MC null p, CRPS and CRPSS vs climatology with scene bootstrap CIs, "
                        "for climatology, a Gaussian and the range model, plus W1 / CRPS sliced by range and separation",
        },
    },
    "efficiency" : {
        "inference_timing" : {
            "script" : "scripts/inference.py",
            "summary" : "Paper Table VII: wall clock time of the abstraction on the test drops, from target geometry "
                        "and multipath components to detections and 3D position errors, per stage, over separate "
                        "invocations",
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
