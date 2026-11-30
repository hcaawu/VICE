"""Check that the package reproduces the paper's curves exactly.

The fingerprints are SHA-256 prefixes of the Team Score Sum curves behind the
paper's figure. Run with ``python -m pytest tests`` (about 10 seconds).
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vice import PROBLEMS, config_for, run  # noqa: E402

# (problem, method): (curve fingerprint, final TSS, solution iterations)
EXPECTED = {
    ("abcdxy_3x2", "vice"): ("c610c3448c766ec9", 30.0, [58, 103]),
    ("abcdxy_3x2", "asce"): ("8a5d6aebaeec18f1", 25.5, []),
    ("abcdxy_3x2", "ga_random"): ("635936eea30917a1", 25.5, [1363]),
    ("abcdpqxy_3x2", "vice"): ("9d68210def1a8c79", 30.0, [410, 1660]),
    ("abcdpqxy_3x2", "asce"): ("811688097fc3d570", 26.5, []),
    ("abcdpqxy_3x2", "ga_random"): ("730b67b8ab5ab6f0", 27.5, [8293]),
    ("abcde_3x3", "vice"): ("86fc11f8fb03f1c2", 30.0, [679, 752]),
    ("abcde_3x3", "asce"): ("57ab0f472851ea43", 28.0, [6416]),
    ("abcde_3x3", "ga_random"): ("bf6a91cc4a87ee32", 26.0, [10265]),
}


@pytest.mark.parametrize("problem,method", list(EXPECTED))
def test_paper_curve(problem, method):
    fingerprint, final_tss, solutions = EXPECTED[problem, method]
    result = run(PROBLEMS[problem], config_for(method, PROBLEMS[problem]))
    tss = np.array(result.tss, dtype="<f8")
    assert result.solutions == solutions
    assert tss[-1] == final_tss
    assert hashlib.sha256(tss.tobytes()).hexdigest()[:16] == fingerprint


def test_scores():
    p = PROBLEMS["abcdxy_3x2"]
    assert p.team_score(["ab", "bc", "cd"]) == p.optimal_score
    assert p.team_score(["ba", "cb", "dc"]) == p.optimal_score
    # Two agents of a solution (1 + 1 + 1 pair bonus) and 5 distinct levels.
    assert p.team_score(["ab", "bc", "xy"]) == 3 + 5
    assert p.agent_score("ab") == pytest.approx(0.1 + 1)
    assert p.agent_score("yx") == pytest.approx(4.7)
