"""Vote-Informed Co-Evolution (VICE) for multi-agent team composition design."""

from .problems import PROBLEMS, LetterTeamProblem
from .vice import METHODS, VICE, RunResult, Team, VICEConfig, config_for, run

__all__ = [
    "PROBLEMS",
    "LetterTeamProblem",
    "METHODS",
    "VICE",
    "VICEConfig",
    "RunResult",
    "Team",
    "config_for",
    "run",
]
__version__ = "1.0.0"
