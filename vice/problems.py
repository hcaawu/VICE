"""Letter-gene team composition benchmark used to evaluate VICE in the paper.

Each agent is a chromosome: a string with one character (gene) per attribute,
where the character is the agent's capability level for that attribute
(``a`` is the lowest level). A team is a set of ``n_agents`` distinct agents.

Two scores stand in for the outcome of team behavior training:

* Agent Score (AS): the individual contribution of an agent. Higher
  capability levels score more, plus a bonus for every attribute pair that is
  in increasing order (e.g. ``ab``).
* Team Score (TS): how close the composition is to one of the two optimal
  solution types, plus the number of distinct capability levels used.

The two scores are deliberately in tension: agents with high capability levels
(``x``, ``y``) have high AS but never belong to an optimal team.

The bonus groups below are copied verbatim from the implementation that
produced the paper's results, including a few irregular entries (marked
"as in the paper's runs"). They are kept so that the experiments reproduce the
published curves exactly.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Tuple

Group = Tuple[str, ...]


@dataclass(frozen=True)
class LetterTeamProblem:
    """A team composition problem over letter-coded agents.

    Attributes:
        name: Short identifier, used for result file names.
        genes: Capability levels (characters) an attribute can take.
        n_agents: Team size N.
        n_attrs: Number of attributes per agent (chromosome length).
        solutions: The two optimal solution types, each a tuple of N agents.
            Agent ``j`` of one type is the mirror (reversed string) of agent
            ``j`` of the other.
        optimal_score: TS of an optimal team.
        increasing_bonus: AS bonus for each attribute pair in increasing order.
        mirror_bonus: If True, an agent of a solution type earns +1 TS more
            when its mirror is not in the team.
        bonus_tiers: For each solution type, a list of tiers. Each tier is a
            list of agent groups and adds +1 TS if any one group is fully
            present in the team.
        max_iter: Number of evolution iterations used in the paper.
    """

    name: str
    genes: str
    n_agents: int
    n_attrs: int
    solutions: Tuple[Group, Group]
    optimal_score: float
    increasing_bonus: float
    mirror_bonus: bool
    bonus_tiers: Tuple[Tuple[Tuple[Group, ...], ...], Tuple[Tuple[Group, ...], ...]]
    max_iter: int

    @property
    def max_team_score_sum(self) -> float:
        """Maximum Team Score Sum (TSS) for 3 teams."""
        return 3 * self.optimal_score

    @property
    def n_designs(self) -> int:
        """Number of possible team compositions (ordered, with repetition)."""
        return len(self.genes) ** (self.n_agents * self.n_attrs)

    def agent_score(self, chrom: str) -> float:
        """Agent Score (AS) of a chromosome."""
        return _agent_score(chrom, self.increasing_bonus)

    def is_optimal(self, agents: Iterable[str]) -> bool:
        agents = set(agents)
        return any(all(a in agents for a in sol) for sol in self.solutions)

    def team_score(self, agents: Iterable[str]) -> float:
        """Team Score (TS) of a team given as a collection of chromosomes."""
        agents = list(agents)
        present = set(agents)
        if self.is_optimal(present):
            return self.optimal_score

        score = 0
        for s, sol in enumerate(self.solutions):
            mirrors = self.solutions[1 - s]
            for j, a in enumerate(sol):
                if a in present:
                    score += 1
                    if self.mirror_bonus and mirrors[j] not in present:
                        score += 1
            for tier in self.bonus_tiers[s]:
                if any(all(a in present for a in group) for group in tier):
                    score += 1
        score += len(set("".join(agents)))
        return score


@lru_cache(maxsize=None)
def _agent_score(chrom: str, increasing_bonus: float) -> float:
    # Same floating-point operation order as the original implementation.
    f = 0
    for g in chrom:
        f += ord(g) - ord("a")
    score = f / 10.0
    for i in range(1, len(chrom)):
        if chrom[i - 1] < chrom[i]:
            score += increasing_bonus
    return score


def _pairs_3(sol: Group) -> Tuple[Group, ...]:
    return ((sol[0], sol[1]), (sol[1], sol[2]), (sol[2], sol[0]))


# --- 3-agent, 2-attribute problems (Fig. VICE_all A) --------------------------
_SOL_2A = (("ab", "bc", "cd"), ("ba", "cb", "dc"))
_TIERS_2A = (
    (_pairs_3(_SOL_2A[0]),),
    # ("cd", "dc") instead of ("cb", "dc"), as in the paper's runs.
    ((("ba", "cb"), ("cd", "dc"), ("dc", "ba")),),
)

# --- 3-agent, 3-attribute problems (Fig. VICE_all B) --------------------------
_SOL_3A = (("abc", "bcd", "cde"), ("cba", "dcb", "edc"))
_TIERS_3A = (
    (_pairs_3(_SOL_3A[0]),),
    # ("dcd", "edc") instead of ("dcb", "edc"), as in the paper's runs.
    ((("cba", "dcb"), ("dcd", "edc"), ("edc", "cba")),),
)

# --- 4-agent, 3-attribute problem (Fig. VICE_all C) ---------------------------
_SOL_4A = (("abc", "bcd", "cde", "def"), ("cba", "dcb", "edc", "fed"))


def _tiers_4(sol: Group) -> Tuple[Tuple[Group, ...], ...]:
    a, b, c, d = sol
    pairs = ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
    # The triple (a, c, d) is not rewarded, as in the paper's runs.
    triples = ((a, b, c), (a, b, d), (b, c, d))
    return (pairs, triples)


_TIERS_4A = (_tiers_4(_SOL_4A[0]), _tiers_4(_SOL_4A[1]))


PROBLEMS: Dict[str, LetterTeamProblem] = {
    p.name: p
    for p in [
        LetterTeamProblem("abcdxy_3x2", "abcdxy", 3, 2, _SOL_2A, 10, 1.0, False, _TIERS_2A, 1_500),
        LetterTeamProblem("abcdpqxy_3x2", "abcdpqxy", 3, 2, _SOL_2A, 10, 1.0, False, _TIERS_2A, 10_000),
        LetterTeamProblem("abcde_3x3", "abcde", 3, 3, _SOL_3A, 10, 1.0, False, _TIERS_3A, 15_000),
        LetterTeamProblem("abcdexy_3x3", "abcdexy", 3, 3, _SOL_3A, 10, 1.0, False, _TIERS_3A, 50_000),
        LetterTeamProblem("abcdef_4x3", "abcdef", 4, 3, _SOL_4A, 18, 0.5, True, _TIERS_4A, 500_000),
    ]
}
"""The five problems of the paper's VICE experiments, keyed by name.

``<genes>_<N>x<attributes>``; panel labels refer to the VICE_all figure.
A(a) abcdxy_3x2, A(b) abcdpqxy_3x2, B(a) abcde_3x3, B(b) abcdexy_3x3,
C abcdef_4x3.
"""
