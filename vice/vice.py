"""Vote-Informed Co-Evolution (VICE) and the baselines used in the paper.

VICE co-evolves three teams. Each team is itself a population of agents and
keeps a vote memory over the agents it has seen. Every iteration has three
phases (Algorithm 1 in the paper):

1. Evaluation. Score every team (TS) and agent (AS). Every agent in the best
   team gets +1 vote, and the best agent of the best team is kept.
2. Migration. The best agent of each of the other two teams gets -1 vote in
   its own team. If it already exists in the best team, it gets +1 vote there
   (Case 1). Otherwise the two agents become parents of offspring that join
   the best team and are kept (Case 2).
3. Natural selection. Every remaining slot in every team is refilled: with
   probability ``p_mutation`` by a uniformly random agent, otherwise by
   crossover of two parents drawn from the vote memory with probability
   proportional to votes.

Crossover (``CrossoverMutation`` in the paper) builds a child gene by gene:
each gene comes from parent 1 with probability ``p_crossover``, from parent 2
with probability ``p_crossover``, and is a uniformly random capability level
otherwise. A gene is always one of the problem's capability levels, so every
child is a feasible agent and no clipping is needed.

The three methods compared in the paper differ only in configuration:

* ``vice``: parents weighted by votes, ``p_crossover=0.45``, ``p_mutation=0.2``.
* ``asce``: Agent-Score Co-Evolution. Parents are drawn from the best team's
  memory with probability proportional to Agent Score instead of votes.
* ``ga_random``: ``p_crossover=0`` and ``p_mutation=1``, so every new agent
  (including migrated offspring) is uniformly random.

The implementation follows the code that produced the paper's figures step
for step, including the order of random draws, so a run with the same seed
reproduces the published curves exactly.
"""

import heapq
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from .problems import LetterTeamProblem

N_TEAMS = 3
HISTORY_SIZE = 3  # compositions remembered per team
TOP_K = 2  # compositions per team counted in the Team Score Sum


@dataclass(frozen=True)
class VICEConfig:
    """Algorithm settings.

    Attributes:
        p_crossover: Probability that a child gene comes from each parent.
        p_mutation: Probability that a refilled slot gets a random agent.
        parent_weights: ``"votes"`` (VICE) or ``"agent_score"`` (ASCE).
        n_offspring: Offspring generated for the best team in migration Case 2.
        p_drop_elite: Probability of not keeping the best agent of the best
            team in an iteration (0 disables the draw).
    """

    p_crossover: float = 0.45
    p_mutation: float = 0.2
    parent_weights: str = "votes"
    n_offspring: int = 1
    p_drop_elite: float = 0.0


METHODS: Dict[str, VICEConfig] = {
    "vice": VICEConfig(),
    "asce": VICEConfig(parent_weights="agent_score"),
    "ga_random": VICEConfig(p_crossover=0.0, p_mutation=1.0),
}

# Settings that differ for the 4-agent problem in the paper's runs: two
# offspring migrate to the best team, and the elite is dropped 20% of the time.
PROBLEM_OVERRIDES: Dict[str, Dict] = {
    "abcdef_4x3": dict(n_offspring=2, p_drop_elite=0.2),
}


def config_for(method: str, problem: LetterTeamProblem) -> VICEConfig:
    """Configuration used in the paper for ``method`` on ``problem``."""
    return replace(METHODS[method], **PROBLEM_OVERRIDES.get(problem.name, {}))


class Team:
    """A team of distinct agents with a vote memory and a composition history."""

    def __init__(self, problem: LetterTeamProblem, rng: random.Random):
        self.problem = problem
        self.rng = rng
        self.agents: Dict[str, float] = {}  # chromosome -> agent score, in insertion order
        self.votes: Dict[str, int] = defaultdict(int)
        self.history: List[Tuple[float, str]] = []  # best (TS, composition) seen
        self.score: float = 0
        self.best_agent: Optional[str] = None
        for _ in range(problem.n_agents):
            self.add(self.random_agent())
        self.evaluate()

    def random_agent(self) -> str:
        return "".join(self.rng.choices(self.problem.genes, k=self.problem.n_attrs))

    def add(self, chrom: str) -> None:
        self.agents[chrom] = self.problem.agent_score(chrom)

    def evaluate(self) -> None:
        """Score the team, update its history and pick its best agent."""
        self.score = self.problem.team_score(self.agents)
        entry = (self.score, ",".join(self.agents))
        if entry not in self.history:
            self.history.append(entry)
        self.history = heapq.nlargest(HISTORY_SIZE, self.history)

        best = max(self.agents.values())
        self.best_agent = self.rng.choice([a for a, s in self.agents.items() if s == best])


class VICE:
    """Three-team Vote-Informed Co-Evolution on a :class:`LetterTeamProblem`."""

    def __init__(self, problem: LetterTeamProblem, config: VICEConfig = VICEConfig(), seed: int = 3):
        self.problem = problem
        self.config = config
        self.rng = random.Random(seed)
        self.teams = [Team(problem, self.rng) for _ in range(N_TEAMS)]

    def crossover_mutation(self, parents: List[str]) -> str:
        p_c = self.config.p_crossover
        child = []
        for i in range(self.problem.n_attrs):
            u = self.rng.random()
            if u < p_c:
                child.append(parents[0][i])
            elif u < 2 * p_c:
                child.append(parents[1][i])
            else:
                child.append(self.rng.choice(self.problem.genes))
        return "".join(child)

    def select_parents(self, team: Team, best_team: Team) -> List[str]:
        # The original code drew n_attrs candidates and used the first two;
        # drawing the same number keeps the random stream identical.
        k = self.problem.n_attrs
        if self.config.parent_weights == "votes":
            return self.rng.choices(list(team.votes), weights=team.votes.values(), k=k)
        pool = list(best_team.votes)
        weights = [self.problem.agent_score(a) for a in pool]
        return self.rng.choices(pool, weights=weights, k=k)

    def refill(self, team: Team, best_team: Team, use_random) -> None:
        """Natural selection: fill the team's empty slots."""
        while len(team.agents) < self.problem.n_agents:
            if self.rng.random() < self.config.p_mutation or use_random():
                team.add(team.random_agent())
            else:
                team.add(self.crossover_mutation(self.select_parents(team, best_team)))

    def step(self) -> None:
        """Run one evolution iteration."""
        teams = self.teams

        # Evaluation phase (teams were scored at the end of the last step).
        alpha = 0
        for i, team in enumerate(teams):
            if team.score > teams[alpha].score:
                alpha = i
        best = teams[alpha]
        others = [i for i in range(N_TEAMS) if i != alpha]
        for a in best.agents:
            best.votes[a] += 1

        # Migration phase.
        parents = []
        for i in others:
            migrant = teams[i].best_agent
            if teams[i].votes[migrant] > 0:
                teams[i].votes[migrant] -= 1
            if migrant in best.agents:
                best.votes[migrant] += 1  # Case 1
            else:
                parents.append(migrant)

        if self.config.p_drop_elite > 0 and self.rng.random() < self.config.p_drop_elite:
            best.agents = {}
        else:
            elite = best.best_agent
            best.agents = {elite: best.agents[elite]}
        if len(parents) == 2:  # Case 2
            for _ in range(self.config.n_offspring):
                best.add(self.crossover_mutation(parents))

        # Natural selection phase. As in the paper's runs, the best team falls
        # back to random agents while its memory has fewer than two agents or
        # while the last of the other teams has no votes.
        last_other = teams[others[-1]]
        self.refill(best, best, lambda: len(best.votes) < 2 or sum(last_other.votes.values()) == 0)
        best.evaluate()
        for i in others:
            team = teams[i]
            team.agents = {}
            self.refill(team, best, lambda: sum(team.votes.values()) == 0)
            team.evaluate()

    def team_score_sum(self) -> float:
        """TSS: sum over teams of the mean TS of the team's top-K compositions."""
        total = 0.0
        for team in self.teams:
            top = heapq.nlargest(TOP_K, team.history)
            total += sum(s for s, _ in top) / len(top)
        return total

    def solution_agents(self) -> set:
        """Agents in optimal compositions among the teams' top-K compositions."""
        found = set()
        for team in self.teams:
            for s, comp in heapq.nlargest(TOP_K, team.history):
                if s == self.problem.optimal_score:
                    found.update(comp.split(","))
        return found

    def top_compositions(self) -> List[List[Tuple[float, str]]]:
        return [heapq.nlargest(TOP_K, team.history) for team in self.teams]


@dataclass
class RunResult:
    tss: List[float]  # Team Score Sum after each iteration
    solutions: List[int]  # iterations at which the 1st and 2nd solution types were found
    top_compositions: List[List[Tuple[float, str]]]


def run(problem: LetterTeamProblem, config: VICEConfig = VICEConfig(), max_iter: Optional[int] = None,
        seed: int = 3, verbose: int = 0) -> RunResult:
    """Run VICE for ``max_iter`` iterations (default: the paper's setting).

    ``verbose=n`` prints progress every n iterations.
    """
    max_iter = problem.max_iter if max_iter is None else max_iter
    algo = VICE(problem, config, seed)
    tss, solutions = [], []
    n = problem.n_agents
    found_first = found_second = False
    for it in range(max_iter):
        algo.step()
        tss.append(algo.team_score_sum())
        # A solution type is found when all of its N agents appear.
        n_found = len(algo.solution_agents())
        if n_found == n and not found_first:
            found_first = True
            solutions.append(it + 1)
        if n_found == 2 * n and not found_second:
            found_second = True
            solutions.append(it + 1)
        if verbose and (it + 1) % verbose == 0:
            print(f"iter {it + 1:>7}  TSS {tss[-1]:5.1f}  solutions {solutions}")
    return RunResult(tss, solutions, algo.top_compositions())
