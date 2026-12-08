from .config import *
from itertools import product


TUNING_BATCH_SIZES = (16, BATCH, 64)


def grid_trials(kind, limit, rng):
    """Build the LR, class-weight exponent, and batch-size grid for one model."""
    defaults = DEFAULT_HP[kind]
    space = SEARCH_SPACE[kind]
    baseline = dict(defaults, batch_size=BATCH)
    trials = [
        dict(defaults, lr=lr, weight_power=power, batch_size=batch_size)
        for lr, power, batch_size in product(space["lr"], space["weight_power"], TUNING_BATCH_SIZES)
    ]
    trials.remove(baseline)
    if limit <= len(trials):
        # Small runs still include the baseline and cover more than one area of the grid.
        indices = rng.choice(len(trials), size=limit - 1, replace=False)
        trials = [trials[i] for i in indices]
    return [baseline, *trials]


def sample_hp(kind, rng):
    return {key: opts[rng.integers(len(opts))] for key, opts in SEARCH_SPACE[kind].items()}


def sample_unique_trials(kind, n_trials, rng):
    """Return up to n_trials distinct configurations starting with DEFAULT_HP[kind]."""
    trials = [copy.deepcopy(DEFAULT_HP[kind])]
    seen = {json.dumps(trials[0], sort_keys=True)}
    max_attempts = max(50, n_trials * 20)
    for _ in range(max_attempts):
        if len(trials) >= n_trials:
            break
        cand = sample_hp(kind, rng)
        key = json.dumps(cand, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(cand)
    return trials
