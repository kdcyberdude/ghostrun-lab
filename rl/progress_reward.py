"""Charge for delaying failure without making durable task progress."""


def no_progress_penalty(progressed, done, gamma, failure_cost):
    """A game supplies verified new progress, such as a frontier gain or an objective event.

    With discount gamma, delaying a failure of cost C by one decision saves
    (1 - gamma) * C. Charge slightly more than that on nonterminal decisions
    without progress. A small floor also gives undiscounted games a cost.
    """
    rate = 1.05 * failure_cost * max(1 - gamma, 1e-6)
    return rate * (~progressed & ~done)


def progress_reward(gain, style_score, event_credit):
    """Combine a game's new objective progress with its normalized style score and bounded events.

    The game adapter supplies gain in objective units, a style score in [0, 1],
    and signed event credit. Repeating a completed objective must give zero new gain.
    """
    return gain * (1 + .35 * style_score) + .3 * event_credit
