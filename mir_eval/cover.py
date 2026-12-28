"""Evaluate cover song retrieval for a single query using ranked track IDs.

The caller supplies the relevant versions and the retrieval order. No
assumptions are made about relationships between different queries.
"""

from numbers import Integral


def evaluate(ref_ids, est_ranking, *, k=None, query_id=None):
    """Score a ranked list of versions for one query.

    Parameters
    ----------
    ref_ids : iterable of hashable IDs
        Relevant tracks. Repeated references count once.
    est_ranking : iterable of hashable IDs
        Retrieved tracks, best first. A repeated track still occupies a
        rank, but only its first appearance receives credit.
    k : int or None
        Evaluate the first k results. Missing ranks count as misses.
        By default, use the length of the supplied ranking.
    query_id : hashable or None
        If supplied, exclude the query from both inputs before applying k.

    Returns
    -------
    scores : dict
        Precision divides hits by the cutoff and Recall divides hits by
        the number of relevant tracks. Average Precision sums precision
        at each hit and divides by the smaller of the cutoff and the
        number of relevant tracks. Reciprocal Rank is the inverse rank
        of the first hit. Scores with a zero denominator are zero.

    Examples
    --------
    >>> from mir_eval import cover
    >>> scores = cover.evaluate([7, 105, 31], [99, 105, 22, 7])
    >>> scores["Reciprocal Rank"]
    0.5
    """
    if k is not None:
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k must be a non-negative integer or None")
        k = int(k)

    remaining = set(ref_ids)
    if query_id is not None:
        remaining.discard(query_id)
        est_ranking = (item for item in est_ranking if item != query_id)

    relevant = len(remaining)
    hits = rank = 0
    precision_sum = reciprocal_rank = 0.0
    if k != 0:
        for rank, item in enumerate(est_ranking, start=1):
            if item in remaining:
                remaining.remove(item)
                hits += 1
                precision_sum += hits / rank
                if hits == 1:
                    reciprocal_rank = 1.0 / rank
            if rank == k:
                break

    cutoff = rank if k is None else k
    possible_hits = min(cutoff, relevant)
    return {
        "Precision": hits / cutoff if cutoff else 0.0,
        "Recall": hits / relevant if relevant else 0.0,
        "Average Precision": precision_sum / possible_hits if possible_hits else 0.0,
        "Reciprocal Rank": reciprocal_rank,
    }
