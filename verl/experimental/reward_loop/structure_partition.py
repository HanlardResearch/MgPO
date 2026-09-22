"""Optional structure-cost partition for equal-sized GRPO groups.

Only changes dispatch order. Callers must restore row order before using rewards.
Unsupported or incomplete metadata returns None (retain normal chunking).
"""


def structure_partition_order(data, workers, power=2):
    from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions

    if power not in (2, 3):
        raise ValueError("structure cost power must be 2 or 3")
    if workers < 2 or not len(data) or len(data) % workers:
        return None
    uids = data.non_tensor_batch.get("uid")
    extras = data.non_tensor_batch.get("extra_info")
    if uids is None or extras is None:
        return None
    groups = {}
    costs = {}
    for index, (uid, extra) in enumerate(zip(uids, extras, strict=False)):
        if uid is None:
            return None
        seq = extra.get("seq") if isinstance(extra, dict) else None
        if not isinstance(seq, str) or not seq:
            return None
        key = str(uid)
        groups.setdefault(key, []).append(index)
        costs[key] = costs.get(key, 0) + len(seq) ** power
    if len(groups) % workers or len({len(g) for g in groups.values()}) != 1:
        return None
    keys = list(groups)
    parts = get_seqlen_balanced_partitions([costs[k] for k in keys], workers, equal_size=True)
    order = [index for part in parts for group_index in part for index in groups[keys[group_index]]]
    assert len(order) == len(data) and len(set(order)) == len(data)
    return order
