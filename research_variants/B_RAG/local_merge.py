def merge(old, proposals, issues, check=None):
    """Require stable identity. Revert the entire patch if an independent check fails."""
    from collections import Counter
    targets = {i.get('test_id') for i in issues}
    unique = Counter(c.get('test_id') for c in proposals)
    by_id = {c.get('test_id'):c for c in proposals}
    if len({c['test_id'] for c in old}) != len(old):
        raise ValueError('ambiguous original ids')
    merged = []
    for c in old:
        key = c['test_id']
        p = by_id.get(key)
        if (key in targets and unique[key]==1 and p.get('module')==c.get('module')
            and p.get('steps') and p.get('expected')
            and (not c.get('requirement_refs') or
                 set(c['requirement_refs']) & set(p.get('requirement_refs',[])))):
            merged.append(p)
        else:
            merged.append(c)
    return old if check and not check(merged) else merged

