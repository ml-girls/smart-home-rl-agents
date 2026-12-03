"""Fail loudly for incomplete/infra-only rollouts or benchmarks, before training/reporting."""
import json
import sys
from pathlib import Path

mode, tag, model, qt, epdir = sys.argv[1:]
expected = {int(p.stem.rsplit('_', 1)[1]): json.loads(p.read_text())['query'].strip()
            for p in Path(epdir).glob(f'{qt}_feasible_seed_*.json')}
assert len(expected) == (50 if mode == 'eval' else 24), f'Unexpected episode count: {len(expected)}'


def infra(d):
    er = d.get('evaluation_result', {})
    if er.get('error_type') == 'Context Overflow':
        return False
    return er.get('error_type') in ('Simulator Unavailable', 'Network Error', 'Fast Forward Failure') or (
        er.get('error_category') == 'infra' and 'explicit finish' not in str(er.get('detail')))


def verify(paths, trace=None):
    picked = {}
    for p in sorted(paths, key=lambda p: p.stat().st_mtime):
        d = json.loads(p.read_text())
        seed = int(p.stem.rsplit('_', 1)[1])
        if not infra(d):
            picked[seed] = d
    missing = set(expected) - set(picked)
    if missing or set(picked) - set(expected):
        raise SystemExit(f'{tag}: missing/infra-only seeds={sorted(missing)}, unexpected={sorted(set(picked)-set(expected))}')
    if trace is not None:
        qs = set()
        if not trace.is_file(): raise SystemExit(f'Missing trace: {trace}')
        for line in trace.open():
            r = json.loads(line)
            for m in r['messages']:
                if m['role'] == 'user' and 'This is your actual task' in m['content']:
                    qs.update(x[len('User Query:'):].strip() for x in m['content'].splitlines() if x.startswith('User Query:'))
        missing = set(expected.values()) - qs
        if missing: raise SystemExit(f'{trace}: {len(missing)} episodes have no trace')
    print(f'{tag}: {len(picked)}/{len(expected)} complete non-infra results', flush=True)


if mode == 'eval':
    verify(Path('experiments').glob(f'{tag}_{qt}_*/{model}/*seed_*.json'))
elif mode in ('pool', 'shard'):
    runs = [f'{tag}q2_j{i}' for i in range(1, 9)] if mode == 'pool' else [tag]
    for run in runs:
        verify(Path('experiments').glob(f'{run}/{model}/*seed_*.json'), Path('traces') / f'{run}.jsonl')
else:
    raise SystemExit(f'Unknown mode: {mode}')
