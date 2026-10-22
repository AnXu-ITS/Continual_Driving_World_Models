"""Fail-closed E4 rerun contract. Pure validation; never invents missing records."""
import itertools, math
from collections import Counter

def require_complete_probe_matrix(rows, *, seeds, orders, methods, ages=(0,4,8,12,20), probes=('P1','P2'), updates=(0,50,100,250,500)):
 fields=('seed','order','method','age','probe','update_index')
 keys=[tuple(r[f] for f in fields) for r in rows]
 expected=set(itertools.product(seeds,orders,methods,ages,probes,updates))
 counts=Counter(keys)
 missing=expected-set(counts);extra=set(counts)-expected
 duplicates=[k for k,n in counts.items() if n!=1]
 if missing or extra or duplicates:
  raise ValueError(f'Incomplete declared matrix: missing={len(missing)}, extra={len(extra)}, duplicate_keys={len(duplicates)}; baseline must not fall back to min(observed ages).')
 if any(not math.isfinite(r['E_gap']) or r['E_gap']<0 for r in rows):
  raise ValueError('Invalid prediction error value')
 return True

def require_checkpoint_endpoint(*, age, main_transitions_seen, main_optimizer_updates, transitions_per_block=20000, trigger_every=1000, updates_per_trigger=25):
 target_transitions=age*transitions_per_block
 target_updates=target_transitions//trigger_every*updates_per_trigger
 if main_transitions_seen!=target_transitions or main_optimizer_updates!=target_updates:
  raise ValueError(f'Wrong checkpoint endpoint for age {age}: expected {target_transitions} transitions/{target_updates} updates; received {main_transitions_seen}/{main_optimizer_updates}')
 return True
