"""Regression checks for the actual missing-baseline and early-checkpoint defects."""
import unittest,json
from pathlib import Path
from e4_acceptance_contract import require_complete_probe_matrix,require_checkpoint_endpoint

ROOT=Path(__file__).resolve().parents[1]
class E4ContractTests(unittest.TestCase):
 def test_actual_legacy_rows_cannot_pass_full_protocol(self):
  base=next((ROOT/'research/Experiment/.research/experiment_only').rglob('02_E4_formal'))/'results/formal_matrix'
  rows=[r for p in base.glob('probe_seed_*.json') for r in json.loads(p.read_text(encoding='utf-8'))['rows']]
  with self.assertRaisesRegex(ValueError,'missing=750'):
   require_complete_probe_matrix(rows,seeds=range(81001,81006),orders=['O1','O2','A20'],methods=['Frozen','Sequential','Reservoir','DualMemoryInspired','ReservoirCBPInspired'])
 def test_actual_legacy_checkpoint_is_not_end_of_age20(self):
  with self.assertRaisesRegex(ValueError,'Wrong checkpoint endpoint'):
   require_checkpoint_endpoint(age=20,main_transitions_seen=381000,main_optimizer_updates=9525)
 def test_declared_age0_and_complete_age20_are_allowed(self):
  self.assertTrue(require_checkpoint_endpoint(age=0,main_transitions_seen=0,main_optimizer_updates=0))
  self.assertTrue(require_checkpoint_endpoint(age=20,main_transitions_seen=400000,main_optimizer_updates=10000))

if __name__=='__main__':unittest.main()
