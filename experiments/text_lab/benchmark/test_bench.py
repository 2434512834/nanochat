"""Only synthetic fixtures for software correctness. No model results."""
from pathlib import Path
import random
import tempfile
import unittest

import bench


class PairedBenchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'suite'
        self.c = bench.make(self.path, seed=31415, groups=3)
        self.test_rows = bench.rows((self.path / 'private/gold.jsonl').read_bytes())
        self.files = {role: self.root / (role + '.jsonl') for role in bench.ROLES}
        for role in bench.ROLES:
            # Model names are dummy IDs, and fixture answers are never persisted.
            data = [{'id': x['id'], 'role': role, 'model': 'TEST_ONLY_' + role,
                     'contract_id': self.c['contract_id'], 'mode': self.c['mode'],
                     'answer': x['expected'] if i % 2 == 0 else '', 'tool_calls': 0}
                    for i, x in enumerate(self.test_rows)]
            self.files[role].write_bytes(bench.jsonl(data))

    def test_no_leak_and_seed(self):
        other = self.root / 'same'
        self.assertEqual(bench.make(other, 31415, 3), self.c)
        self.assertEqual(self.c['n'], 30)
        raw = (self.path / 'public/prompts.jsonl').read_bytes()
        self.assertEqual(raw, (other / 'public/prompts.jsonl').read_bytes())
        self.assertTrue(all(set(r) == {'id', 'prompt'} for r in bench.rows(raw)))
        self.assertNotEqual(bench.make(self.root / 'holdout', 2, 3)['prompts_sha256'],
                            self.c['prompts_sha256'])
        for family in bench.FAMILIES:
            for seed in range(20):
                a, b = bench.pair(random.Random(seed), family)
                self.assertNotEqual(a[0], b[0])
                self.assertNotEqual(a[1], b[1])
        with self.assertRaises(FileExistsError):
            bench.make(self.path, 100, 1)

    def test_exact_id_alignment_and_group_denominators(self):
        path = self.files['nanochat']
        data = bench.rows(path.read_bytes())
        for i, item in enumerate(data):
            item['answer'] = ' ' + self.test_rows[i]['expected'] + '\n'
        path.write_bytes(bench.jsonl(reversed(data)))
        result = bench.score(self.path, self.files, samples=1000)
        for family in result['families'].values():
            self.assertEqual(family['single']['nanochat']['correct'], 6)
            self.assertEqual(family['both']['nanochat']['correct'], 3)
            self.assertEqual(family['both']['gpt']['correct'], 0)
            self.assertEqual(family['single']['nanochat_minus_claude']['delta_pp'], 50)
            self.assertEqual(family['both']['nanochat_minus_gpt']['delta_pp'], 100)

    def test_bootstrap(self):
        first = bench.paired_delta([2, 0, -2], 2, 1000, random.Random(9))
        self.assertEqual(first, bench.paired_delta([2, 0, -2], 2, 1000, random.Random(9)))
        self.assertEqual(first['delta_pp'], 0)
        self.assertLess(first['ci95_pp'][0], 0)
        self.assertGreater(first['ci95_pp'][1], 0)
        self.assertFalse(first['constant_observed_gap'])

    def test_no_silent_drops_or_protocol_mixing(self):
        path = self.files['nanochat']
        base = bench.rows(path.read_bytes())
        invalid = [base[:-1], base + base[:1]]
        for key, val in [('id', 'bogus'), ('contract_id', 'other'), ('mode', 'tools'),
                         ('tool_calls', 1), ('tool_calls', False), ('answer', None),
                         ('model', 'other'), ('role', 'gpt'), ('unexpected', 3)]:
            invalid.append([dict(base[0], **{key: val})] + base[1:])
        for records in invalid:
            with self.subTest(first=records[0]['id'], length=len(records)):
                path.write_bytes(bench.jsonl(records))
                with self.assertRaises(ValueError):
                    bench.score(self.path, self.files)
        with self.assertRaises(ValueError):
            bench.parse('{"id":"x","id":"y"}')

    def test_modified_suite(self):
        path = self.path / 'private/gold.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaises(ValueError):
            bench.load_suite(self.path)

    def test_tools_contract(self):
        tools = self.root / 'tools.txt'
        tools.write_text('TEST ONLY local calculator version 1', encoding='utf-8')
        new = self.root / 'tools'
        with self.assertRaises(ValueError):
            bench.make(new, 31415, 3, 'model_only', tools, 1)
        with self.assertRaises(ValueError):
            bench.make(new, 31415, 3, 'tools')
        c = bench.make(new, 31415, 3, 'tools', tools, 2)
        self.assertEqual(c['prompts_sha256'], self.c['prompts_sha256'])
        self.assertNotEqual(c['contract_id'], self.c['contract_id'])
        with self.assertRaises(ValueError):
            bench.score(new, self.files)
        for path in self.files.values():
            rows = bench.rows(path.read_bytes())
            for row in rows:
                row.update(mode='tools', tool_calls=2, contract_id=c['contract_id'])
            path.write_bytes(bench.jsonl(rows))
        self.assertEqual(bench.score(new, self.files, 1000)['contract']['mode'], 'tools')


if __name__ == '__main__':
    unittest.main()
