from collections import Counter, defaultdict
import unittest

from training.augment_easydl_kfe import jobs_for, preview_jobs, RECIPES, validate_preservation


class KfeAugmentationTests(unittest.TestCase):
    def rows(self):
        return [dict(split='train',export_label=str(label),sample_id=f'squat:{label}_{i:04d}')
                for label,n in ((1,781),(0,354)) for i in range(n)] + [
                    dict(split='valid',export_label='0',sample_id='never_augment')]

    def test_exact_counts_recipe_balance_and_source_limits(self):
        jobs=jobs_for(self.rows())
        self.assertEqual(Counter(int(j['source']['export_label']) for j in jobs),{1:219,0:646})
        for label,expected in ((1,[55,55,55,54]),(0,[162,162,161,161])):
            self.assertEqual([sum(int(j['source']['export_label'])==label and j['recipe']==r for j in jobs) for r in range(4)],expected)
        parents=defaultdict(list)
        for job in jobs:
            self.assertEqual(job['source']['split'],'train')
            parents[job['source']['sample_id']].append(job['recipe'])
        self.assertTrue(all(len(v)<=2 and len(v)==len(set(v)) for v in parents.values()))
        self.assertEqual(len({j['name'] for j in jobs}),865)

    def test_deterministic_independent_of_manifest_order(self):
        rows=self.rows()
        self.assertEqual(jobs_for(rows),jobs_for(list(reversed(rows))))

    def test_preview_has_two_examples_per_class_and_recipe(self):
        preview=preview_jobs(jobs_for(self.rows()))
        self.assertEqual(len(preview),16)
        self.assertEqual(set(Counter((j['source']['export_label'],j['recipe']) for j in preview).values()),{2})

    def test_preservation_rejects_geometry_and_time_changes(self):
        source=dict(width=480,height=600,frames=120,decoded_frames=120,fps=30,duration=4)
        validate_preservation(source,dict(source))
        for field,value in [('width',478),('frames',119),('decoded_frames',119),('fps',29),('duration',4.1)]:
            with self.assertRaises(ValueError):
                validate_preservation(source,dict(source,**{field:value}))

    def test_unapproved_source_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            jobs_for(self.rows()[1:])
        self.assertEqual([r['crf'] for r in RECIPES],[23,23,23,25])


if __name__=='__main__':
    unittest.main()
