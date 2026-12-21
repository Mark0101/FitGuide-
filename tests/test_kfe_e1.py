import copy
import unittest

import torch

from training.diagnose_kfe_e1 import CONDITIONS,intervene,region_mask,summary
from training.prepare_kfe_e1 import select_cohort,notebook


class KfeE1Tests(unittest.TestCase):
    def test_regions_preserve_padding_and_hide_complementary_areas(self):
        x=torch.ones(3,16,160,160)
        body,visible=region_mask(480,600,160,[.25,.25,.75,.75])
        keep=intervene(x,'hide_background',(body,visible),42)
        remove=intervene(x,'hide_person_region',(body,visible),42)
        self.assertTrue(torch.equal(keep[:,:,~visible],x[:,:,~visible]))
        self.assertTrue(torch.equal(remove[:,:,~visible],x[:,:,~visible]))
        self.assertTrue(torch.equal(keep[:,:,body],x[:,:,body]))
        self.assertTrue(torch.equal(remove[:,:,visible&~body],x[:,:,visible&~body]))
        self.assertTrue(torch.equal(x,torch.ones_like(x)))

    def test_static_and_shuffle_preserve_shapes_but_change_time(self):
        x=torch.arange(16)[None,:,None,None].expand(3,16,8,8).float()
        static=intervene(x,'static_middle',None,42)
        shuffled=intervene(x,'shuffle_time',None,'fixed')
        self.assertEqual(static.shape,x.shape)
        self.assertTrue(torch.all(static==8))
        self.assertTrue(torch.equal(shuffled,intervene(x,'shuffle_time',None,'fixed')))
        self.assertEqual(sorted(shuffled[0,:,0,0].tolist()),list(range(16)))
        self.assertFalse(torch.equal(x,shuffled))

    def test_balanced_development_cohort_never_includes_other_partitions(self):
        data={'samples':[dict(id=f'{label}_{band}_{i}',partition=partition,augmentation=False,label=label,
                              duration=[2.5,3.5,5.][band])
                         for partition in ['fit','development','external_validation']
                         for label in (0,1) for band in range(3) for i in range(8)]}
        selected=select_cohort(data)
        self.assertEqual(len(selected),24)
        self.assertTrue(all(r['partition']=='development' for r in selected))
        self.assertEqual(selected,select_cohort({'samples':list(reversed(data['samples']))}))

    def test_roi_and_unknown_conditions_are_rejected(self):
        with self.assertRaises(ValueError):region_mask(480,600,160,[.8,.1,.2,.9])
        with self.assertRaises(ValueError):intervene(torch.ones(3,16,160,160),'unknown',region_mask(480,600,160,[0,0,1,1]),42)

    def test_notebook_cells_compile(self):
        nb=notebook('a'*64)
        for cell in nb['cells']:
            if cell['cell_type']=='code':compile(''.join(cell['source']),'e1-test','exec')

    def test_technical_smoke_cannot_be_reported_as_complete(self):
        rows=[]
        for arm in ('original','augmented'):
            for label in (0,1):
                for condition in CONDITIONS:
                    rows.append(dict(id=str(label),arm=arm,label=label,condition=condition,score=.9 if label else .1,reference_score=.9 if label else .1))
        result=summary(rows,{'models':{arm:{'sha256':'test'} for arm in ('original','augmented')}},True)
        self.assertFalse(result['complete'])
        self.assertEqual(result['cohort_size'],2)
        altered=copy.deepcopy(rows);altered[0]['score']=.7
        with self.assertRaises(ValueError):summary(altered,{'models':{arm:{'sha256':'test'} for arm in ('original','augmented')}},False)


if __name__=='__main__':unittest.main()
