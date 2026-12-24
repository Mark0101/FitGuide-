"""Local, network-free checks on the frozen bundle."""
import unittest,sys,hashlib,csv,json
from pathlib import Path
from phone_live_81 import Phone81
from phone_delta import TrackEvidence,load_delta,ROOT,DEPTH,LEAN,predict,digest
from fit_delta import choose
from diagnose_81 import read
OUT=ROOT/'continuation'

class Tests(unittest.TestCase):
    def test_hashes(self):
        for name in ('SHA256SUMS_R8.txt','SHA256SUMS_R81.txt'):
            if name.endswith('R81.txt') and not (ROOT/name).exists():continue
            for row in (ROOT/name).read_text('utf-8-sig').splitlines():
                sha,path=row.split('  ',1)
                self.assertEqual(sha,digest(ROOT/path),path)
        self.assertEqual(json.loads((OUT/'audit.json').read_bytes())['weights_sha256'],digest(OUT/'weights.json'))

    def test_identity(self):
        h=TrackEvidence();h.update(0.,1,True,'locked');h.history[DEPTH].append((0.,.9))
        h.update(.13,1,False,'missing');self.assertTrue(h.history[DEPTH])
        h.update(.26,2,True,'locked');self.assertFalse(h.history[DEPTH])
        h.history[DEPTH].append((.26,.9));h.update(.35,2,False,'ambiguous')
        self.assertFalse(h.history[DEPTH])
        h.update(.4,2,True,'locked');h.history[DEPTH].append((.4,.9))
        h.update(.71,2,True,'locked');self.assertFalse(h.history[DEPTH])
        session=Phone81(None);session.evidence.history[DEPTH].append((1.,.9))
        session.reset();self.assertFalse(session.evidence.history[DEPTH])

    def test_skip(self):
        m=load_delta()['models'][DEPTH]
        x=dict(score=.72,hit=False,threshold=.75,margin=-.15,x=None,context=2.,eligible=False)
        self.assertEqual(predict(x,m,'sequence'),(.72,False,'r7'))
        x['eligible']=True;self.assertTrue(predict(x,m,'sequence')[1])
        x['context']=None;self.assertFalse(predict(x,m,'sequence')[1])

    def test_selection(self):
        w=load_delta();names=set(w['train_people'])
        for r in read(OUT/'fit.csv'):
            self.assertIn(r['clip'][:11],names)
            self.assertNotEqual(r['clip'],'subject_007_squat_good_diagonal')
        for r in read(OUT/'predictions.csv'):
            self.assertNotIn(r['person'],names)
            if r['task']==LEAN:self.assertEqual(r['r7_score'],r['r81_score'])
        stats=[dict(x,f1=float(x['f1']),fp=int(x['fp']),extra=int(x['extra'])) for x in read(OUT/'validation.csv')]
        for task in (DEPTH,LEAN):self.assertEqual(choose(stats,task)[0],w['choice'][task])

    def test_counts(self):
        table=read(OUT/'metrics.csv')
        for r in table:
            tp,fp,extra,fn,p=(int(r[x]) for x in ('tp','fp','extra','fn','positive'))
            self.assertEqual(tp+fn,p)
            self.assertAlmostEqual(float(r['f1']),2*tp/max(1,tp+p+fp+extra))
        rows=read(OUT/'predictions.csv')
        for m in ('r7','r8','adapt','r81'):
            for r in (t for t in table if t['arm']==m and t['scope']=='all' and t['view']=='diagonal'):
                group=[x for x in rows if x['task']==r['task'] and x['split']==r['split'] and x['view']==r['view']]
                for tag,target in [('1','tp'),('0','fp'),('','extra')]:
                    self.assertEqual(int(r[target]),sum(int(x[m+'_hit']) for x in group if x['label']==tag))

    def test_gates(self):
        for r in read(OUT/'predictions.csv'):
            if r['allowed']=='True':
                self.assertNotEqual(r['confidence'],'低')
                self.assertEqual(r['ready'],'True')
        for r in read(OUT/'blockers.csv'):
            self.assertEqual(int(r['raw_hits']),sum(int(r[k]) for k in ('view_or_lock','suppressed','after_gap','uncertain','display')))
        for r in read(OUT/'phone_gate.csv'):
            self.assertEqual(int(r['low_confidence_hits']),0)
if __name__=='__main__':unittest.main(verbosity=2)
