"""Local regression checks. No personal recordings, GUI or network required."""
import io,csv,json,unittest
from phone_live_9 import Recorder
from phone_delta import digest,ROOT
from evidence9 import np,contained
from confirm9 import Confirm,Phone9,link,routed,LEAN
from view9 import load9,View9
from diagnose_81 import read
OUT=ROOT/'study9'

def frame(t,token=1,kind='direct'):
    return dict(t=t,token=token,kind=kind,view='diagonal',state='locked',
                pose=np.zeros((17,3)),span=100.,foot=np.array([25.,20.]),global_single=True)

def waiting():
    c=Confirm();c.history.append(frame(0.))
    c.pending=(dict(original=0.,global_single=True,arms=[]),2)
    return c

class Tests(unittest.TestCase):
    def test_two_required(self):
        c=waiting();self.assertEqual(c.step(frame(.08),[]),[])
        v=c.step(frame(.16),[])[0];self.assertEqual(v['reason'],'confirmed')
        self.assertAlmostEqual(v['additional_delay_s'],.16)
        self.assertFalse(c.finish())

    def test_reject_identity_or_motion(self):
        for f in (frame(.08,2),frame(.08,1,'weak'),dict(frame(.08),view='side'),
                  frame(.42),dict(frame(.08),foot=np.array([95.,80.]))):
            c=waiting();self.assertEqual(c.step(f,[])[0]['reason'],'cancelled')
            self.assertIsNone(c.pending)

    def test_no_early_confirmation(self):
        c=waiting();c.step(frame(.15),[])
        self.assertEqual(c.finish()[0]['reason'],'eof')
        p=Phone9(None);p.verify=waiting();p.reset();self.assertIsNone(p.verify.pending)
        self.assertFalse(p.verify.history)

    def test_solo(self):
        a=np.array([[0,0,100,200,.75],[1,1,100,200,.66]])
        self.assertEqual(len(contained(a,200)),2)
        a[1,4]=.26;self.assertEqual(len(contained(a,200)),1)
        a[1,0]=160;a[1,2]=260;self.assertEqual(len(contained(a,200)),2)

    def test_veto(self):
        e=dict(results={LEAN:dict(suppressed=False)},r81_research={LEAN:dict(hit=True,confidence='中')})
        for old in ('unknown','side','front'):
            f,mod=routed(dict(frame(0.),view=old),[e],'diagonal')
            self.assertEqual(mod[0]['r81_research'][LEAN]['would_display'],old=='front')
            self.assertNotIn('would_display',e['r81_research'][LEAN])
        e['results'][LEAN]['suppressed']=True
        f,mod=routed(dict(frame(0.),view='front'),[e],'diagonal')
        self.assertFalse(mod[0]['r81_research'][LEAN]['would_display'])

    def test_data(self):
        splits=json.loads((ROOT/'results/split.json').read_bytes())
        w=load9();self.assertEqual(w['participants'],splits['train'])
        self.assertFalse(w['production_enabled'])
        v=read(OUT/'view_guard.csv')
        self.assertTrue(all(int(r['diagonal'])==0 for r in v if r['view']!='diagonal'))
        self.assertEqual(sum(int(r['locked_samples']) for r in v),9632)
        self.assertTrue(all(r['source']!='extra' for r in read(OUT/'combined_events.csv') if r['combined']=='1'))

    def test_metrics(self):
        rows=read(OUT/'combined_events.csv')
        for r in rows:
            if r['reason']=='confirmed':self.assertTrue(0<float(r['delay'])<=.36)
            self.assertLessEqual(int(r['baseline']),int(r['combined']))
        for m in read(OUT/'combined_metrics.csv'):
            if m['scope']!='all':continue
            hits=[r for r in rows if r['clip'].endswith(m['view']) and r['mode']==m['mode'] and r['split']==m['split'] and r[m['arm']]=='1']
            self.assertEqual(int(m['tp']),sum(r['y']=='1' for r in hits))
            self.assertEqual(int(m['fp']),sum(r['y']=='0' for r in hits))
            self.assertEqual(int(m['tp'])+int(m['fn']),int(m['positive']))

    def test_checksums(self):
        manifest=ROOT/'SHA256SUMS_R9.txt'
        if manifest.exists():
            for line in manifest.read_text(encoding='utf8').splitlines():
                h,f=line.split('  ',1);self.assertEqual(digest(ROOT/f),h)
        self.assertEqual(digest(OUT/'view_weights.json'),'6af3e6677455054cf484d3839825c8b7441569c996f640a72d174fe2c0f4771f')

if __name__=='__main__':unittest.main(verbosity=2)
