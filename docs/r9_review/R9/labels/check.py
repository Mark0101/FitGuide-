"""Synthetic ballots exercise resumed sessions and dispute handling without raw videos."""
from pathlib import Path
import contextlib,csv,io,json,sys,unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import blind

class Review(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.job=self.root/'test'
        self.job.mkdir()
        (self.root/'labels_raw.csv').write_text('schema\n',encoding='utf-8')
        self.ids=['r1','r2','r3','r4','r5','r6']
        self.rows=[dict(id=i) for i in self.ids]
        index=dict(rows=self.rows,labels_sha256=blind.digest(self.root/'labels_raw.csv'))
        (self.job/'private_index.json').write_text(json.dumps(index),encoding='utf-8')
        for r in blind.RATERS:
            blind.write(self.job/(r+'_blank.csv'),['id','code'],self.rows)
    def test_resume_and_resolution(self):
        with patch.object(blind,'frames',return_value=([None],15)),patch.object(blind,'play',side_effect=['1','3',None]):
            blind.review(self.job,self.root,'A')
        self.assertEqual(blind.ballots(self.job,self.ids,'A')[1],{'r1':'1','r2':'3'})
        with patch.object(blind,'frames',return_value=([None],15)),patch.object(blind,'play',side_effect=['o','4','u',None]):
            blind.review(self.job,self.root,'A')
        blind.write(self.job/'B_votes.csv',['id','code'],[dict(id=i,code=k) for i,k in zip(self.ids,'13o321')])
        with patch.object(blind,'frames',return_value=([None],15)),patch.object(blind,'play',side_effect=['4','o']) as calls:
            blind.review(self.job,self.root,'C')
            self.assertEqual(calls.call_count,2)
        out=self.root/'comparison.csv'
        with contextlib.redirect_stdout(io.StringIO()):
            blind.combine(self.job,out)
        records=blind.read(out)
        self.assertEqual([x['status'] for x in records],['agreed','agreed','unclear','adjudicated','adjudicated_unclear','pending'])
        self.assertEqual([x['forward_lean_draft'] for x in records],['0','1','','1','',''])
        with self.assertRaises(FileExistsError):blind.combine(self.job,out)
    def test_invalid_votes(self):
        for r,bad in zip(blind.RATERS,(['r1','1','r1','1'],['rx','1'],['r1','bad'])):
            blind.write(self.job/(r+'_votes.csv'),['id','code'],[dict(id=i,code=c) for i,c in zip(bad[::2],bad[1::2])])
            with self.assertRaises(ValueError):blind.ballots(self.job,self.ids,r)
    def test_tampering(self):
        (self.root/'labels_raw.csv').write_text('changed')
        with self.assertRaises(ValueError):blind.load(self.job,self.root)
if __name__=='__main__':unittest.main(verbosity=2)
