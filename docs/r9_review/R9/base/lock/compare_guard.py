"""Reuse the station benchmark, with the exact same seeds, labels and detections."""
import argparse,sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verified import VerifiedStation,ConsensusStation,SameBottom
import compare_scale

def run():
    ap=argparse.ArgumentParser()
    for arg in ('calib','cache','output'):ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    compare_scale.OPTIONS=dict(aligned=SameBottom,verified=VerifiedStation,vote=ConsensusStation)
    compare_scale.evaluate(args)
    out=json.loads(args.output.read_text(encoding='utf8'))
    frozen=json.loads((HERE/'scale.json').read_text(encoding='utf8'))
    for kind in ('mix','single'):
        for split in ('val','test'):
            assert out[kind][split]['aligned']==frozen[kind][split]['aligned']
    for name in ['verified.py','compare_guard.py']:
        out['sha256'][name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':run()
