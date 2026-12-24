"""Local phone stream, current R8.1 UI plus optional R9 review-only timestamps."""
from pathlib import Path
from contextlib import ExitStack
import csv,argparse
from phone_live_81 import load_cpu,ReviewPreview
from confirm9 import Phone9
import run as runtime

FIELDS=('selection','bottom_s','original_emitted_s','review_s','origin','result','added_wait_s','human_vote','notes')

class Recorder(Phone9):
    def __init__(self,net,writer=None,*,solo_review=False):
        self.writer=writer
        super().__init__(net,solo_review=solo_review)
    def step(self,t,img,point=None,*,det=None):
        ev=super().step(t,img,point,det=det)
        if self.writer:
            for e in ev:
                if 'r9_angle_study' in e:
                    r=e['r9_angle_study']
                    if r['candidate'] and not r['baseline']:
                        self.writer.writerow((self.selections,round(e['bottom_s'],3),round(t,3),round(t,3),
                                              'view','review_only',0,'',''))
                if e.get('event')=='r9_review' and e['reason']=='confirmed':
                    self.writer.writerow((self.selections,round(e['bottom'],3),round(e['original'],3),
                                         round(t,3),'recheck','review_only',round(e['additional_delay_s'],3),'',''))
        return ev

def main():
    ap=argparse.ArgumentParser(description='FitGuide R9 research queue. UI = R8.1.')
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--video',type=Path);source.add_argument('--camera',type=int)
    who=ap.add_mutually_exclusive_group(required=True)
    who.add_argument('--pick',action='store_true');who.add_argument('--point',nargs=2,type=float)
    ap.add_argument('--show',action='store_true');ap.add_argument('--threads',type=int,choices=range(1,9),default=4)
    ap.add_argument('--start',type=float,default=0.);ap.add_argument('--samples',type=int,default=0)
    ap.add_argument('--solo-review',action='store_true',help='Known single-exerciser video files only')
    ap.add_argument('--review-csv',type=Path);ap.add_argument('--report',type=Path)
    a=ap.parse_args();a.profile='safe';a.peak=12.;a.view='diagonal'
    if a.solo_review and a.camera is not None:ap.error('Solo analysis is restricted to single-person recordings')
    if a.video is not None and not a.video.is_file():ap.error('Missing video')
    paths=[p.resolve() for p in (a.review_csv,a.report) if p]
    if len(set(paths))!=len(paths) or any(p.exists() or not p.parent.is_dir() for p in paths):ap.error('Use new, separate output files')
    net=load_cpu(a.threads)
    with ExitStack() as ctx:
        log=None
        if a.review_csv:
            log=csv.writer(ctx.enter_context(a.review_csv.open('x',encoding='utf-8-sig',newline='')))
            log.writerow(FIELDS)
        runtime.Preview=ReviewPreview
        runtime.run(a,engine=Recorder(net,log,solo_review=a.solo_review))
if __name__=='__main__':main()
