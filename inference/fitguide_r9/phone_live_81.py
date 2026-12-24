"""Single-phone R8.1 shadow endpoint. Never turns a blocked alarm into a live suggestion."""
import argparse,json
from pathlib import Path
from phone_live import PhoneSession,load,run
from phone_delta import ROOT,TrackEvidence,load_delta,predict
from live import Preview

def load_cpu(threads=1):
    if threads==1:return load(ROOT/'base/models')
    if not 1<threads<=8:raise ValueError('CPU threads must be 1 to 8')
    import onnxruntime as ort
    from rtmpose import Rtmpose
    class ParallelCPU(Rtmpose):
        def __init__(self):
            self.preserve_aspect=True;self.det_thresh=.4;self.kpt_thresh=.3
            options=ort.SessionOptions()
            options.intra_op_num_threads=threads;options.inter_op_num_threads=1
            options.add_session_config_entry('session.intra_op.allow_spinning','0')
            def open_model(name):
                return ort.InferenceSession(str(ROOT/'base/models'/name),sess_options=options,providers=['CPUExecutionProvider'])
            self.det=open_model('rtmdet_nano_end2end.onnx');self.pose=open_model('rtmpose_m_end2end.onnx')
    return ParallelCPU()

class Phone81(PhoneSession):
    def __init__(self,net,weight_file=None):
        self.delta=load_delta(weight_file)
        super().__init__(net)

    def reset(self):
        super().reset()
        self.evidence=TrackEvidence()

    def step(self,t,img,point=None,*,det=None):
        events=super().step(t,img,point,det=det)
        direct=self.state=='locked' and self.primary.source=='direct' and self.last_clear==t
        self.evidence.update(t,self.primary.selector.generation,direct,self.state)
        for event in events:
            for k,old in event.get('results',{}).items():
                feature=self.evidence.describe(event,t,self.window,k,direct)
                arm=self.delta['choice'][k]
                model=self.delta['models'][k]
                score,hit,source=predict(feature,model,arm)
                alt,alt_hit,alt_source=predict(feature,model,'adapt')
                status=event['phone_display']['tasks'][k]['status']
                review=bool(hit and status=='uncertain' and direct and not old.get('suppressed')
                            and not event.get('provisional_history'))
                event.setdefault('r81_research',{})[k]=dict(
                    production_enabled=False,arm=arm,source=source,score=score,hit=hit,
                    threshold=old['threshold'],confidence=feature['confidence'],gate=status,
                    would_display=bool(hit and status=='r7_reference'),review_only=review,
                    after_gap=bool(event.get('after_gap')),changed=bool(hit!=old['hit']),
                    adapted=dict(score=alt,hit=alt_hit,source=alt_source))
        return events

class ReviewPreview(Preview):
    """Use gated display; never show shadow-only fault flags as instructions."""
    def display_events(self,t,events):
        self.now=t
        for e in events:
            for k,r in e.get('r81_research',{}).items():
                label='Depth' if k=='shallow_depth' else 'Lean'
                if r['gate']=='unconfirmed_view':msg='check angle'
                elif r['gate']!='r7_reference':msg='unconfirmed'
                else:msg='flag' if r['would_display'] else 'no flag'
                self.hud[label]=(t,msg,'low' if r['confidence']=='低' else 'medium')

def main():
    ap=argparse.ArgumentParser(description='FitGuide R8.1 shadow evaluation')
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--camera',type=int);src.add_argument('--video',type=Path)
    init=ap.add_mutually_exclusive_group(required=True)
    init.add_argument('--pick',action='store_true');init.add_argument('--point',nargs=2,type=float)
    ap.add_argument('--show',action='store_true');ap.add_argument('--start',type=float,default=0.)
    ap.add_argument('--samples',type=int,default=0);ap.add_argument('--report',type=Path)
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--threads',type=int,default=1,choices=range(1,9))
    a=ap.parse_args();a.profile='safe';a.peak=12.;a.view='diagonal'
    if a.report and (a.report.exists() or not a.report.parent.is_dir()):ap.error('Use a new report file')
    if a.video and not a.video.is_file():ap.error('Video missing')
    # Only this CLI process changes the R7 preview class. No upstream source edits.
    import run as legacy
    legacy.Preview=ReviewPreview
    run(a,engine=Phone81(load_cpu(a.threads),a.weights))
if __name__=='__main__':main()
