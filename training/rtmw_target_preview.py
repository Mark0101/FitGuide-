"""Loopback-only target selection and RTMW review tool; never a training service."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
import threading
import time
from urllib.parse import urlparse,parse_qs,unquote
import uuid
import cv2
import numpy as np
try:
    from . import rtmw_pose_pilot as pose,rtmw_runtime
    from . import rtmw_target_tracking as tracking
    from .check_rtmw_flip import unflip,consistency_mask
except ImportError:
    import rtmw_pose_pilot as pose,rtmw_runtime,rtmw_target_tracking as tracking
    from check_rtmw_flip import unflip,consistency_mask

ROOT=pose.ROOT
LIMIT=256*1024*1024


class PreviewServer(ThreadingHTTPServer):
    allow_reuse_address=False
    def server_bind(self):
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()


def read_frame(path,index):
    cap=cv2.VideoCapture(str(path))
    try:
        if index<0 or index>=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):raise ValueError('Frame out of range')
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=cap.read()
        if not ok:raise ValueError('Cannot decode frame')
        return image
    finally:cap.release()


def metadata(path):
    cap=cv2.VideoCapture(str(path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,image=cap.read()
        if not ok or not np.isfinite(fps) or fps<=0 or count<=0:raise ValueError('Video cannot be decoded')
        if count/fps>120:raise ValueError('First version accepts clips up to 120 seconds')
        h,w=image.shape[:2]
        return dict(fps=fps,frame_count=count,width=w,height=h,duration=count/fps)
    finally:cap.release()


class Preview:
    def __init__(self,output,assets):
        self.output=output.resolve();self.assets=assets.resolve();self.output.mkdir(parents=True,exist_ok=True)
        self.pool=ThreadPoolExecutor(max_workers=1);self.lock=threading.RLock();self.jobs={};self.model=None
        self.signature=hashlib.sha256(('preview_raw_v1'+pose.sha256(self.assets/'reference.json')+
            pose.sha256(Path(pose.__file__))+pose.sha256(Path(rtmw_runtime.__file__))+pose.sha256(Path(tracking.__file__))).encode()).hexdigest()

    def info(self,ident):
        if not re.fullmatch('[a-f0-9]{64}',ident):raise ValueError('Invalid video ID')
        return json.loads((self.output/ident/'video.json').read_text(encoding='utf-8'))

    def register(self,path,name):
        meta=metadata(path);ident=pose.sha256(path);folder=self.output/ident;folder.mkdir(exist_ok=True)
        value=dict(id=ident,name=name,source=str(path.resolve()),source_sha256=ident,**meta)
        pose.save(folder/'video.json',value)
        return {k:v for k,v in value.items() if k!='source'}

    def demo(self,ident):
        dataset=json.loads((ROOT/'work/md_m2_data/dataset.json').read_text(encoding='utf-8'))
        rows=[r for r in dataset['samples'] if r['id']==ident and r['partition']=='fit' and not r.get('augmentation')]
        if len(rows)!=1:raise ValueError('Demo must be a fit original')
        return self.register(ROOT/'work/md_m2_data'/rows[0]['path'],ident)

    def submit(self,kind,args):
        with self.lock:
            if sum(j['status'] in ('queued','running') for j in self.jobs.values())>=4:raise ValueError('Please wait for the current jobs')
            ident=uuid.uuid4().hex;self.jobs[ident]=dict(id=ident,status='queued',kind=kind,completed=0,total=0,message='等待处理')
        self.pool.submit(self.work,ident,kind,copy.deepcopy(args));return dict(job_id=ident)

    def update(self,job,**values):
        with self.lock:self.jobs[job].update(values)

    def predictor(self,job):
        if self.model is None:
            self.update(job,message='首次载入RTMW与GPU环境，可能需要数分钟')
            self.model=rtmw_runtime.estimator(self.assets)
        return self.model

    def frame_prediction(self,info,index,job):
        cache=self.output/info['id']/self.signature/'raw'/f'{index:08d}.json'
        if cache.exists():return json.loads(cache.read_text(encoding='utf-8'))
        image=read_frame(info['source'],index);model=self.predictor(job);f=model(image)
        f.update(frame_index=index,appearance=[tracking.appearance(image,b) for b in f['bboxes']])
        pose.save(cache,f);return f

    def work(self,job,kind,args):
        self.update(job,status='running',message='读取视频')
        try:
            info=self.info(args['video_id'])
            if pose.sha256(Path(info['source']))!=info['source_sha256']:raise ValueError('Source video changed')
            index=args['frame_index']
            if type(index)!=int or not 0<=index<info['frame_count']:raise ValueError('Frame out of range')
            if kind=='candidates':
                image=read_frame(info['source'],index);model=self.predictor(job)
                boxes=np.asarray(model.detector(image),np.float32).reshape(-1,4)
                if len(boxes):
                    boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,info['width']);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,info['height'])
                    boxes=boxes[((boxes[:,2:]-boxes[:,:2])>=16).all(1)]
                result=dict(video_id=info['id'],frame_index=index,bboxes=boxes.tolist(),signature=self.signature)
                pose.save(self.output/info['id']/'candidates'/f'{index:08d}.json',result)
            else:result=self.analyze(info,index,args,job)
            self.update(job,status='complete',result=result,message='完成')
        except Exception as exc:
            self.update(job,status='failed',error=f'{type(exc).__name__}: {exc}',message='处理失败')

    def analyze(self,info,index,args,job):
        began=time.monotonic()
        candidate=json.loads((self.output/info['id']/'candidates'/f'{index:08d}.json').read_text(encoding='utf-8'))
        choice=args['candidate_index']
        if candidate['signature']!=self.signature or type(choice)!=int or not 0<=choice<len(candidate['bboxes']):raise ValueError('Refresh candidate boxes')
        anchor=candidate['bboxes'][choice]
        step=max(1,round(info['fps']/tracking.POLICY['preview_fps']))
        indices=sorted(set(range(0,info['frame_count'],step))|{info['frame_count']-1,index}|
            set(np.clip(np.rint(np.linspace(0,info['duration'],32,endpoint=False)*info['fps']).astype(int),0,info['frame_count']-1).tolist()))
        frames=[];self.update(job,total=len(indices)*2,message='提取跟踪画面与候选骨架')
        for number,i in enumerate(indices):
            frames.append(self.frame_prediction(info,i,job));self.update(job,completed=number+1,message='提取跟踪画面与候选骨架')
        trace=tracking.follow(frames,index,anchor,info['fps']);results=[]
        for number,(f,t) in enumerate(zip(frames,trace)):
            k=t['detection_index'];row=dict(t,bbox=None,points=np.zeros((23,2)).tolist(),scores=[0.]*23,mask=[False]*23,
                pose_status='unavailable',warnings=[])
            if k is not None:
                p,s,mask,warnings=tracking.screened_pose(f,k,info['width'],info['height']);box=f['bboxes'][k]
                flipfile=self.output/info['id']/self.signature/'flip'/f'{f["frame_index"]:08d}_{k}.json'
                if flipfile.exists():alt=json.loads(flipfile.read_text(encoding='utf-8'))
                else:
                    image=read_frame(info['source'],f['frame_index']);w=info['width'];b=np.asarray(box)
                    flipped=np.array([w-b[2],b[1],w-b[0],b[3]])[None]
                    ap,ass=self.predictor(job).pose(cv2.cvtColor(cv2.flip(image,1),cv2.COLOR_BGR2RGB),bboxes=flipped)
                    ap,ass=unflip(ap[0,:23],ass[0,:23],w);alt=dict(points=ap.tolist(),scores=ass.tolist());pose.save(flipfile,alt)
                raw=np.asarray(f['keypoints'][k])[:23];raws=np.asarray(f['scores'][k])[:23]
                consistent,_=consistency_mask(raw,raws,np.asarray(alt['points']),np.asarray(alt['scores']),info['width'],info['height'],box[3]-box[1])
                mask&=consistent;p[~mask]=0;s[~mask]=0
                legs=mask[[11,13,15,17]].all() or mask[[12,14,16,20]].all()
                row.update(bbox=box,points=p.tolist(),scores=s.tolist(),mask=mask.tolist(),
                    pose_status='candidate' if legs else 'partial',warnings=warnings+['pose_needs_visual_review'])
            results.append(row);self.update(job,completed=len(indices)+number+1,message='检查目标骨架翻转一致性与遮挡')
        result=dict(run_id=job,video_id=info['id'],source_sha256=info['source_sha256'],metadata={k:info[k] for k in ('width','height','fps','frame_count','duration')},
            selection=dict(frame_index=index,bbox=anchor,source='user_click',candidate_index=choice),signature=self.signature,
            tracking_code_sha256=pose.sha256(Path(tracking.__file__)),policy=tracking.POLICY,frames=results,annotations=[],
            status_counts={s:sum(r['status']==s for r in results) for s in ('tracked','uncertain','lost')},
            formal_training_ready=False,fusion_training_allowed=False,keypoint_accuracy_evaluated=False,
            elapsed_seconds=time.monotonic()-began,
            notice='颜色/运动关联与翻转一致性均不能保证身份或关节准确；模糊补边等相关错误仍需视觉核查。')
        pose.save(self.output/info['id']/'runs'/(job+'.json'),result);return result

    def review(self,args):
        info=self.info(args['video_id']);run=args['run_id']
        if not re.fullmatch('[a-f0-9]{32}',run):raise ValueError('Invalid run ID')
        path=self.output/info['id']/'runs'/(run+'.json');result=json.loads(path.read_text(encoding='utf-8'))
        notes=args['annotations']
        if not isinstance(notes,list) or len(notes)>1000:raise ValueError('Invalid annotations')
        for n in notes:
            if type(n.get('frame_index'))!=int or not 0<=n['frame_index']<info['frame_count'] or n.get('kind') not in ('wrong_person','bad_pose','note') or not isinstance(n.get('text'),str) or len(n['text'])>2000:raise ValueError('Invalid annotation')
        result['annotations']=notes;pose.save(path,result)
        with self.lock:
            if run in self.jobs:self.jobs[run]['result']=result
        return result


class Handler(BaseHTTPRequestHandler):
    server_version='FitGuidePreview/1'
    def log_message(self,fmt,*args):pass
    @property
    def app(self):return self.server.app
    def send(self,value,status=200,mime='application/json; charset=utf-8'):
        body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8') if not isinstance(value,bytes) else value
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
    def do_GET(self):
        try:
            route=urlparse(self.path);q=parse_qs(route.query)
            if route.path=='/':return self.send(Path(__file__).with_name('rtmw_target_preview.html').read_bytes(),mime='text/html; charset=utf-8')
            if route.path=='/api/frame':
                info=self.app.info(q['video_id'][0]);index=int(q['frame_index'][0]);im=read_frame(info['source'],index)
                ok,data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])
                if not ok:raise ValueError('JPEG encode failed')
                return self.send(data.tobytes(),mime='image/jpeg')
            if route.path=='/api/job':
                with self.app.lock:result=copy.deepcopy(self.app.jobs[q['id'][0]])
                return self.send(result)
            if route.path=='/api/export':
                info=self.app.info(q['video_id'][0]);run=q['run_id'][0]
                if not re.fullmatch('[a-f0-9]{32}',run):raise ValueError('Invalid run ID')
                return self.send((self.app.output/info['id']/'runs'/(run+'.json')).read_bytes())
            self.send(dict(error='Not found'),404)
        except (ValueError,KeyError,FileNotFoundError) as exc:self.send(dict(error=str(exc)),400)
        except Exception as exc:self.send(dict(error=f'{type(exc).__name__}: {exc}'),500)
    def do_POST(self):
        try:
            # Only this loopback page may issue state-changing browser requests.
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=LIMIT:raise ValueError('Upload must be 1 byte to 256 MiB')
            if self.headers.get('X-Preview-Request')!='1':
                if length<=64*1024:self.rfile.read(length)
                raise ValueError('Missing preview request header')
            if self.path=='/api/upload':
                path=self.app.output/(uuid.uuid4().hex+'.upload');digest=hashlib.sha256()
                with path.open('xb') as f:
                    remaining=length
                    while remaining:
                        block=self.rfile.read(min(1024*1024,remaining))
                        if not block:raise ValueError('Incomplete upload')
                        f.write(block);digest.update(block);remaining-=len(block)
                metadata(path);ident=digest.hexdigest();folder=self.app.output/ident;folder.mkdir(exist_ok=True)
                target=folder/'source.video'
                if target.exists():path.unlink()
                else:path.rename(target)
                return self.send(self.app.register(target,unquote(self.headers.get('X-File-Name','Uploaded video'))))
            if length>64*1024:raise ValueError('JSON request too large')
            args=json.loads(self.rfile.read(length))
            if self.path=='/api/stop':
                with self.app.lock:
                    if any(j['status'] in ('queued','running') for j in self.app.jobs.values()):raise ValueError('Wait for active jobs before stopping')
                self.send(dict(stopped=True));threading.Thread(target=self.server.shutdown,daemon=True).start();return
            if self.path=='/api/demo':return self.send(self.app.demo(args['sample_id']))
            if self.path in ('/api/candidates','/api/track'):return self.send(self.app.submit('candidates' if self.path.endswith('candidates') else 'track',args))
            if self.path=='/api/review':return self.send(self.app.review(args))
            self.send(dict(error='Not found'),404)
        except (ValueError,KeyError,FileNotFoundError) as exc:self.send(dict(error=str(exc)),400)
        except Exception as exc:self.send(dict(error=f'{type(exc).__name__}: {exc}'),500)


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766);p.add_argument('--output',type=Path,default=ROOT/'work/rtmw_target_preview')
    p.add_argument('--assets',type=Path,default=ROOT/'work/rtmw_assets');a=p.parse_args()
    app=Preview(a.output,a.assets);server=PreviewServer(('127.0.0.1',a.port),Handler);server.app=app
    print(f'TARGET_PREVIEW_READY http://127.0.0.1:{a.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();app.pool.shutdown(wait=True)


if __name__=='__main__':main()
