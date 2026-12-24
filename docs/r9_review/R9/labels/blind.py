"""Local independent review. No images, model outputs or old labels in voter files."""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, json, math, random, re, secrets

FOCUS = {'subject_026_squat_good_diagonal', 'subject_009_squat_good_diagonal'}
CONTROLS = {'subject_026_squat_bad_diagonal': 'paired_form', 'subject_009_squat_bad_side': 'visibility'}
RATERS = ('A','B','C')
CODES = {'1':'stable', '2':'inclined_stable', '3':'abrupt_drop', '4':'hips_first',
         'o':'occluded','t':'target_uncertain','n':'not_a_full_rep','u':'unclear'}
VERDICT = {'1':'0','2':'0','3':'1','4':'1'}
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(path,fields,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(calib,sheet,work):
    records=read(sheet)
    original={(r['clip'],int(r['rep'])) for r in records}
    clips={k for k,_ in original}
    meta=calib/'labels_raw.csv'
    selected={}
    for r in read(meta):
        clip=r['clip_id']
        if clip not in clips|set(CONTROLS):continue
        if not re.fullmatch(r'subject_\d+_squat_(good|bad)_(side|diagonal)',clip):
            raise ValueError('Unexpected clip name')
        key=(clip,int(r['rep_idx']))
        if key in selected:raise ValueError('Duplicate clip and repetition index in labels')
        times=[float(r[k]) for k in ('descent_start_s','bottom_start_s','bottom_end_s','ascent_end_s','duration_s')]
        if not all(map(math.isfinite,times)) or not 0<=times[0]<=times[1]<=times[2]<=times[3]<=times[4]+.01:
            raise ValueError('Bad time information')
        start,b,e,end,duration=times
        if end<=start or end-start>12:raise ValueError('Check repetition duration')
        if not (calib/'videos_squat'/(clip+'.mp4')).is_file():raise IOError('Source video absent')
        selected[key]=(max(0,start-.60),start,(b+e)/2,end,min(duration,end+.60),r['phase_source'])
    if not original<=set(selected) or not FOCUS<=clips:raise ValueError('Audit worksheet and dataset do not match')
    focused={k for k in selected if k[0] in FOCUS}
    if clips & set(CONTROLS):raise ValueError('Expected controls outside the original list')
    entries=[]
    for key,(start,down,mid,up,end,phase) in selected.items():
        clip,rep=key
        group=CONTROLS.get(clip,'original' if key in original else 'focus_added' if key in focused else 'coverage_added')
        entries.append(dict(id=secrets.token_hex(10),clip=clip,rep=rep,start=start,down=down,
                            mid=mid,up=up,end=end,group=group,focus=key in focused))
    report=dict(sheet_rows=len(records),sheet_unique=len(original),sheet_clips=len(clips),
                focus=len(focused),overlap=len(focused&original),union=len(focused|original),
                full_original_clips=sum(k[0] in clips for k in selected),
                groups=dict(Counter(x['group'] for x in entries)),total=len(entries),
                clips=len({k[0] for k in selected}),phase_sources=dict(Counter(x[-1] for x in selected.values())))
    work.mkdir(parents=True,exist_ok=False)
    random.SystemRandom().shuffle(entries)
    index=dict(sheet_sha256=digest(sheet),labels_sha256=digest(meta),report=report,rows=entries)
    with (work/'private_index.json').open('x',encoding='utf-8') as f:json.dump(index,f,indent=2)
    for rater in RATERS:
        ids=[x['id'] for x in entries]
        random.SystemRandom().shuffle(ids)
        write(work/(rater+'_blank.csv'),['id','code'],[dict(id=i,code='') for i in ids])
    print(json.dumps(report))

def load(work,calib=None):
    data=json.loads((work/'private_index.json').read_text(encoding='utf-8'))
    if calib is not None and data['labels_sha256']!=digest(calib/'labels_raw.csv'):
        raise ValueError('The source time index has changed. Generate a new job.')
    rows={r['id']:r for r in data['rows']}
    if len(rows)!=len(data['rows']):raise ValueError('Duplicate anonymous key')
    return rows

def ballots(work,rows,rater):
    order=[r['id'] for r in read(work/(rater+'_blank.csv'))]
    if len(order)!=len(rows) or set(order)!=set(rows):raise ValueError('Wrong or duplicated ballot IDs')
    path=work/(rater+'_votes.csv')
    votes={}
    if path.exists():
        for item in read(path):
            i,code=item['id'],item['code']
            if i not in rows or i in votes or code not in CODES:raise ValueError('Unknown or duplicate vote')
            votes[i]=code
    return order,votes

def decide(a,b,c=None):
    if not a or not b:return 'pending',''
    # When the descriptive codes conflict, request adjudication even within the same binary class.
    if a!=b:
        if not c:return 'disputed',''
        return ('adjudicated',VERDICT[c]) if c in VERDICT else ('adjudicated_unclear','')
    return ('agreed',VERDICT[a]) if a in VERDICT else ('unclear','')

def combine(work,out):
    rows=load(work)
    a,b,c=[ballots(work,rows,r)[1] for r in RATERS]
    data=[]
    for i,r in rows.items():
        x,y,z=(d.get(i,'') for d in (a,b,c))
        if z and (not x or not y or x==y):raise ValueError('Unexpected third vote')
        status,label=decide(x,y,z)
        data.append(dict(id=i,A=x,B=y,disagreement=int(x!=y) if x and y else '',C=z,
                         status=status,forward_lean_draft=label))
    counts=Counter(r['status'] for r in data)
    pairs=[(VERDICT[a[i]],VERDICT[b[i]]) for i in rows if a.get(i) in VERDICT and b.get(i) in VERDICT]
    n=len(pairs)
    rate=sum(x==y for x,y in pairs)/n if n else None
    expected=(sum(sum(x==k for x,y in pairs)*sum(y==k for x,y in pairs) for k in ('0','1'))/n**2 if n else None)
    kappa=(rate-expected)/(1-expected) if n and expected<1 else None
    write(out,list(data[0]),data)
    print(json.dumps(dict(status=counts,complete_AB=len(set(a)&set(b)),both_gradable=n,
                          binary_agreement=rate,kappa=kappa,reviewed_labels=sum(bool(r['forward_lean_draft']) for r in data))))

def frames(calib,r):
    import cv2
    cap=cv2.VideoCapture(str(calib/'videos_squat'/(r['clip']+'.mp4')))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 7<=fps<=120:raise IOError('Check local video')
        first=max(0,int(r['start']*fps))
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):raise IOError('Seek failed')
        images=[]
        for i in range(first,math.ceil(r['end']*fps)):
            ok,frame=cap.read()
            if not ok:break
            h,w=frame.shape[:2]
            scale=min(1,880/w,560/h)
            small=cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            images.append((i/fps,small))
        if not images or images[-1][0]+1/fps+.01<r['up']:raise IOError('Review window is truncated')
        return images,fps
    finally:cap.release()

def play(video,fps,row,num,total):
    import cv2,numpy as np
    name='FitGuide | Local blinded review'
    i=0
    paused=False
    selected=''
    while True:
        t,img=video[i]
        h,w=img.shape[:2]
        canvas=np.full((h+165,960,3),25,'uint8')
        x=(960-w)//2
        canvas[36:36+h,x:x+w]=img
        def text(y,s,color=(242,242,242)):
            cv2.putText(canvas,s,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.53,color,1,cv2.LINE_AA)
        text(24,f'{num}/{total}   '+('REVIEW THIS REP' if row['down']<=t<=row['up'] else 'Context'),(100,235,210))
        text(h+63,'1 Stable   2 Inclined, stable   3 Abrupt trunk drop   4 Hips rise first')
        text(h+89,'O Occluded   T Wrong/uncertain person   N Not a full squat   U Cannot tell')
        text(h+115,'Space pause   A/D step   Enter save   Q exit before saving')
        text(h+144,'Selected: '+CODES.get(selected,'--'),(105,220,255))
        cv2.imshow(name,canvas)
        key=cv2.waitKey(35 if paused else max(1,round(1000/fps)))&255
        code=chr(key).lower()
        if code=='q' or key==27 or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:return None
        if code in CODES:selected=code
        if key in (13,10) and selected:return selected
        if key==32:paused=not paused
        if code in ('a','d'):
            paused=True
            i=(i+(-1 if code=='a' else 1))%len(video)
        elif not paused:i=(i+1)%len(video)

def review(work,calib,rater):
    import cv2
    rows=load(work,calib)
    order,done=ballots(work,rows,rater)
    if rater=='C':
        a,b=[ballots(work,rows,r)[1] for r in ('A','B')]
        order=[i for i in order if i in a and i in b and a[i]!=b[i]]
    if not set(order)-set(done):
        print('No pending rows for this reviewer')
        return
    path=work/(rater+'_votes.csv')
    try:
        with path.open('a',encoding='utf-8',newline='') as f:
            w=csv.writer(f)
            if not f.tell():w.writerow(['id','code'])
            for j,i in enumerate(order,1):
                if i in done:continue
                video,fps=frames(calib,rows[i])
                vote=play(video,fps,rows[i],j,len(order))
                if not vote:return
                w.writerow([i,vote])
                f.flush()
    finally:cv2.destroyAllWindows()

def main():
    ap=argparse.ArgumentParser()
    cmd=ap.add_subparsers(dest='cmd',required=True)
    for op in ('prepare','review','combine','check'):
        p=cmd.add_parser(op)
        p.add_argument('work',type=Path)
        if op!='combine':p.add_argument('calib',type=Path)
        if op=='prepare':p.add_argument('sheet',type=Path)
        if op=='review':p.add_argument('rater',choices=RATERS)
        if op=='combine':p.add_argument('out',type=Path)
    a=ap.parse_args()
    if a.cmd=='prepare':prepare(a.calib,a.sheet,a.work)
    elif a.cmd=='combine':combine(a.work,a.out)
    elif a.cmd=='review':review(a.work,a.calib,a.rater)
    else:
        import cv2
        cv2.setNumThreads(1)
        rows=load(a.work,a.calib)
        for r in RATERS:ballots(a.work,rows,r)
        total=0
        for row in rows.values():
            video,fps=frames(a.calib,row)
            total+=len(video)
        print(json.dumps(dict(checked=len(rows),frames=total)))
if __name__=='__main__':main()
