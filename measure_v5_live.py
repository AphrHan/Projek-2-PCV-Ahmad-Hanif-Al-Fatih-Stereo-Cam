import cv2
import numpy as np
import argparse
import time
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument('--camera',type=int,default=None)
ap.add_argument('--video',default=None,help='Optional prerecorded stereo video')
ap.add_argument('--left',type=int,default=1)
ap.add_argument('--right',type=int,default=2)
ap.add_argument('--cascade',default='haarcascade_frontalface_default.xml')
ap.add_argument('--params',default='stereo_params.npz')
ap.add_argument('--output',default='videos/result_live.mp4')

a=ap.parse_args()
p=np.load(a.params); w,h=map(int,p['image_size']); Q=p['Q']; Kinv=np.linalg.inv(p['P1'][:,:3]); m=-128 if p['P2'][0,3]>0 else 0
maps=[cv2.initUndistortRectifyMap(p['K'+str(i)],p['D'+str(i)],p['R'+str(i)],p['P'+str(i)],(w,h),cv2.CV_32FC1) for i in (1,2)]
def matcher(m):
 return cv2.StereoSGBM_create(minDisparity=m,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=8,speckleWindowSize=80,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
sg,rg=matcher(m),matcher(-m-127)
yy,xx=np.indices((h,w))
face=cv2.CascadeClassifier()
for path in (Path(a.cascade),Path(__file__).resolve().parent/a.cascade,Path(getattr(cv2.data,'haarcascades',''))/'haarcascade_frontalface_default.xml'):
 if path.is_file() and face.load(str(path)): break
if face.empty(): print('Haar cascade unavailable; using HOG person detector only.')
tracker=None
track_box=None
need_roi=True

def start_tracker(frame):
 global tracker,track_box,need_roi
 box=tuple(map(int,cv2.selectROI('Select book',frame,False,False)))
 cv2.destroyWindow('Select book')
 if min(box[2:])<10: return
 tracker=cv2.TrackerMIL_create() if hasattr(cv2,'TrackerMIL_create') else cv2.legacy.TrackerMIL_create()
 tracker.init(frame,box)
 track_box=box
 need_roi=False

hog=cv2.HOGDescriptor();hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
def depth(x,y,b,c):
 s=xyz[max(0,y):min(h,y+c),max(0,x):min(w,x+b),2]; v=s[np.isfinite(s)]; return float(np.median(v)) if len(v)>=30 else None

def detect():
 faces=face.detectMultiScale(l,1.05,3,minSize=(24,24)) if not face.empty() else []
 if len(faces):
  x,y,b,c=min(faces,key=lambda f:abs(f[0]+f[2]/2-w*.55)+f[1]*.7); cx=x+b/2; z=depth(int(cx-b*.5),int(y+c*1.7),int(b),int(c*.8))
 else:
  small=cv2.resize(left,None,fx=.5,fy=.5); boxes,_=hog.detectMultiScale(small,winStride=(8,8),padding=(8,8),scale=1.05)
  if not len(boxes): return None,None
  x,y,b,c=map(int,max(boxes,key=lambda f:f[2]*f[3])*2);cx=x+b/2;z=depth(int(cx-b*.2),y+int(c*.25),int(b*.4),int(c*.15)); b=int(b*.3);c=b
 if z is None: return None,None
 mask=(np.abs(xyz[:,:,2]-z)<max(220,z*.10)) & (np.abs(xx-cx)<b*3.0) & (yy>y-c*.8)
 mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
 n,lab,stats,cent=cv2.connectedComponentsWithStats(mask)
 ids=[i for i in range(1,n) if stats[i,4]>100 and stats[i,1]<y+c*3]
 if not ids:return None,None
 i=max(ids,key=lambda i:stats[i,4]); X,Y,B,C,_=stats[i]; bottom=Y+C-1; top=max(0,min(Y,int(y-c*.35)))
 x0=max(0,X-15); x1=min(w,X+B+15); y0=max(0,top-12); y1=min(h,bottom+25)
 crop=left[y0:y1,x0:x1]; gm=np.full(crop.shape[:2],cv2.GC_PR_BGD,np.uint8); gm[mask[y0:y1,x0:x1]>0]=cv2.GC_PR_FGD;gm[:2]=0;gm[-2:]=0;gm[:,:2]=0;gm[:,-2:]=0
 try:
  cv2.grabCut(crop,gm,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
  fg=((gm==1)|(gm==3)).astype('uint8'); contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  if contours:
   u,v,bw,bh=cv2.boundingRect(max(contours,key=cv2.contourArea)); X,Y,B,C=x0+u,y0+v,bw,bh
 except cv2.error: pass
 if len(faces):
  hx0=max(0,int(cx-b*.65));hx1=min(w,int(cx+b*.65));hy0=max(0,int(y-c*.8));hy1=int(y+c*.2)
  dark=(l[hy0:hy1,hx0:hx1]<145).mean(axis=1); rows=np.where(dark>.35)[0]
  if len(rows):
   head=hy0+int(rows[0]); C=Y+C-head;Y=head
 body=(X,Y,B,C,z)
 return body,None

def project(pt,z):return (Kinv@np.array([*pt,1.]))*z
live=a.video is None
class StereoCapture:
 def __init__(self):
  self.cams=[cv2.VideoCapture(i) for i in ([a.left,a.right] if live and a.camera is None else [a.camera if live else a.video])]
  if live:
   for cam in self.cams:
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,w if len(self.cams)==2 else 2*w)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT,h)
    cam.set(cv2.CAP_PROP_FPS,30)
 def isOpened(self): return all(c.isOpened() for c in self.cams)
 def get(self,k): return self.cams[0].get(k)
 def release(self):
  for c in self.cams: c.release()
 def read(self):
  if len(self.cams)==1: return self.cams[0].read()
  if not all([c.grab() for c in self.cams]): return False,None
  frames=[c.retrieve() for c in self.cams]
  if not all(ok for ok,f in frames): return False,None
  if any(f.shape[:2]!=(h,w) for ok,f in frames): raise RuntimeError(f'Camera resolution must be {w}x{h}; check camera settings')
  return True,np.hstack([f for ok,f in frames])
cap=StereoCapture()
if not cap.isOpened():
 cap.release(); raise RuntimeError('Cannot open stereo cameras/video. Check camera IDs and close other camera apps.')
output=Path(a.output)
if not live and output.resolve()==Path(a.video).resolve():
 cap.release(); raise ValueError('Output must differ from input video')
output.parent.mkdir(parents=True,exist_ok=True)
fps=cap.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps<=0: fps=30.0
if live: fps=10.0
print('LIVE stereo camera' if live else 'Recorded stereo video')
print('Select book ROI, ENTER to confirm; B reselect; Q quit and save.')
writer=None
recorded=0
paused=False; count=0; body=book=None
try:
 while True:
  if not paused:
   ok,f=cap.read()
   if not ok:
    if live: print('Camera frame read failed')
    break
   if f.shape[:2]!=(h,2*w):raise RuntimeError('Wrong stereo resolution')
   left,right=[cv2.remap(im,*mp,cv2.INTER_LINEAR) for im,mp in zip(np.split(f,2,axis=1),maps)];l,r=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (left,right)]
   d=sg.compute(l,r).astype(np.float32)/16;dr=rg.compute(r,l).astype(np.float32)/16;xr=np.rint(xx-d).astype(int);xc=np.clip(xr,0,w-1);xyz=cv2.reprojectImageTo3D(d,Q);valid=(d>=m)&(d<m+128)&(xr>=0)&(xr<w)&(np.abs(d+dr[yy,xc])<=1.5)&(xyz[:,:,2]>0)&(xyz[:,:,2]<15000)&np.isfinite(xyz).all(2);xyz[~valid]=np.nan
   if count%5==0:body,_=detect()
   if need_roi:
    start_tracker(left)
   elif tracker is not None:
    success,bb=tracker.update(left)
    track_box=tuple(map(int,bb)) if success else None
   book=None
   if track_box is not None:
    u,v,tw,th=track_box
    dz=depth(u+tw//4,v+th//4,tw//2,th//2)
    if dz is not None:
     book=(1,np.array([[u,v],[u+tw,v],[u+tw,v+th],[u,v+th]]),dz)
   count+=1
   view=left.copy(); lines=[]
   if body:
    x,y,b,c,z=body; height=np.linalg.norm(project((x+b/2,y+c),z)-project((x+b/2,y),z))/10;cv2.rectangle(view,(x,y),(x+b,y+c),(0,255,0),2);lines.append(f'Body: {height:.2f} cm | Z: {z/10:.2f} cm | error: {abs(height-174)/174*100:.2f}%')
   else:lines.append('Body not detected')
   if book:
    _,box,z=book; pts=[project(pt,z) for pt in box]; dims=sorted([np.linalg.norm(pts[0]-pts[1])/10,np.linalg.norm(pts[1]-pts[2])/10]);cv2.polylines(view,[box.astype(np.int32)],True,(0,255,255),2);lines.append(f'Book: {dims[1]:.2f} x {dims[0]:.2f} cm | Z: {z/10:.2f} cm');lines.append(f'Length error: {abs(dims[1]-30)/30*100:.2f}% | Width error: {abs(dims[0]-21)/21*100:.2f}%')
   else:lines.append('Book tracking/depth unavailable - press B to reselect')
   view=cv2.copyMakeBorder(view,0,115,0,0,cv2.BORDER_CONSTANT);lines.append('SPACE pause | B reselect book | S save | Q quit')
   for i,t in enumerate(lines):cv2.putText(view,t,(10,h+23+i*25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
   disp=cv2.applyColorMap(np.clip(abs(d)*255/64,0,255).astype('uint8'),cv2.COLORMAP_JET);disp[~valid]=0;rect=np.hstack((left,right))
   for y in range(40,h,40):cv2.line(rect,(0,y),(2*w-1,y),(0,255,0),1)
   panel=np.zeros((1080,1920,3),np.uint8)
   panel[35:870,:1280]=cv2.resize(view,(1280,835))
   panel[35:395,1280:1920]=cv2.resize(disp,(640,360))
   panel[440:620,1280:1920]=cv2.resize(rect,(640,180))
   for title,pos in [('MEASUREMENT',(10,25)),('DISPARITY',(1290,25)),('RECTIFICATION',(1290,430))]:
    cv2.putText(panel,title,pos,cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
   cv2.putText(panel,f'Frame {count}',(10,910),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
   if writer is None:
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,1080))
    if not writer.isOpened(): raise RuntimeError('Cannot create output MP4')
   writer.write(panel); recorded+=1
 
  cv2.imshow('Measurement',view);cv2.imshow('Disparity',disp);cv2.imshow('Rectification',cv2.resize(rect,(1280,360)));key=cv2.waitKey(1)&255
  if key in (27,ord('q')):break
  if key==32:paused=not paused
  if key==ord('b'):
   need_roi=True;paused=False;tracker=None;track_box=None
  if key==ord('s'):cv2.imwrite('measurement_result.png',view);cv2.imwrite('disparity_result.png',disp);cv2.imwrite('rectification_result.png',rect)
finally:
 if writer is not None: writer.release()
 cap.release(); cv2.destroyAllWindows()
 if recorded: print(f'Saved {recorded} frames to {output}')
