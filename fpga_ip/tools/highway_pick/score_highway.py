import cv2, numpy as np, sys, json, os
from multiprocessing import Pool
from pathlib import Path
SRC=Path(os.path.expanduser('~/mnt/bdd100k_seg_v1'))
def score(p):
    im=cv2.imread(str(p),cv2.IMREAD_REDUCED_COLOR_2)  # 640x360
    if im is None or im.shape[:2]!=(360,640): return None
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    mean=float(g.mean())
    if mean<80: return None                      # night / dark
    e=cv2.Canny(g,80,160)
    road=e[200:320]                               # rows 400..640 full-res
    sky=e[0:150]
    dens_road=float(road.mean()/255); dens_sky=float(sky.mean()/255)
    segs=cv2.HoughLinesP(e[190:330],1,np.pi/180,40,minLineLength=60,maxLineGap=10)
    L=R=0.0
    if segs is not None:
        for x1,y1,x2,y2 in segs.reshape(-1,4):
            dx,dy=x2-x1,y2-y1; ang=abs(np.degrees(np.arctan2(dy,dx)))
            ang=min(ang,180-ang); ln=np.hypot(dx,dy)
            if 12<=ang<=65:
                if (dy*dx)<0: L+=ln     # up-right -> left boundary
                else: R+=ln
    s=min(L,R)/100 - 25*dens_road - 15*dens_sky
    return dict(f=p.name,s=round(s,3),L=round(L),R=round(R),dr=round(dens_road,3),ds=round(dens_sky,3),m=round(mean))
if __name__=='__main__':
    files=sorted(SRC.glob('*.jpg'))
    a,b=int(sys.argv[1]),int(sys.argv[2])
    with Pool(4) as pl: res=[r for r in pl.map(score,files[a:b],chunksize=20) if r]
    json.dump(res,open(os.path.expanduser(f'~/work/sc_{a}.json'),'w'))
    print(a,b,len(res))
