"""Find lines at preview scale, sample crops from full-resolution pixels."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from PIL import Image

def flatten(gray):
    h,w=gray.shape
    scale=min(1,1000/max(w,h))
    small=cv.resize(gray,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA) if min(w,h)*scale>=1 else gray
    paper=cv.morphologyEx(small,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(31,31)))
    paper=cv.GaussianBlur(paper,(0,0),7)
    return cv.divide(gray,np.maximum(cv.resize(paper,(w,h)),30),scale=255)

def geometry(gray):
    h,w=gray.shape
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    _,mask=cv.threshold(cv.GaussianBlur(gray,(9,9),0),0,255,cv.THRESH_OTSU)
    contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours,key=cv.contourArea,reverse=True)[:1]:
        quad=cv.approxPolyDP(c,.018*cv.arcLength(c,True),True)
        if len(quad)==4 and cv.isContourConvex(quad) and .56*w*h<cv.contourArea(c)<.974*w*h:
            q=np.float32(quad[:,0])
            q=q[np.argmin(((corners[:,None]-q)**2).sum(2),axis=1)]
            if len(np.unique(q,axis=0))==4:
                return cv.getPerspectiveTransform(q,corners)
    return np.eye(3)

def rotation(w,h,angle):
    m=cv.getRotationMatrix2D((w/2,h/2),angle,1)
    size=np.ceil(np.round(abs(m[:,:2])@[w,h],8)).astype(int)
    m[:,2]+=(size-[w,h])/2
    return np.vstack([m,[0,0,1]]),tuple(map(int,size))

def angle_of(mask):
    h,w=mask.shape
    if min(h,w)<24 or cv.countNonZero(mask)<20:
        return 0
    tiny=cv.resize(mask,(max(1,w//2),max(1,h//2)),interpolation=cv.INTER_AREA)
    h,w=tiny.shape
    def score(a):
        m,size=rotation(w,h,float(a))
        out=cv.warpAffine(tiny,m[:2],size)
        return np.square(smooth(out.sum(1,dtype=float),2)).sum()
    coarse=max([0,90]+[a+b for a in (0,90) for b in (-12,-8,-4,4,8,12)],key=score)
    best=max(np.arange(coarse-2,coarse+2.01,.5),key=score)
    if abs(best-90)<4 and score(best)<score(90)*1.025:
        best=90
    return float(best) if score(best)>score(0)*1.025 else 0

def strokes(gray):
    ink=np.uint8(gray<187)
    h,w=ink.shape
    rules=cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((1,max(40,w//3)),np.uint8))
    # Keep crossing strokes, dots and punctuation in the recognition image.
    ink[rules>0]=0
    _,labels,stats,_=cv.connectedComponentsWithStats(ink)
    x,y,a,b,area=stats.T
    valid=(area>=3)&(b<h*.92)&~((a>12*b)&(a>w*.09))&~(((x<5)|(x+a>w-5)|(y<5)|(y+b>h-5))&((a>w*.15)|(b>h*.18)))
    valid[0]=False
    return np.uint8(valid[labels]),rules

def smooth(a,s):
    return cv.GaussianBlur(a.astype('float32')[None,:],(0,1),max(.5,s))[0]

def centers(ink):
    h,w=ink.shape
    _,_,stats,_=cv.connectedComponentsWithStats(ink)
    heights=[b for x,y,a,b,n in stats[1:] if n>=12 and 4<=b<=max(65,h//5) and a>=3]
    height=max(6,float(np.percentile(heights,70))) if heights else max(5,h/24)
    p=smooth(ink.sum(1),height*.35)
    peaks=np.where((p>=np.roll(p,1))&(p>np.roll(p,-1))&(p>max(.35,p.max()*.055)))[0]
    found=[]
    for i in sorted(peaks,key=lambda j:-p[j]):
        if all(abs(i-j)>height*1.22 and min(p[min(i,j):max(i,j)+1])<.64*min(p[i],p[j]) for j in found):
            found.append(int(i))
    return sorted(found),height

@dataclass
class Band:
    top:np.ndarray
    bottom:np.ndarray
    box:tuple
    spans:list
    blurred:bool
    strikes:list

def bands(ink,gray):
    h,w=ink.shape
    peaks,height=centers(ink)
    separators=[np.zeros(w,dtype=int)]
    step=max(8,int(height))
    for a,b in zip(peaks,peaks[1:]):
        mid=(a+b)//2
        k=max(1,int((b-a)*.30))
        xs=np.arange(0,w,step)
        ys=[]
        for x in xs:
            prof=ink[mid-k:mid+k+1,max(0,x-step*2):x+step*2].sum(1)
            cost=smooth(prof,1.3)+np.square(np.arange(-k,k+1)/k)*step*.23
            ys.append(mid-k+np.argmin(cost))
        separators.append(np.rint(np.interp(np.arange(w),xs,smooth(np.array(ys),1))).astype(int))
    separators.append(np.full(w,h))
    components=cv.connectedComponentsWithStats(ink)[2][1:]
    for top,bottom in zip(separators,separators[1:]):
        y0,y1=top.min(),bottom.max()
        ys=np.arange(y0,y1)[:,None]
        mask=ink[y0:y1]*((ys>=top)&(ys<bottom))
        y,x=mask.nonzero()
        if not len(x):
            continue
        if np.ptp(y)<height*.36 or not any(y0<=cy<y1 and ch>=.35*height and n>=10 for cx,cy,cw,ch,n in components):
            continue
        pad=max(2,int(height*.26))
        t,b=max(0,int(y0+y.min()-pad)),min(h,int(y0+y.max()+pad+1))
        l,r=max(0,int(x.min()-pad)),min(w,int(x.max()+pad+1))
        spans=np.flatnonzero(np.diff(np.r_[0,mask.any(0),0])).reshape(-1,2).tolist()
        words=[]
        for left,right in spans:
            if words and left-words[-1][1]<height*.38:
                words[-1][1]=right
            else:
                words.append([left,right])
        strikes=[]
        for i,(left,right) in enumerate(words):
            part=mask[:,left:right]
            iy=np.flatnonzero(part.any(1))
            a,z=iy[0],iy[-1]+1
            if z-a<height*.55:
                continue
            center=part[a+(z-a)//4:z-(z-a)//4]
            dense=any(left<=x<right and t<=y0c<b and cw>.8*height and ch>.88*height
                      and (n>.39*cw*ch or ch>2*height and cw>1.8*height)
                      for x,y0c,cw,ch,n in components)
            if dense or center.size and center.mean(1).max()>.81 and right-left>.85*height:
                strikes.append(i)
        blurred=cv.Laplacian(gray[t:b,l:r],cv.CV_32F).var()<75
        yield Band(top,bottom,(l,t,r,b),words,bool(blurred),strikes)

class Page:
    def __init__(self,im,rotate=None):
        self.original=im.convert('RGB')
        self.scale=min(1,1550/max(im.size))
        s=self.scale
        size=tuple(max(1,round(n*s)) for n in im.size)
        tiny=np.asarray(self.original.resize(size).convert('L'))
        transform=geometry(tiny)
        gray=flatten(cv.warpPerspective(tiny,transform,size,borderValue=255))
        self.angle=angle_of(strokes(gray)[0]) if rotate is None else rotate
        rot,shape=rotation(*size,self.angle)
        matrix=rot@transform
        scale=np.diag([s,s,1])
        self.inverse=np.linalg.inv(matrix@scale)
        if np.allclose(matrix,np.eye(3)):
            self.rgb=np.asarray(self.original)
        else:
            self.rgb=cv.warpPerspective(np.asarray(self.original),np.linalg.inv(scale)@matrix@scale,
                     tuple(round(n/s) for n in shape),flags=cv.INTER_CUBIC,borderValue=(255,255,255))
        raw=cv.cvtColor(self.rgb,cv.COLOR_RGB2GRAY)
        self.clean=flatten(raw)
        self.contrast=cv.createCLAHE(clipLimit=2.4,tileGridSize=(16,16)).apply(self.clean)
        thumb=cv.resize(self.clean,shape,interpolation=cv.INTER_AREA)
        ink,rules=strokes(thumb)
        if s<1 and min(size)>200:
            support=cv.warpPerspective(np.ones(tiny.shape,np.uint8),matrix,shape)
            ink*=cv.erode(support,np.ones((25,25),np.uint8),borderValue=0)
        self.lines=list(bands(ink,thumb))
        self.ruled=bool(rules.any())
        if self.ruled:
            # Remove rule-only pixels on one variant. Keep original and clean views intact.
            vertical=cv.morphologyEx(ink,cv.MORPH_CLOSE,np.ones((7,1),np.uint8))
            remove=cv.resize(rules*(1-vertical),self.clean.shape[::-1],interpolation=cv.INTER_NEAREST)
            self.contrast[remove>0]=255
        self.shadow=float(np.percentile(tiny,85)-np.percentile(tiny,20))>52

    def box(self,rect):
        l,t,r,b=rect
        pts=cv.perspectiveTransform(np.float32([[[l,t],[l,b],[r,t],[r,b]]]),self.inverse)[0]
        return tuple(map(int,np.r_[np.maximum(0,np.floor(pts.min(0))),np.minimum(self.original.size,np.ceil(pts.max(0)))]))

    def crop(self,index,end=None,span=None,view='clean'):
        line=self.lines[index]
        group=self.lines[index:(end or index+1)]
        x,y,r,b=map(list,zip(*(a.box for a in group)))
        l,right=span or (min(x),max(r))
        s=self.scale
        x1,y1,x2,y2=[round(n/s) for n in (l,min(y),right,max(b))]
        data=getattr(self,'rgb' if view=='ink' else view)[y1:y2,x1:x2].copy()
        ix=np.minimum(len(line.top)-1,np.rint(np.arange(x1,x2)*s).astype(int))
        iy=np.arange(y1,y2)[:,None]*s
        data[(iy<line.top[ix])|(iy>=group[-1].bottom[ix])]=255
        if view=='ink':
            # Suppress neutral paper while retaining chromatic strokes and dark graphite.
            spread=data.max(2).astype('int16')-data.min(2)
            data=np.clip(data.min(2).astype('int16')-spread,0,255).astype('uint8')
        return Image.fromarray(data).convert('RGB')
