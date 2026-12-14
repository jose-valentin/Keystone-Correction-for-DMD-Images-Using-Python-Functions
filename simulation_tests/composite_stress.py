"""Stress sweeps on the composite test: one condition is pushed at a time, the rest stay at medium light."""
import sys, os, json, time, cv2, numpy as np
sys.path.insert(0,"/tmp/comp"); sys.path.insert(0,"/tmp/v699eval"); sys.path.insert(0,"/mnt/user-data/outputs/new_detector")
import composite_eval as ce
import projection_corners as pc
import eval_video699 as ev
PW,PH=ce.PW,ce.PH
W,H=720,576
F=0.93*W; CX,CY=W/2,H/2

def distort_pts(pts,k1,k2):
    p=np.asarray(pts,np.float64); x=(p[:,0]-CX)/F; y=(p[:,1]-CY)/F; r2=x*x+y*y
    s=1+k1*r2+k2*r2*r2
    return np.stack([x*s*F+CX,y*s*F+CY],1)
def distort_image(img,k1,k2):
    if k1==0 and k2==0: return img
    xs,ys=np.meshgrid(np.arange(W),np.arange(H)); xd=(xs-CX)/F; yd=(ys-CY)/F
    xu,yu=xd.copy(),yd.copy()
    for trash in range(12):
        r2=xu*xu+yu*yu; s=1+k1*r2+k2*r2*r2; xu=xd/s; yu=yd/s
    return cv2.remap(img,(xu*F+CX).astype(np.float32),(yu*F+CY).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)

def base_quad(width_px,keystone=1.0,shift=(0.0,0.0),tilt=0.0):
    w=width_px; h=w*PH/PW
    c=np.array([W/2+shift[0]*w,H*0.42+shift[1]*w])
    top=w*keystone
    q=np.array([[c[0]-top/2,c[1]-h/2],[c[0]+top/2,c[1]-h/2],[c[0]+w/2,c[1]+h/2],[c[0]-w/2,c[1]+h/2]])
    if tilt:
        R=cv2.getRotationMatrix2D(tuple(c),tilt,1.0); q=cv2.transform(q.reshape(1,-1,2),R).reshape(-1,2)
    return q.astype(np.float32)

def glare_post(strength,quad,rng):
    def post(out):
        if strength<=0: return out
        i=int(rng.integers(0,4)); c=0.75*quad[i]+0.25*quad.mean(axis=0)
        yy,xx=np.mgrid[0:out.shape[0],0:out.shape[1]]; sig=0.09*np.linalg.norm(quad[0]-quad[1])
        blob=np.exp(-((xx-c[0])**2+(yy-c[1])**2)/(2*sig*sig))[...,None]
        return out+strength*blob
    return post

SWEEPS={
 "lens distortion (k1,k2)":[("none",(0,0)),("phone lens (0.15,-0.33)",(0.15,-0.328)),("twice the phone lens",(0.30,-0.656)),("strong barrel (-0.3,0)",(-0.3,0.0))],
 "keystone (top width / bottom width)":[("1.0",1.0),("0.8",0.8),("0.6",0.6),("0.45",0.45),("0.3",0.3)],
 "projection width in the photo (px)":[("420",420),("280",280),("190",190),("130",130),("90",90),("60",60)],
 "share of the screen outside the photo":[("0%",0.0),("5%",0.05),("12%",0.12),("25%",0.25)],
 "glare spot added (gray levels)":[("0",0),("120",120),("220",220),("400",400)],
}
def run(N=30,seed=11):
    rng=np.random.default_rng(seed)
    items=ev.load_frames(); out={}
    for sweep,levels in SWEEPS.items():
        out[sweep]=[]
        for label,val in levels:
            rows=[]
            for n in range(N):
                folder,name,screens=items[int(rng.integers(len(items)))]
                bg=cv2.imread(os.path.join(folder,name)); 
                if bg is None: continue
                k=(0,0); width=300; keyst=1.0; shift=(0.0,0.0); glare=0
                if sweep.startswith("lens"): k=val
                if sweep.startswith("keystone"): keyst=val; width=300
                if sweep.startswith("projection"): width=val
                if sweep.startswith("share"): shift=(val*0.5/1.0*1.0,0.0) if False else (0.0,0.0)
                if sweep.startswith("glare"): glare=val
                quad=base_quad(width,keyst,shift)
                if sweep.startswith("share") and val>0:
                    quad[:,0]+= (W-quad[:,0].max())*0 + (val*(quad[:,0].max()-quad[:,0].min())) + (W-quad[:,0].max()) if False else 0
                    # slide right so that this share of the width leaves the photo
                    wq=quad[:,0].max()-quad[:,0].min(); quad[:,0]+= (W-quad[:,0].max())+val*wq
                seed2=int(rng.integers(1<<30)); lev="medium"
                gtq=distort_pts(quad,*k) if (k!=(0,0)) else quad.copy()
                post=lambda o,_k=k,_g=glare,_q=quad,_s=seed2:distort_image(glare_post(_g,_q,np.random.default_rng(_s))(o),_k[0],_k[1])
                imA=ce.render(np.random.default_rng(seed2),bg,screens,quad,ce.MARK,lev,post=post)
                imB=ce.render(np.random.default_rng(seed2),bg,screens,quad,ce.CAL,lev,post=post)
                gt=pc.order_clockwise(gtq)
                dA=pc.detect_markers(imA,PW,PH); eA=ce.err(dA.corners,gt)
                dB=pc.find_screen_blind(imB);  eB=ce.err(dB.corners,gt)
                rows.append((eA,eB))
            def stat(idx):
                v=[r[idx] for r in rows]; got=[x for x in v if x is not None]
                return dict(n=len(v),answered=len(got),within2=sum(1 for x in got if x<0.02),within5=sum(1 for x in got if x<0.05),median=float(np.median(got)) if got else None)
            out[sweep].append(dict(label=label,markers=stat(0),white=stat(1)))
            print(sweep,label,out[sweep][-1]["markers"],out[sweep][-1]["white"],flush=True)
    json.dump(out,open("/tmp/comp/stress.json","w"))
if __name__=="__main__":
    run(int(sys.argv[1]))
