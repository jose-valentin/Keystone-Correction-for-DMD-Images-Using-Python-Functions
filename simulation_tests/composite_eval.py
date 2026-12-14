"""Composite test: our own projected patterns pasted into real lecture room frames with exact ground truth.
Pattern A: ArUco marker frame (marker mode). Pattern B: white calibration frame (no-marker mode)."""
import sys, os, json, time, cv2, numpy as np
sys.path.insert(0,"/tmp/v699eval"); sys.path.insert(0,"/tmp/exp"); sys.path.insert(0,"/mnt/user-data/outputs/new_detector")
import eval_video699 as ev
import projection_corners as pc
import learned
PW,PH=1920,1080
MARK=pc.make_marker_frame(PW,PH)
CAL=cv2.imread("/mnt/user-data/outputs/calib/calibration_frame.png")
LEVELS={"easy":dict(amb=(0.15,0.4),noise=2,jpeg=92),"medium":dict(amb=(0.4,0.65),noise=4,jpeg=82),"hard":dict(amb=(0.65,0.9),noise=7,jpeg=70)}

def pick_quad(rng,gt,w,h):
    base=np.array(gt,np.float32)
    for trash in range(60):
        c=base.mean(axis=0); s=rng.uniform(0.75,1.15)
        q=(base-c)*s+c
        diag=np.linalg.norm(q[0]-q[2]); j=rng.uniform(0.02,0.10)
        q=q+rng.uniform(-j,j,(4,2))*diag
        q=pc.order_clockwise(q)
        if cv2.contourArea(q)<0.03*w*h or not cv2.isContourConvex(q.reshape(-1,1,2).astype(np.float32)): continue
        mx,my=0.03*w,0.03*h
        if (q[:,0]<mx).any() or (q[:,0]>w-mx).any() or (q[:,1]<my).any() or (q[:,1]>h-my).any(): continue
        return q
    return None

def render(rng,bg,screens,quad,pattern,level,post=None):
    h,w=bg.shape[:2]; L=LEVELS[level]
    mask=np.zeros((h,w),np.uint8)
    for s in screens: cv2.fillPoly(mask,[np.round(s).astype(np.int32)],255)
    mask=cv2.dilate(mask,np.ones((9,9),np.uint8))
    bgf=bg.astype(np.float32); wgt=(mask==0).astype(np.float32)
    num=cv2.GaussianBlur(bgf*wgt[...,None],(0,0),30); den=cv2.GaussianBlur(wgt,(0,0),30)[...,None]
    fill=num/np.maximum(den,1e-3)
    m3=cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),2)[...,None]
    wall=bgf*(1-m3)+fill*m3
    amb=rng.uniform(*L["amb"]); scene=wall*amb
    src=np.array([[0,0],[PW,0],[PW,PH],[0,PH]],np.float32)
    H=cv2.getPerspectiveTransform(src,quad.astype(np.float32))
    P=cv2.warpPerspective(pattern,H,(w,h),flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR).astype(np.float32)/255.0
    inside=cv2.warpPerspective(np.full((PH,PW),255,np.uint8),H,(w,h)).astype(np.float32)/255.0
    # vignette inside the lit area (hot spot in the middle)
    c=quad.mean(axis=0); yy,xx=np.mgrid[0:h,0:w]; d=np.sqrt(((xx-c[0])/(0.7*np.linalg.norm(quad[0]-quad[1])+1))**2+((yy-c[1])/(0.7*np.linalg.norm(quad[1]-quad[2])+1))**2)
    vig=np.clip(1.0-0.35*d,0.5,1.0)[...,None]
    albedo=0.35+0.65*np.clip(cv2.cvtColor(wall.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)/255.0*1.6,0,1)[...,None]
    gain=rng.uniform(0.6,1.0)
    out=scene+gain*P*albedo*vig*255.0
    out+=0.12*cv2.GaussianBlur(P*255.0*gain,(0,0),12)          # light spill around the lit area
    if post is not None: out=post(out)
    out=cv2.GaussianBlur(out,(0,0),rng.uniform(0.4,1.2))
    out+=rng.normal(0,L["noise"],out.shape)
    out=np.clip(out,0,255).astype(np.uint8)
    ok,enc=cv2.imencode(".jpg",out,[cv2.IMWRITE_JPEG_QUALITY,L["jpeg"]]); return cv2.imdecode(enc,1)

def err(det,gt):
    if det is None: return None
    d=np.asarray(det,np.float32).reshape(-1,2)
    if d.shape!=(4,2): return None
    d=pc.order_clockwise(d)
    return float(np.linalg.norm(d-gt,axis=1).max()/np.linalg.norm(gt[0]-gt[2]))

if __name__=="__main__":
    N=int(sys.argv[1]); rng=np.random.default_rng(7)
    items=ev.load_frames(); order=rng.permutation(len(items))
    rows=[];t0=time.time();k=0
    for idx in order:
        if k>=N: break
        folder,name,screens=items[idx]
        bg=cv2.imread(os.path.join(folder,name))
        if bg is None: continue
        h,w=bg.shape[:2]
        quad=pick_quad(rng,screens[0],w,h)
        if quad is None: continue
        level=["easy","medium","hard"][k%3]; k+=1
        r={"video":os.path.basename(folder),"frame":name,"level":level,"gt":quad.tolist()}
        seed=int(rng.integers(1<<30))
        imA=render(np.random.default_rng(seed),bg,screens,quad,MARK,level)
        imB=render(np.random.default_rng(seed),bg,screens,quad,CAL,level)
        dA=pc.detect_markers(imA,PW,PH)
        r["markers"]=err(dA.corners,quad)
        dA2=pc.find_projection_corners(imA,(PW,PH))
        r["markers_or_blind"]=err(dA2.corners,quad)
        dB=pc.find_screen_blind(imB); r["blind_old"]=err(dB.corners,quad)
        lr=learned.find_screen_learned(imB)
        r["blind_new"]=None if lr is None or lr[1] else err(lr[0],quad)
        r["blind_new_flag"]=bool(lr is not None and lr[1])
        if k<=12: cv2.imwrite("/tmp/comp/ex_%02d_A.png"%k,imA); cv2.imwrite("/tmp/comp/ex_%02d_B.png"%k,imB)
        rows.append(r)
    json.dump(rows,open("/tmp/comp/results.json","w"))
    print("done",len(rows),"time %.0fs"%(time.time()-t0))
