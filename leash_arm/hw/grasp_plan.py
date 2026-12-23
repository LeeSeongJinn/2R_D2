"""깊이 영상과 인식 상자로 잡을 위치, 손가락 방향, 높이를 계산한다. 로봇은 움직이지 않는다.
~/corecode/Calibration_Tutorial/grasp_plan.py를 2026-12-23에 복사했다 (과일·공구용).
바꾼 것: 점수 2*거리+0.25*폭 → 3*거리+폭. 확인함: 2026-12-23 실물 깊이 9회씩,
바나나 폭 32~34mm 방향 120~135도, 오렌지 폭 68~69mm. 거리 벌점이 2 이하면 둥근 물체를 가장자리에서 잡을 수 있다 (원의 폭 2√(R²-d²))."""
import numpy as np
from scipy import ndimage
OPEN=100.;MAX_W=88.;MIN_H=15.     # 그리퍼 최대 폭, 잡을 수 있는 최대 폭, 잡을 수 있는 최소 높이(mm)
class NoGrasp(Exception):pass
def plan(z,k,P,box,others=()):
    """z: 깊이(mm), k: 카메라 행렬 9개, P: 베이스->카메라 4x4, box: 대상 상자, others: 다른 물체 상자들"""
    h,w=z.shape;x0,y0,x1,y1=[int(v) for v in box];m=170;st=2
    X0,Y0,X1,Y1=max(x0-m,0),max(y0-m,0),min(x1+m,w),min(y1+m,h)
    V,U=np.mgrid[Y0:Y1:st,X0:X1:st];Z=z[Y0:Y1:st,X0:X1:st].astype(float);ok=(Z>150)&(Z<900)
    pts=(np.stack([(U-k[2])*Z/k[0],(V-k[5])*Z/k[4],Z,np.ones_like(Z)],-1)@P.T)[...,:3]
    if ok.sum()<500:raise NoGrasp('거리값이 부족합니다')
    surf=float(np.percentile(pts[ok][:,2],8))
    obj=ok&(pts[...,2]>surf+10)&(U>=x0)&(U<=x1)&(V>=y0)&(V<=y1)
    for a,b,c,d in others:             # 겹친 다른 물체는 상자 안쪽 타원만큼 뺀다
        obj&=((U-(a+c)/2)/((c-a)/2))**2+((V-(b+d)/2)/((d-b)/2))**2>1.05
    lab,n=ndimage.label(ndimage.binary_opening(obj,iterations=2))
    if not n:raise NoGrasp('바닥보다 높은 물체가 없습니다')
    obj=lab==1+int(np.argmax(ndimage.sum(obj,lab,range(1,n+1))));o=pts[obj]
    if len(o)<150:raise NoGrasp('물체가 너무 작게 보입니다')
    scene=pts[ok];g0,g1=o[:,:2].min(0)-90,o[:,:2].max(0)+90;scene=scene[np.all((scene[:,:2]>g0)&(scene[:,:2]<g1),1)];mid=np.median(o[:,:2],0);best=None;why=[0,0,0]
    rng=np.random.default_rng(0);cand=o[rng.choice(len(o),min(60,len(o)),False)]
    for p in np.vstack([o[np.argmin(np.linalg.norm(o[:,:2]-mid,axis=1))][None],cand]):
        for t in np.radians(np.arange(0,180,15)):
            f=np.array([np.cos(t),np.sin(t)]);a=np.array([-f[1],f[0]])
            r=o[:,:2]-p[:2];q=o[np.abs(r@a)<10]
            if len(q)<25:continue
            s=(q[:,:2]-p[:2])@f;lo,hi=np.percentile(s,[2,98]);W=hi-lo
            if W>MAX_W:why[0]+=1;continue
            c=p[:2]+f*(lo+hi)/2;near=np.linalg.norm(o[:,:2]-c,axis=1)<12
            if near.sum()<10:continue
            top=float(np.percentile(o[near][:,2],90));R=np.linalg.norm(scene[:,:2]-c,axis=1);b=scene[(R>25)&(R<75)&(scene[:,2]<top-12)&(scene[:,2]>surf-15)]
            low=float(np.percentile(b[:,2],35)) if len(b)>80 else surf   # 잡는 곳 바로 옆 바닥 높이
            H=top-low
            if H<MIN_H:why[1]+=1;continue
            tip=max(top-35.,low+8.)     # 되도록 깊게, 바닥에서 8mm 는 남긴다
            r=scene[:,:2]-c;u=np.abs(r@f);side=np.abs(r@a)<14;zone=side&(u>OPEN/2-4)&(u<OPEN/2+22)
            hit=int((zone&(scene[:,2]>max(tip-5,low+7))).sum())
            if hit>6:why[2]+=1;continue
            unseen=min((zone&(r@f>0)).sum(),(zone&(r@f<0)).sum())<30     # 손가락 자리가 화면에 안 보임
            score=3*np.linalg.norm(c-mid)+W+(25 if unseen else 0)+2*hit
            if best is None or score<best['score']:best=dict(score=score,xy=c,top=top,surf=low,tip=tip,angle=float(np.degrees(t)),width=float(W),unseen=bool(unseen))
    if best is None:
        raise NoGrasp(['물체가 그리퍼보다 넓습니다','물체가 너무 낮습니다','옆 물체 때문에 손가락 넣을 자리가 없습니다. 물체 사이를 5cm 넘게 띄워 주세요'][int(np.argmax(why))])
    return best
