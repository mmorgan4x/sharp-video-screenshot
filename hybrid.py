import os, sys, numpy as np, cv2, sharpvid as sv, eval as ev
SET=os.environ.get("SET","nz")
clips=sorted(f[:-4] for f in os.listdir("data/gt"))
tot={}
for c in clips:
    gt=sv.read_frames(f"data/gt/{c}.mkv",20,0)[0][0]
    fr,ri=sv.read_frames(f"data/{SET}/{c}.mp4",20,4)
    st,sig=sv.align_stack(fr,ri); s255=sig*255
    w=sv.merge_wiener(st,sigma=sig); u=sv.to_u8
    res={"raw":fr[ri],"nlm_multi":ev.nlm_multi(fr,ri),"wiener":w}
    # motion-compensated NLM: aligned frames (bad pixels replaced by ref)
    al=[]
    for s in st:
        m=np.clip(s["w"]/max(s["fw"],1e-6),0,1)[...,None]**0.3
        al.append(u(m*s["aligned"]+(1-m)*fr[ri]))
    for hf in (0.6,1.0):
        h=max(1.0,hf*s255)
        res[f"mcnlm{hf}"]=cv2.fastNlMeansDenoisingColoredMulti(al[2:7],2,5,None,h,h,7,21).astype(np.float32)/255
    for hf in (0.3,0.5):
        h=max(0.5,hf*s255)
        res[f"w+nlm{hf}"]=cv2.fastNlMeansDenoisingColored(u(w),None,h,h,7,21).astype(np.float32)/255
    line=f"{c[:14]:14s} s{s255:4.1f}"
    for k,v in res.items():
        p=ev.psnr(gt,v); tot.setdefault(k,[]).append(p); line+=f" {k} {p:5.2f}"
    print(line,flush=True)
print("MEAN".ljust(20)+"".join(f" {k} {np.mean(v):5.2f}" for k,v in tot.items()))
