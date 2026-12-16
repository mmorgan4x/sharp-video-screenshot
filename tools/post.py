import os, numpy as np, cv2, sharpvid as sv, eval as ev
clips=sorted(f[:-4] for f in os.listdir("data/gt"))
for SET in ("nz","cq"):
    tot={}
    for c in clips:
        gt=sv.read_frames(f"data/gt/{c}.mkv",20,0)[0][0]
        fr,ri=sv.read_frames(f"data/{SET}/{c}.mp4",20,4)
        st,sig=sv.align_stack(fr,ri); w=sv.merge_wiener(st,sigma=sig)
        res={"raw":fr[ri],"nlm_multi":ev.nlm_multi(fr,ri),"wiener":w}
        for h in (2,3,4,5):
            res[f"w+h{h}"]=cv2.fastNlMeansDenoisingColored(sv.to_u8(w),None,h,h,7,21).astype(np.float32)/255
        line=f"{SET} {c[:14]:14s} t{sig*255:4.1f}"
        for k,v in res.items():
            p=ev.psnr(gt,v); tot.setdefault(k,[]).append(p); line+=f" {k} {p:5.2f}"
        print(line,flush=True)
    print(f"{SET} MEAN".ljust(25)+"".join(f" {k} {np.mean(v):5.2f}" for k,v in tot.items()),flush=True)
