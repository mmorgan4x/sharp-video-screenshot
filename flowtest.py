import numpy as np, cv2, sharpvid as sv, eval as ev
cases=[("Johnny_1280x720_60","n12_c18"),("720p5994_stockholm_ter","n12_c18"),("720p50_shields_ter","n12_c23"),("crowd_run_1080p50","n0_c23")]
import subprocess, os
for clip,f in cases:
    p=f"data/sweep/{clip}_{f}.mp4"
    if not os.path.exists(p):
        nz=int(f[1:f.index('_')]); crf=f.split('_c')[1]
        vf=["-vf",f"noise=c0s={nz}:c1s={nz}:c2s={nz}:allf=t"] if nz else []
        subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-i",f"data/gt/{clip}.mkv",*vf,"-c:v","libx264","-crf",crf,"-pix_fmt","yuv420p",p],check=True)
def mk(preset, finest, alpha, pre):
    d=cv2.DISOpticalFlow_create(preset); d.setFinestScale(finest); d.setVariationalRefinementAlpha(alpha); d.setVariationalRefinementIterations(5)
    def fl(a,b):
        if pre>0: a,b=cv2.GaussianBlur(a,(0,0),pre),cv2.GaussianBlur(b,(0,0),pre)
        return d.calc(sv.to_u8(a),sv.to_u8(b),None)
    return fl
configs={"cur":None,"f1a20p1.5":mk(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,1,20,1.5),"f1a50p2.5":mk(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,1,50,2.5),
 "f2a20p1.5":mk(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,2,20,1.5),"fast_f1":mk(cv2.DISOPTICAL_FLOW_PRESET_FAST,1,20,1.5),"ultra_f1p2":mk(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,1,20,2.0)}
for clip,f in cases:
    gts,_=sv.read_frames(f"data/gt/{clip}.mkv",20,4); fr,ri=sv.read_frames(f"data/sweep/{clip}_{f}.mp4",20,4); gt=gts[4]
    line=f"{clip[:16]} {f} raw {ev.psnr(gt,fr[ri]):.2f} |"
    gy=sv.luma(gt); orc=np.mean([sv.warp(x,sv.flow(gy,sv.luma(g))) for g,x in zip(gts,fr)],axis=0); line+=f" oracle {ev.psnr(gt,orc):.2f} |"
    for name,fl in configs.items():
        if fl is None:
            st,_=sv.align_stack(fr,ri); m=sv.merge_1x(st)
        else:
            ry=sv.luma(fr[ri]); m=np.mean([sv.warp(x,fl(ry,sv.luma(x))) for x in fr],axis=0)  # plain mean, no robustness
        line+=f" {name} {ev.psnr(gt,m):.2f}"
    print(line,flush=True)
