"""Contact sheet for real clips: per clip one row [paused | ours] at 1:1 (2x zoom),
crop centred on the noisiest busy area. PYTHONPATH=. python tools/real_sheet.py OUT.png clip1 clip2 ..."""
import sys, os, numpy as np, cv2, sharpvid as sv, eval as ev
out, clips = sys.argv[1], sys.argv[2:]
rows = []
for p in clips:
    cap = cv2.VideoCapture(p); n = 0
    while cap.grab(): n += 1
    cap.release()
    t = max(4, min(n - 5, n // 2))
    fr, ri = sv.read_frames(p, t, 4)
    o, st = sv.enhance(fr, ri, 1)
    ref = fr[ri]; y = sv.luma(ref)
    # crop: where local detail * darkness is high (noise shows in shadows)
    e = cv2.GaussianBlur(np.abs(cv2.Laplacian(y, cv2.CV_32F)), (0, 0), 25) * (1.2 - cv2.GaussianBlur(y, (0, 0), 25))
    m = 120; e[:m] = e[-m:] = 0; e[:, :m] = e[:, -m:] = 0
    cy, cx = np.unravel_index(np.argmax(e), e.shape)
    s = 110
    y0, x0 = max(0, cy - s), max(0, cx - s)
    a = sv.to_u8(ref[y0:y0 + 2 * s, x0:x0 + 2 * s]); b = sv.to_u8(o[y0:y0 + 2 * s, x0:x0 + 2 * s])
    row = np.hstack([cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), np.full((4 * s, 6, 3), 255, np.uint8), cv2.resize(b, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)])
    sig = sv.temporal_noise_sigma(fr, ri) * 255
    cv2.putText(row, f"{os.path.basename(p)}  noise {sig:.1f}/255", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(row, f"{os.path.basename(p)}  noise {sig:.1f}/255", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    rows.append(row); print(p, f"{sig:.2f}", flush=True)
W = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([np.pad(r, ((0, 6), (0, W - r.shape[1]), (0, 0))) for r in rows]))
