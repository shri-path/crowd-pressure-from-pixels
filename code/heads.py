"""Two ready-made head detectors with one interface: heads(image) -> x, y, width, height, score (pixels of the image).
rpee     YOLOv11x trained on RPEE-Heads (Forschungszentrum Juelich, doi 10.34735/ped.2024.2, CC BY-SA 4.0)
distant  Distant Viewing Toolkit head detector (ONNX, AGPL-3.0), not made for dense crowds; the picture is cut into overlapping tiles
"""
from pathlib import Path
import cv2, numpy as np
W = Path(__file__).resolve().parents[1] / "weights"


def rpee(size=1280, conf=.25, threads=4):
    import torch; torch.set_num_threads(threads)
    from ultralytics import YOLO
    m = YOLO(W / "rpee/yolov11x.pt")
    def f(im):
        b = m.predict(im, imgsz=size, conf=conf, iou=.5, max_det=1000, verbose=False, device="cpu")[0].boxes
        return np.c_[b.xywh.numpy(), b.conf.numpy()]
    return f


def rpee_fast(rows=None, size=1280, conf=.25, threads=4):
    """The same weights exported to ONNX (about twice as fast on a CPU). rows = (top, bottom) keeps only that band of the picture, at the same scale."""
    import onnxruntime as ort
    if not (W / "rpee/yolov11x.onnx").exists():
        from ultralytics import YOLO; YOLO(W / "rpee/yolov11x.pt").export(format="onnx", imgsz=1280, dynamic=True, simplify=False, opset=17)
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; s = ort.InferenceSession(str(W / "rpee/yolov11x.onnx"), o, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    def f(im):
        t = 0
        if rows: t = rows[0]; im = im[rows[0]:rows[1]]
        r = size / im.shape[1]; q = cv2.resize(im, None, fx=r, fy=r) if r != 1 else im; h = -(-q.shape[0] // 32) * 32; p = np.full((h, size, 3), 114, np.uint8); p[:q.shape[0]] = q
        q = s.run(None, {n: (p[None, :, :, ::-1].transpose(0, 3, 1, 2) / 255).astype(np.float32)})[0][0].T; q = q[q[:, 4] > conf]
        if not len(q): return np.zeros((0, 5))
        k = np.asarray(cv2.dnn.NMSBoxes(np.c_[q[:, :2] - q[:, 2:4] / 2, q[:, 2:4]].tolist(), q[:, 4].tolist(), conf, .5)).ravel(); q = q[k, :5].astype(float); q[:, :4] /= r; q[:, 1] += t; return q
    return f


def distant(tile=640, conf=.25, threads=4):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; s = ort.InferenceSession(str(W / "distant/model.onnx"), o, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    def f(im):
        H, L = im.shape[:2]; R = []
        starts = lambda k: [0] if k <= tile else np.linspace(0, k - tile, int(np.ceil((k - 80) / (tile - 80)))).astype(int)
        for y in starts(H):
            for x in starts(L):
                p = np.full((tile, tile, 3), 114, np.uint8); c = im[y:y + tile, x:x + tile]; p[:c.shape[0], :c.shape[1]] = c
                q = s.run(None, {n: (p[None, :, :, ::-1].transpose(0, 3, 1, 2) / 255).astype(np.float32)})[0][0].T; q = q[q[:, 4] > conf]; q[:, :2] += (x, y); R.append(q)
        q = np.concatenate(R)
        if not len(q): return q
        k = cv2.dnn.NMSBoxes(np.c_[q[:, :2] - q[:, 2:4] / 2, q[:, 2:4]].tolist(), q[:, 4].tolist(), conf, .5); return q[np.asarray(k).ravel()]
    return f
