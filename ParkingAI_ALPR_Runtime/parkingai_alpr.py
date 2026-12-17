"""ParkingAI runtime used by Notebook 02 and by the Streamlit app."""
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"
CCT_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"

def normalize(text: str) -> str:
    return re.sub(r"[\s.\-]+", "", text.upper())

class PlateCRNN(nn.Module):
    """CNN encoder and bidirectional GRU with CTC classification."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,40)),
        )
        self.sequence = nn.GRU(128,96,bidirectional=True,batch_first=True)
        self.classifier = nn.Linear(192, len(ALPHABET)+1)

    def forward(self, image):
        encoded = self.encoder(image).squeeze(2).transpose(1,2)
        sequence, _ = self.sequence(encoded)
        return self.classifier(sequence)

def crnn_input(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    if w/h < 2.15 and h >= 14:
        # A plate with two lines is read top, then bottom. Look for the
        # lowest horizontal ink density around the middle of the crop.
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        start,end = max(2,int(.38*h)),min(h-2,int(.62*h)+1)
        split = start+int(np.argmin(np.count_nonzero(mask[start:end],axis=1)))
        line_height = max(split,h-split)
        top = cv2.resize(gray[:split],(w,line_height))
        bottom = cv2.resize(gray[split:],(w,line_height))
        gray = np.concatenate((top, np.full((line_height,max(2,w//20)),255,np.uint8), bottom), axis=1)
    return torch.from_numpy(cv2.resize(gray,(160,48))[None].astype(np.float32)/255.)

def ctc_decode(logits):
    probs = logits.detach().float().softmax(-1).cpu().numpy()
    outputs = []
    for sample in probs:
        ids = sample.argmax(1)
        tokens, confidence, prev = [], [], 0
        for index, token in enumerate(ids):
            if token and token != prev:
                tokens.append(ALPHABET[token-1])
                confidence.append(float(sample[index,token]))
            prev = token
        outputs.append(("".join(tokens), min(confidence,default=0.)))
    return outputs

def create_cct(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    spec = session.get_inputs()[0]
    if spec.shape[1:] != [64,128,3] or spec.type != "tensor(uint8)":
        raise ValueError("Input CCT OCR không khớp HWC RGB uint8 64×128.")
    return session

def cct_read(session, crop):
    rgb = cv2.cvtColor(cv2.resize(crop,(128,64)),cv2.COLOR_BGR2RGB)
    probs = session.run(None,{session.get_inputs()[0].name:rgb[None]})[0][0]
    if probs.shape != (9,len(CCT_ALPHABET)):
        raise ValueError(f"Shape CCT OCR chưa được hỗ trợ: {probs.shape}")
    tokens = probs.argmax(1)
    raw = "".join(CCT_ALPHABET[k] for k in tokens)
    text = raw.rstrip("_")
    confidence = float(min((probs[i,tokens[i]] for i in range(len(text))),default=0.))
    return normalize(text), confidence

def create_global(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    spec = session.get_inputs()[0]
    if spec.shape[1:]!=[70,140,1] or spec.type!="tensor(uint8)":
        raise ValueError("Input FastPlateOCR Global phải là ảnh xám uint8 70×140.")
    return session

def global_read(session,crop):
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    raster = cv2.resize(gray,(140,70))[None,:,:,None]
    vector = session.run(None,{session.get_inputs()[0].name:raster})[0][0]
    if vector.size != 9*len(CCT_ALPHABET):
        raise ValueError(f"Shape FastPlateOCR Global chưa được hỗ trợ: {vector.shape}")
    probs = vector.reshape(9,len(CCT_ALPHABET))
    tokens = probs.argmax(1)
    raw = "".join(CCT_ALPHABET[k] for k in tokens)
    text = raw.rstrip("_")
    confidence = float(min((probs[i,tokens[i]] for i in range(len(text))),default=0.))
    return normalize(text),confidence

def plate_valid(text):
    # The demo handles supported Latin letters and digits across plate
    # formats. OCR confidence and agreement are checked independently.
    return bool(re.fullmatch(r"[0-9A-ZĐ]{3,10}",text))

class PlateReader:
    def __init__(self, plate_weights, ocr_weights, ocr_kind="cct", device="cpu",
                 plate_imgsz=512, plate_threshold=.25):
        from ultralytics import YOLO
        self.det = YOLO(str(plate_weights),task="detect")
        if len(self.det.names) != 1:
            raise ValueError("Checkpoint biển số phải có một lớp.")
        self.kind, self.device = ocr_kind, device
        self.size, self.threshold = int(plate_imgsz), float(plate_threshold)
        self.ocr = {"cct":create_cct,"global":create_global,"crnn":self._load_crnn}[ocr_kind](ocr_weights)

    @staticmethod
    def _load_crnn(path):
        model = PlateCRNN().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        return model

    def read(self, crop):
        if crop.size==0 or min(crop.shape[:2]) < 20:
            return None
        result = self.det.predict(crop,imgsz=self.size,conf=self.threshold,max_det=3,
                                  device=self.device,verbose=False)[0]
        h,w = crop.shape[:2]
        # Try the top few crops. A low-score or malformed read of the first
        # crop should not prevent evaluating another valid plate crop.
        readings = []
        for x1,y1,x2,y2,score,_ in result.boxes.data.cpu().tolist():
            if x2-x1 < 24 or y2-y1 < 8:
                continue
            margin = max(1, round(.04*(y2-y1)))
            a,b,c,d = max(0,int(x1)-margin),max(0,int(y1)-margin),min(w,int(x2)+margin+1),min(h,int(y2)+margin+1)
            plate = crop[b:d,a:c]
            if self.kind in {"cct","global"}:
                read = global_read if self.kind=="global" else cct_read
                text, confidence = read(self.ocr,plate)
            else:
                with torch.inference_mode():
                    text, confidence = ctc_decode(self.ocr(crnn_input(plate)[None]))[0]
            readings.append({"plate":text, "confidence":confidence, "plate_confidence":float(score),
                             "box":(a,b,c,d), "image":plate.copy()})
        return max(readings, key=lambda r: (plate_valid(r["plate"]), r["confidence"] * r["plate_confidence"]),
                   default=None)

def choose_plate(readings, min_confidence=.70):
    accepted = defaultdict(list)
    for read in readings:
        if read and plate_valid(read["plate"]) and read["confidence"]>=min_confidence:
            accepted[read["plate"]].append(read)
    if not accepted:
        return None
    ranking = sorted(accepted.values(),key=lambda x:len(x),reverse=True)
    winner_size = len(ranking[0])
    if winner_size < 2 or 3*winner_size < 2*sum(map(len,ranking)):
        return None
    return max(ranking[0], key=lambda x:x["confidence"])

def vietnamese_alert(plate, zone, speak=False):
    if not plate_valid(plate):
        raise ValueError("Chưa có biển số đủ hợp lệ để đưa vào lời cảnh báo.")
    numbers = dict(zip("0123456789",("không","một","hai","ba","bốn","năm","sáu","bảy","tám","chín")))
    identity = ", ".join(numbers.get(ch,ch) for ch in plate) if speak else plate
    return f"Xe mang biển số {identity}, vui lòng di chuyển. Xe đang dừng quá thời gian tại vùng {zone}."

class ParkingAI:
    """One video per instance. process_frame returns tracks, new alerts and closures."""
    def __init__(self, runtime_dir, *, polygon, zone_name="cấm đỗ A", dwell_seconds=8.,
                 device="cpu", vehicle_imgsz=960, track_timeout=1., plate_profile="international"):
        from ultralytics import YOLO
        root = Path(runtime_dir)
        card = json.loads((root/"runtime_manifest.json").read_text(encoding="utf-8"))
        names = card["assets"]
        self.vehicle = YOLO(str(root/names["vehicle"]))
        if set(self.vehicle.names.values()) != {"car","motorcycle"}:
            raise ValueError("Gói cần checkpoint xe ParkingAI hai lớp.")
        setting = card.get("ocr_profiles",{}).get(plate_profile)
        if setting is None:
            if plate_profile != "international" or "ocr_profiles" in card:
                raise ValueError("Chọn plate_profile là international hoặc vietnam.")
            setting = {"file":names["ocr"],"model":card["selected_ocr"]}
        self.reader = PlateReader(root/names["plate"],root/setting["file"],setting["model"],
                                  device=device, plate_imgsz=card["plate_imgsz"])
        self.ocr_min_confidence = float(card["thresholds"]["ocr"])
        self.zone_name, self.dwell, self.device = zone_name,float(dwell_seconds),device
        self.size, self.timeout = int(vehicle_imgsz),float(track_timeout)
        self.polygon = np.asarray(polygon,dtype=np.float32)
        if (self.polygon.ndim!=2 or self.polygon.shape[1]!=2 or len(self.polygon)<3
                or not np.isfinite(self.polygon).all() or self.polygon.min()<0 or self.polygon.max()>1
                or cv2.contourArea(self.polygon)<1e-5 or not 0<self.dwell or not 0<self.timeout):
            raise ValueError("Vùng phải là đa giác trong [0, 1], thời gian phải dương.")
        self.states, self.serial, self.time = {},0,None

    @staticmethod
    def _intersection(a,b):
        return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

    def process_frame(self, bgr, timestamp):
        t = float(timestamp)
        if not np.isfinite(t) or t<0 or (self.time is not None and t<=self.time):
            raise ValueError("timestamp phải tăng theo thời gian video.")
        self.time = t
        h,w = bgr.shape[:2]
        roi = self.polygon*np.array([w,h],dtype=np.float32)
        output = self.vehicle.track(bgr, persist=True, tracker="bytetrack.yaml", imgsz=self.size,
                                    device=self.device, conf=.25, verbose=False)[0].boxes
        ids = [] if output.id is None else output.id.int().cpu().tolist()
        xy = output.xyxy.cpu().numpy()
        labels = output.cls.int().cpu().tolist()
        tracks, alerts, closed = [],[],[]
        for tid in set(self.states).difference(ids):
            if t-self.states[tid]["seen"] > self.timeout:
                prior = self.states.pop(tid)
                if prior["event"]:
                    closed.append(prior["event"])
        for i, tid in enumerate(ids):
            x1,y1,x2,y2 = xy[i].clip([0,0,0,0],[w,h,w,h]).astype(int)
            cls = self.vehicle.names[labels[i]]
            point = np.array([(x1+x2)/2,y2])
            inside = cv2.pointPolygonTest(roi,tuple(point),False)>=0
            state = self.states.get(tid)
            if state is None or t-state["seen"]>self.timeout or not inside:
                if state and state["event"]:
                    closed.append(state["event"])
                state = {"seen":t,"anchor":point,"still_since":t,"reads":deque(maxlen=7),
                         "next_read":t,"event":None,"spoken":False}
                self.states[tid] = state
            state["seen"] = t
            max_drift = max(3., min(x2-x1,y2-y1)*.07)
            if np.linalg.norm(point-state["anchor"]) > max_drift:
                if state["event"]:
                    closed.append(state["event"])
                state.update(anchor=point, still_since=t, event=None, spoken=False,
                             reads=deque(maxlen=7), next_read=t)
            elapsed = t-state["still_since"] if inside else 0.
            if inside and t>=state["next_read"] and not state["spoken"]:
                state["next_read"] = t+.35
                area = max(1,(x2-x1)*(y2-y1))
                box = (x1,y1,x2,y2)
                ambiguous = any(j!=i and self._intersection(box,other)/area>.20 for j,other in enumerate(xy))
                if not ambiguous:
                    reading = self.reader.read(bgr[y1:y2,x1:x2])
                    if reading:
                        state["reads"].append(reading)
            chosen = choose_plate(state["reads"],self.ocr_min_confidence)
            triggered = inside and elapsed>=self.dwell
            if triggered and not state["event"]:
                self.serial += 1
                state["event"] = self.serial
                alerts.append({"event_id":self.serial, "track_id":tid,"second":t,
                               "elapsed_s":elapsed,"zone":self.zone_name, "phase":"created",
                               "vehicle_class":cls,"plate":chosen["plate"] if chosen else None})
            if triggered and chosen and not state["spoken"]:
                state["spoken"] = True
                alerts.append({"event_id":state["event"], "track_id":tid, "second":t,
                               "elapsed_s":elapsed,"zone":self.zone_name,"phase":"announce",
                               "vehicle_class":cls,"plate":chosen["plate"],"confidence":chosen["confidence"],
                               "plate_image":chosen["image"],
                               "alert_text":vietnamese_alert(chosen["plate"],self.zone_name),
                               "speech_text":vietnamese_alert(chosen["plate"],self.zone_name,True)})
            tracks.append({"track_id":tid,"vehicle_class":cls,"box":(x1,y1,x2,y2),
                           "inside":inside,"elapsed_s":elapsed,
                           "status":"alert" if triggered else "watch" if inside else "detected",
                           "plate":chosen["plate"] if chosen else None})
        return {"tracks":tracks,"alerts":alerts,"closed":closed}
