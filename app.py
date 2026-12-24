import sqlite3, tempfile, threading, time
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="AI PPE Safety Interlock", page_icon="🦺", layout="wide")

PERSON_MODEL, PPE_MODEL = "./yolo26n.pt", "./ppe.pt"
DB_PATH = "incidents.db"
DEFAULT_VIDEO = "78331-565417488_tiny.mp4"
PERSON_CONF, PPE_CONF, VIOLATION_DELAY = 0.35, 0.25, 0.5
ZONE_BASE = np.array([[175, 205], [425, 205], [485, 345], [145, 345]], np.int32)


def db_init():
    with sqlite3.connect(DB_PATH, timeout=10) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL,
            ended_at TEXT, duration_seconds REAL, worker_id TEXT NOT NULL,
            missing_ppe TEXT NOT NULL, machine_state TEXT NOT NULL)""")


def log_start(worker, missing):
    with sqlite3.connect(DB_PATH, timeout=10) as con:
        cur = con.execute(
            "INSERT INTO incidents(started_at,worker_id,missing_ppe,machine_state) VALUES(?,?,?,'STOPPED')",
            (datetime.now().isoformat(timespec="seconds"), worker, ", ".join(sorted(set(missing))))
        )
        return cur.lastrowid


def log_end(incident_id, duration):
    with sqlite3.connect(DB_PATH, timeout=10) as con:
        con.execute("UPDATE incidents SET ended_at=?,duration_seconds=? WHERE id=?",
                    (datetime.now().isoformat(timespec="seconds"), duration, incident_id))


def incidents_df():
    db_init()
    with sqlite3.connect(DB_PATH, timeout=10) as con:
        return pd.read_sql_query(
            "SELECT id AS 'Incident ID',started_at AS 'Started at',ended_at AS 'Ended at',"
            "duration_seconds AS 'Duration (s)',worker_id AS Worker,missing_ppe AS 'Missing PPE',"
            "machine_state AS 'Machine state' FROM incidents ORDER BY id DESC", con)


@st.cache_resource
def models():
    if not Path(PERSON_MODEL).is_file() or not Path(PPE_MODEL).is_file():
        raise FileNotFoundError("Place both yolo26n.pt and ppe.pt beside app.py.")
    return YOLO(PERSON_MODEL), YOLO(PPE_MODEL)


def detect(frame, person_model, ppe_model):
    h, w = frame.shape[:2]
    zone = ZONE_BASE.copy()
    zone[:, 0] = np.clip(zone[:, 0] * w / 640, 0, w - 1).astype(np.int32)
    zone[:, 1] = np.clip(zone[:, 1] * h / 360, 0, h - 1).astype(np.int32)
    pr = person_model.predict(frame, classes=[0], conf=PERSON_CONF, imgsz=640, verbose=False)[0]
    rr = ppe_model.predict(frame, conf=PPE_CONF, imgsz=640, verbose=False)[0]
    people = [] if pr.boxes is None else [tuple(map(int, b.xyxy[0].cpu().tolist())) for b in pr.boxes]
    dets = []
    if rr.boxes is not None:
        for b in rr.boxes:
            xy = tuple(map(int, b.xyxy[0].cpu().tolist()))
            cid = int(b.cls[0].item())
            dets.append((xy, ppe_model.names[cid], float(b.conf[0].item())))

    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone], (0, 120, 255))
    out = cv2.addWeighted(overlay, .12, frame, .88, 0)
    cv2.polylines(out, [zone], True, (0, 165, 255), 2)
    cv2.putText(out, "MACHINE DANGER ZONE", (int(zone[0][0]), max(22, int(zone[0][1])-8)),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 165, 255), 2)

    violations, summaries = [], []
    for n, (x1, y1, x2, y2) in enumerate(people, 1):
        foot = ((x1+x2)//2, y2)
        inside = cv2.pointPolygonTest(zone, (float(foot[0]), float(foot[1])), False) >= 0
        labels = [label for (a,b,c,d), label, conf in dets
                  if x1 <= (a+c)//2 <= x2 and y1 <= (b+d)//2 <= y2]
        missing = [p for p, no in (("helmet","no_helmet"),("vest","no_vest")) if no in labels]
        if not inside:
            text, color = "OUTSIDE ZONE", (130,130,130)
        elif missing:
            text, color = "MISSING " + " + ".join(missing).upper(), (0,0,255)
            violations.append((f"Worker {n}", missing))
        elif "helmet" in labels and "vest" in labels:
            text, color = "COMPLIANT", (0,200,0)
        else:
            text, color = "CHECK PPE", (0,200,255)
        summaries.append(f"Worker {n}: {text}")
        cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
        cv2.putText(out, f"Worker {n}: {text}", (x1,max(20,y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX,.48,color,2)
    for (x1,y1,x2,y2), label, conf in dets:
        color = (0,0,255) if label.startswith("no_") else (255,200,0)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
        cv2.putText(out,f"{label} {conf:.2f}",(x1,max(18,y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,color,2)
    return out, violations, summaries


def batch_video(path, preview, progress, status):
    pm, vm = models()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out_path = "dashboard_output.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
    state, pending, incident, incident_start, count = "RUNNING", None, None, None, 0
    created, last = 0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            count += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if t <= 0 and count > 1: t = (count-1)/fps
            annotated, violations, _ = detect(frame, pm, vm)
            if violations:
                if pending is None: pending = t
                if t-pending >= VIOLATION_DELAY:
                    state = "STOPPED"
                    if incident is None:
                        incident_start = pending
                        incident = log_start(violations[0][0], violations[0][1])
                        created += 1
            else:
                pending = None
                if incident is not None:
                    log_end(incident, max(0,t-incident_start))
                    incident, incident_start = None, None
            col = (0,190,0) if state == "RUNNING" else (0,0,255)
            cv2.rectangle(annotated,(8,8),(390,48),(30,30,30),-1)
            cv2.putText(annotated,f"SIMULATED MACHINE: {state}",(17,35),
                        cv2.FONT_HERSHEY_SIMPLEX,.58,col,2)
            writer.write(annotated)
            last = cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB)
            if count == 1 or count % max(1,int(fps/2)) == 0:
                preview.image(last,channels="RGB",use_container_width=True)
                status.write(f"Frame {count:,}/{total:,} — machine: {state}")
            progress.progress(min(count/total,1.0))
        if incident is not None:
            log_end(incident,max(0,(count/fps)-incident_start))
    finally:
        cap.release()
        writer.release()
    return state,count,created,out_path


class LiveState:
    def __init__(self, pm, vm):
        self.pm, self.vm = pm, vm
        self.lock = threading.Lock()
        self.state, self.pending, self.incident = "RUNNING", None, None
        self.incident_started, self.active, self.workers, self.error = None, False, [], None

    def process(self, frame):
        annotated, violations, workers = detect(frame,self.pm,self.vm)
        now = time.monotonic()
        with self.lock:
            self.workers, self.active = workers, bool(violations)
            if violations:
                if self.pending is None: self.pending = now
                if now-self.pending >= VIOLATION_DELAY:
                    self.state = "STOPPED"
                    if self.incident is None:
                        self.incident = log_start(violations[0][0],violations[0][1])
                        self.incident_started = now
            else:
                self.pending = None
                if self.incident is not None:
                    log_end(self.incident,now-self.incident_started)
                    self.incident, self.incident_started = None, None
            state, active = self.state, self.active
        col = (0,190,0) if state == "RUNNING" else (0,0,255)
        cv2.rectangle(annotated,(8,8),(390,48),(30,30,30),-1)
        cv2.putText(annotated,f"SIMULATED MACHINE: {state}",(17,35),
                    cv2.FONT_HERSHEY_SIMPLEX,.58,col,2)
        if active:
            cv2.putText(annotated,"PPE VIOLATION IN DANGER ZONE",(15,72),
                        cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,255),2)
        return annotated

    def snapshot(self):
        with self.lock:
            return self.state,list(self.workers),self.active,self.error

    def reset(self):
        with self.lock:
            if self.active: return False
            self.state, self.pending = "RUNNING", None
            return True


def main():
    db_init()
    st.title("🦺 AI-Based PPE Detection & Simulated Machine Interlock")
    st.caption("Occupational health & safety prototype | Upload, file path or live browser camera")
    with st.sidebar:
        mode = st.radio("Input source",["Upload video","Video file path","Live camera"])
        st.divider()
        st.write(f"Person confidence: `{PERSON_CONF:.2f}`")
        st.write(f"PPE confidence: `{PPE_CONF:.2f}`")
        st.write(f"Violation persistence: `{VIOLATION_DELAY:.1f}s`")
        st.caption("The machine is simulated; no physical equipment is controlled.")

    if mode in ("Upload video","Video file path"):
        path = None
        if mode == "Upload video":
            upload = st.file_uploader("Choose a video",type=["mp4","avi","mov","mkv"])
            if upload:
                suffix = Path(upload.name).suffix or ".mp4"
                temp = tempfile.NamedTemporaryFile(delete=False,suffix=suffix)
                temp.write(upload.getbuffer()); temp.close()
                path = temp.name
                st.caption(f"Selected: {upload.name}")
        else:
            path = st.text_input("Video path",DEFAULT_VIDEO)
        c1,c2 = st.columns([1.6,1])
        with c1:
            st.subheader("Video monitoring")
            preview, progress, status = st.empty(), st.progress(0), st.empty()
        with c2:
            st.subheader("Machine interlock")
            machine, frames, logs = st.empty(), st.empty(), st.empty()
        run = st.button("▶ Run safety monitoring",type="primary",disabled=not bool(path))
        if run:
            try:
                state,n,created,out = batch_video(path,preview,progress,status)
                if state == "STOPPED": machine.error("MACHINE STOPPED — interlock latched")
                else: machine.success("MACHINE RUNNING")
                frames.metric("Frames processed",n)
                logs.metric("New incidents logged",created)
                st.success("Video analysis completed.")
                st.video(out)
            except Exception as exc:
                machine.error("MACHINE FAULT — safe state")
                st.error(str(exc))
            finally:
                if mode == "Upload video" and path and Path(path).exists():
                    Path(path).unlink(missing_ok=True)
    else:
        st.subheader("Live browser camera")
        st.warning("Allow camera access in your browser. On this Ubuntu computer, use http://localhost:8501.")
        try:
            pm,vm = models()
            if "live_state" not in st.session_state:
                st.session_state.live_state = LiveState(pm,vm)
            monitor = st.session_state.live_state

            def callback(video_frame):
                try:
                    frame = video_frame.to_ndarray(format="bgr24")
                    return av.VideoFrame.from_ndarray(monitor.process(frame),format="bgr24")
                except Exception as exc:
                    with monitor.lock:
                        monitor.error, monitor.state = str(exc),"FAULT"
                    frame = video_frame.to_ndarray(format="bgr24")
                    cv2.putText(frame,"MACHINE FAULT",(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                    return av.VideoFrame.from_ndarray(frame,format="bgr24")

            webrtc_streamer(key="ppe-camera",mode=WebRtcMode.SENDRECV,
                video_frame_callback=callback,
                media_stream_constraints={"video":True,"audio":False},
                async_processing=True)
            st.caption("The webcam is captured by the browser. Close other apps using the camera if it fails to start.")
            state,workers,active,error = monitor.snapshot()
            a,b,c = st.columns(3)
            if state == "RUNNING": a.success("MACHINE RUNNING")
            elif state == "STOPPED": a.error("MACHINE STOPPED")
            else: a.error("MACHINE FAULT")
            b.metric("Workers detected",len(workers))
            c.metric("Active PPE violation","YES" if active else "NO")
            st.write("**Worker status**")
            for worker in workers: st.write("• "+worker)
            if not workers: st.write("No workers detected in the current frame.")
            if error: st.error(error)
            if state == "STOPPED" and st.button("Reset simulated machine",type="primary"):
                if monitor.reset(): st.success("Reset to RUNNING."); st.rerun()
                else: st.error("Reset blocked: an active PPE violation remains.")
            if state == "FAULT": st.error("Resolve the camera/processing fault and restart the live session.")
        except Exception as exc:
            st.error(f"Live camera could not be initialized: {exc}")

    st.divider()
    st.subheader("Incident history")
    df = incidents_df()
    if df.empty: st.info("No incidents recorded yet.")
    else:
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.download_button("Download incident log (CSV)",df.to_csv(index=False).encode("utf-8"),
                           "ppe_incident_log.csv","text/csv")
    st.caption("Educational prototype only—not a certified safety device. Never connect it to or rely on it to control real machinery.")


if __name__ == "__main__":
    main()
