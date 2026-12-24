import argparse
import cv2
import numpy as np
import sqlite3
from datetime import datetime
from ultralytics import YOLO


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PERSON_MODEL_PATH = "./yolo26n.pt"
PPE_MODEL_PATH = "./ppe.pt"

PERSON_CONFIDENCE = 0.35
PPE_CONFIDENCE = 0.25
VIOLATION_DELAY_SECONDS = 0.5
DATABASE_PATH = "incidents.db"

# Initial polygon for the machine area in the 640 x 360 factory video.
# Coordinates are scaled automatically for other video resolutions.
DANGER_ZONE = np.array(
    [[175, 205], [425, 205], [485, 345], [145, 345]],
    dtype=np.int32,
)


def point_inside_zone(point, polygon):
    return cv2.pointPolygonTest(
        polygon, (float(point[0]), float(point[1])), False
    ) >= 0


def initialise_database():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            duration_seconds REAL,
            worker_id TEXT NOT NULL,
            missing_ppe TEXT NOT NULL,
            machine_state TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def main():
    parser = argparse.ArgumentParser(
        description="PPE monitoring with a simulated machine interlock and incident logging."
    )
    parser.add_argument(
        "--video",
        default="78331-565417488_tiny.mp4",
        help="Input video path (default: factory video).",
    )
    parser.add_argument(
        "--save",
        default="annotated_monitor.mp4",
        help="Output annotated video path.",
    )
    args = parser.parse_args()

    person_model = YOLO(PERSON_MODEL_PATH)
    ppe_model = YOLO(PPE_MODEL_PATH)
    db = initialise_database()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        db.close()
        raise SystemExit(f"ERROR: Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sx, sy = width / 640.0, height / 360.0
    zone = DANGER_ZONE.copy()
    zone[:, 0] = np.clip(zone[:, 0] * sx, 0, width - 1).astype(np.int32)
    zone[:, 1] = np.clip(zone[:, 1] * sy, 0, height - 1).astype(np.int32)

    writer = cv2.VideoWriter(
        args.save,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        db.close()
        raise SystemExit(f"ERROR: Could not create output video: {args.save}")

    machine_state = "RUNNING"
    violation_start_video_time = None
    open_incident_id = None
    incident_start_video_time = None
    incident_start_wall_time = None
    incident_worker = "Unknown"
    incident_missing_ppe = ""
    frame_index = 0

    print("PPE monitoring started.")
    print("Incident database:", DATABASE_PATH)
    print("Controls: Q = quit, R = reset when the violation has cleared.")

    def close_incident(end_video_time):
        nonlocal open_incident_id, incident_start_video_time
        if open_incident_id is None:
            return

        duration = max(0.0, end_video_time - incident_start_video_time)
        db.execute(
            """
            UPDATE incidents
            SET ended_at = ?, duration_seconds = ?
            WHERE id = ?
            """,
            (datetime.now().isoformat(timespec="seconds"), duration, open_incident_id),
        )
        db.commit()
        print(
            f"Incident #{open_incident_id} closed "
            f"(video duration: {duration:.2f}s)."
        )
        open_incident_id = None
        incident_start_video_time = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                machine_state = "STOPPED"
                print("Video ended. Simulated machine STOPPED.")
                if open_incident_id is not None:
                    close_incident(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
                break

            frame_index += 1
            video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if video_time <= 0 and frame_index > 1:
                video_time = (frame_index - 1) / fps

            person_result = person_model.predict(
                frame, classes=[0], conf=PERSON_CONFIDENCE,
                imgsz=640, verbose=False
            )[0]
            ppe_result = ppe_model.predict(
                frame, conf=PPE_CONFIDENCE, imgsz=640, verbose=False
            )[0]

            people = []
            if person_result.boxes is not None:
                for box in person_result.boxes:
                    people.append(
                        tuple(map(int, box.xyxy[0].cpu().tolist()))
                    )

            ppe_detections = []
            if ppe_result.boxes is not None:
                for box in ppe_result.boxes:
                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].cpu().tolist()
                    )
                    class_id = int(box.cls[0].item())
                    ppe_detections.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "label": ppe_model.names[class_id],
                            "confidence": float(box.conf[0].item()),
                        }
                    )

            worker_violations = []

            overlay = frame.copy()
            cv2.fillPoly(overlay, [zone], (0, 120, 255))
            frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)
            cv2.polylines(frame, [zone], True, (0, 165, 255), 2)
            cv2.putText(
                frame, "MACHINE DANGER ZONE",
                (max(5, int(zone[0][0])), max(22, int(zone[0][1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2
            )

            for worker_index, (px1, py1, px2, py2) in enumerate(people, start=1):
                foot_point = ((px1 + px2) // 2, py2)
                inside_zone = point_inside_zone(foot_point, zone)

                worker_labels = []
                for detection in ppe_detections:
                    x1, y1, x2, y2 = detection["box"]
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    if px1 <= cx <= px2 and py1 <= cy <= py2:
                        worker_labels.append(detection["label"])

                missing_items = []
                if "no_helmet" in worker_labels:
                    missing_items.append("helmet")
                if "no_vest" in worker_labels:
                    missing_items.append("vest")

                if not inside_zone:
                    status, box_color = "OUTSIDE ZONE", (130, 130, 130)
                elif missing_items:
                    status = "MISSING " + " + ".join(missing_items).upper()
                    box_color = (0, 0, 255)
                    worker_violations.append(
                        (f"Worker {worker_index}", missing_items)
                    )
                elif "helmet" in worker_labels and "vest" in worker_labels:
                    status, box_color = "COMPLIANT", (0, 200, 0)
                else:
                    status, box_color = "CHECK PPE", (0, 200, 255)

                cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)
                cv2.circle(frame, foot_point, 5, (255, 255, 255), -1)
                cv2.putText(
                    frame, f"Worker {worker_index}: {status}",
                    (px1, max(20, py1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, box_color, 2
                )

            for detection in ppe_detections:
                x1, y1, x2, y2 = detection["box"]
                label = detection["label"]
                color = (0, 0, 255) if label.startswith("no_") else (255, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"{label} {detection['confidence']:.2f}",
                    (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2
                )

            active_violation = bool(worker_violations)

            if active_violation:
                if violation_start_video_time is None:
                    violation_start_video_time = video_time
                elif video_time - violation_start_video_time >= VIOLATION_DELAY_SECONDS:
                    machine_state = "STOPPED"

                    # Insert one incident per continuous violation episode.
                    if open_incident_id is None:
                        incident_worker, items = worker_violations[0]
                        incident_missing_ppe = ", ".join(sorted(set(items)))
                        incident_start_video_time = violation_start_video_time
                        incident_start_wall_time = datetime.now().isoformat(
                            timespec="seconds"
                        )
                        cursor = db.execute(
                            """
                            INSERT INTO incidents
                            (started_at, worker_id, missing_ppe, machine_state)
                            VALUES (?, ?, ?, ?)
                            """,
                            (
                                incident_start_wall_time,
                                incident_worker,
                                incident_missing_ppe,
                                "STOPPED",
                            ),
                        )
                        open_incident_id = cursor.lastrowid
                        db.commit()
                        print(
                            f"Logged incident #{open_incident_id}: "
                            f"{incident_worker}, missing {incident_missing_ppe}"
                        )
            else:
                violation_start_video_time = None
                if open_incident_id is not None:
                    close_incident(video_time)

            state_color = (0, 200, 0) if machine_state == "RUNNING" else (0, 0, 255)
            cv2.rectangle(frame, (8, 8), (370, 48), (30, 30, 30), -1)
            cv2.putText(
                frame, f"SIMULATED MACHINE: {machine_state}",
                (17, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.58, state_color, 2
            )

            if active_violation:
                cv2.putText(
                    frame, "PPE VIOLATION IN DANGER ZONE",
                    (15, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2
                )
            if machine_state == "STOPPED" and not active_violation:
                cv2.putText(
                    frame, "PPE restored - press R to reset",
                    (15, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2
                )

            writer.write(frame)
            cv2.imshow("AI PPE Safety Monitoring", frame)

            key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
            if key == ord("q"):
                if open_incident_id is not None:
                    close_incident(video_time)
                break
            if key == ord("r") and not active_violation:
                machine_state = "RUNNING"
                violation_start_video_time = None
                print("Machine manually reset to RUNNING.")

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        db.close()

    print(f"Annotated video saved to: {args.save}")
    print(f"Incident records saved in: {DATABASE_PATH}")


if __name__ == "__main__":
    main()
