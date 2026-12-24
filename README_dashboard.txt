# PPE Interlock Streamlit Dashboard — Ubuntu

Keep `app.py`, `ppe.pt`, and `yolo26n.pt` in the same project folder. Activate your existing virtual environment, then run:

```bash
pip install -r requirements.txt
```

If OpenCV reports missing system libraries on Ubuntu:

```bash
sudo apt update
sudo apt install -y libgl1 libglib2.0-0
```

Start the dashboard:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Input modes

- **Upload video:** select MP4, AVI, MOV or MKV in the browser.
- **Video file path:** enter a path accessible to the computer running Streamlit.
- **Live camera:** allow browser camera permission. The camera is captured by the browser through WebRTC; it is not opened directly through `/dev/video0`. Localhost on the Ubuntu machine is the easiest configuration. Remote browser access can require HTTPS and suitable WebRTC network connectivity.

The live interlock latches STOPPED after a missing-PPE condition persists for 0.5 seconds. Reset is allowed only after the active violation clears. The incident database is `incidents.db`; processed batch output is `dashboard_output.mp4`.

The danger-zone polygon is scaled from the supplied 640x360 factory-video calibration. Recalibrate it if the camera view changes.

**Safety:** This is an educational simulation, not a certified industrial safety system. Do not connect it to or rely on it to control real machinery.
