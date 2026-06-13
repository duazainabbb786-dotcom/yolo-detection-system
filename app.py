"""
AI Exam Cheating Detector — Phone Detection Alert System
Built with YOLOv8 + OpenCV + Streamlit
"""

import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import time
import os

from utils.detector import ObjectDetector
from utils.database import DetectionDatabase
from utils.ui_components import (
    render_header,
    render_sidebar,
    render_stats_cards,
    render_detection_table,
    render_footer,
)

st.set_page_config(
    page_title="Exam Cheating Detector",
    page_icon="📵",
    layout="wide",
    initial_sidebar_state="expanded",
)

def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ─── Session State ───────────────────────────────────────────────────────────
defaults = {
    "running": False,
    "detector": None,
    "db": DetectionDatabase(),
    "frame_count": 0,
    "detection_count": 0,
    "unique_classes": set(),
    "cam_error": None,
    "phone_alert_active": False,
    "phone_alert_count": 0,
    "phone_first_seen": None,
    "last_alert_time": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── Header + Sidebar ────────────────────────────────────────────────────────
render_header()
render_sidebar(st.session_state.db)
conf_threshold = st.session_state.get("conf_threshold", 0.50)

# ─── Layout ──────────────────────────────────────────────────────────────────
col_feed, col_panel = st.columns([3, 2], gap="large")

with col_feed:
    st.markdown('<div class="section-label">📡 LIVE SURVEILLANCE FEED</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        start_btn = st.button("▶ Start Monitoring", use_container_width=True,
                              type="primary", disabled=st.session_state.running)
    with c2:
        stop_btn = st.button("⏹ Stop", use_container_width=True,
                             disabled=not st.session_state.running)
    with c3:
        clear_btn = st.button("🗑 Clear Log", use_container_width=True)

    alert_banner = st.empty()
    buzzer_placeholder = st.empty()   # 🔊 dedicated spot for buzzer
    video_placeholder = st.empty()
    status_placeholder = st.empty()

with col_panel:
    st.markdown('<div class="section-label">📊 INCIDENT LOG</div>', unsafe_allow_html=True)
    stats_placeholder = st.empty()
    st.markdown('<div class="section-label" style="margin-top:16px">📋 DETECTION HISTORY</div>', unsafe_allow_html=True)
    table_placeholder = st.empty()

# ─── Button Handlers ─────────────────────────────────────────────────────────
if start_btn:
    st.session_state.cam_error = None
    test_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not test_cap.isOpened():
        test_cap.release()
        test_cap = cv2.VideoCapture(0)
    if test_cap.isOpened():
        test_cap.release()
        st.session_state.running = True
        st.session_state.detector = ObjectDetector(conf_threshold=conf_threshold)
        st.session_state.frame_count = 0
        st.session_state.detection_count = 0
        st.session_state.unique_classes = set()
        st.session_state.phone_alert_active = False
        st.session_state.phone_alert_count = 0
        st.session_state.phone_first_seen = None
    else:
        test_cap.release()
        st.session_state.cam_error = "❌ Cannot open webcam. Make sure it is connected and not used by another app."
    st.rerun()

if stop_btn:
    st.session_state.running = False
    if st.session_state.detector:
        st.session_state.detector.release()
        st.session_state.detector = None
    st.rerun()

if clear_btn:
    st.session_state.db.clear()
    st.session_state.detection_count = 0
    st.session_state.unique_classes = set()
    st.session_state.phone_alert_count = 0
    st.session_state.phone_first_seen = None
    st.rerun()

if st.session_state.cam_error:
    status_placeholder.error(st.session_state.cam_error)

# ─── Idle Screen ─────────────────────────────────────────────────────────────
if not st.session_state.running:
    video_placeholder.markdown(
        """
        <div class="idle-screen">
            <div class="idle-icon">📵</div>
            <div class="idle-text">Exam Cheating Detector — Ready</div>
            <div class="idle-subtext">Press <strong>Start Monitoring</strong> to begin surveillance</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not st.session_state.cam_error:
        status_placeholder.markdown(
            '<div class="status-badge status-idle">● SYSTEM IDLE — No Active Session</div>',
            unsafe_allow_html=True,
        )
    with stats_placeholder.container():
        render_stats_cards(0, 0, 0, set(), 0)
    with table_placeholder.container():
        render_detection_table(st.session_state.db.get_recent(20))
    render_footer()
    st.stop()

# ─── Active Detection Loop ────────────────────────────────────────────────────
detector = st.session_state.detector
db = st.session_state.db

if detector is None or not detector.is_opened():
    st.session_state.running = False
    status_placeholder.error("⚠ Webcam lost. Please stop and restart.")
    st.rerun()

status_placeholder.markdown(
    '<div class="status-badge status-live">● LIVE — Monitoring for Phone Usage</div>',
    unsafe_allow_html=True,
)

t_start = time.time()
failures = 0

while st.session_state.running:
    ret, frame = detector.read_frame()

    if not ret or frame is None:
        failures += 1
        if failures > 15:
            status_placeholder.error("⚠ Camera feed lost.")
            st.session_state.running = False
            break
        time.sleep(0.05)
        continue

    failures = 0

    # ── Run AI Detection ──────────────────────────────────────────────────────
    try:
        annotated_frame, detections = detector.detect(frame)
    except Exception as e:
        st.error(f"Detection error: {e}")
        break

    st.session_state.frame_count += 1

    # ── Phone Alert Logic ─────────────────────────────────────────────────────
    phone_detected_now = any(
        d["class"] in ("cell phone", "phone", "mobile phone")
        for d in detections
    )

    # True only on the first frame the phone appears — so buzzer fires once
    just_detected = phone_detected_now and not st.session_state.phone_alert_active

    if phone_detected_now:
        if st.session_state.phone_first_seen is None:
            st.session_state.phone_first_seen = datetime.now().strftime("%H:%M:%S")

        st.session_state.phone_alert_active = True
        st.session_state.phone_alert_count += 1

        # Flash red border on the video frame
        h, w = annotated_frame.shape[:2]
        cv2.rectangle(annotated_frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        cv2.putText(
            annotated_frame,
            "WARNING: PHONE DETECTED",
            (20, h - 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # 🔊 Play buzzer ONLY when phone first appears (not every frame)
        if just_detected:
            buzzer_placeholder.empty()
            with buzzer_placeholder:
                components.html("""
                    <script>
                        (function() {
                            var ctx = new (window.AudioContext || window.webkitAudioContext)();

                            function beep(startTime) {
                                var osc = ctx.createOscillator();
                                var gain = ctx.createGain();
                                osc.connect(gain);
                                gain.connect(ctx.destination);
                                osc.type = 'square';
                                osc.frequency.setValueAtTime(880, startTime);
                                gain.gain.setValueAtTime(0.8, startTime);
                                gain.gain.exponentialRampToValueAtTime(0.001, startTime + 0.3);
                                osc.start(startTime);
                                osc.stop(startTime + 0.3);
                            }

                            // Three sharp beeps: beep beep beep
                            beep(ctx.currentTime);
                            beep(ctx.currentTime + 0.4);
                            beep(ctx.currentTime + 0.8);
                        })();
                    </script>
                """, height=0)
        else:
            buzzer_placeholder.empty()

        alert_banner.markdown(
            f"""
            <div class="alert-box alert-danger">
                🚨 <strong>PHONE DETECTED!</strong> &nbsp;|&nbsp;
                Student may be cheating &nbsp;|&nbsp;
                First seen: {st.session_state.phone_first_seen} &nbsp;|&nbsp;
                Alert count: {st.session_state.phone_alert_count}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.session_state.phone_alert_active = False
        buzzer_placeholder.empty()
        alert_banner.markdown(
            """
            <div class="alert-box alert-clear">
                ✅ <strong>ALL CLEAR</strong> — No phone detected
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Save to CSV ───────────────────────────────────────────────────────────
    for obj in detections:
        db.add(obj)
        st.session_state.detection_count += 1
        st.session_state.unique_classes.add(obj["class"])

    # ── FPS Calculation ───────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    fps = st.session_state.frame_count / elapsed if elapsed > 0 else 0

    # ── Show Annotated Frame ──────────────────────────────────────────────────
    rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    video_placeholder.image(rgb, channels="RGB", use_container_width=True)

    # ── Update Right Panel Every 5 Frames ────────────────────────────────────
    if st.session_state.frame_count % 5 == 0:
        with stats_placeholder.container():
            render_stats_cards(
                fps,
                st.session_state.detection_count,
                st.session_state.frame_count,
                st.session_state.unique_classes,
                st.session_state.phone_alert_count,
            )
        with table_placeholder.container():
            render_detection_table(db.get_recent(20))

    time.sleep(0.03)

render_footer()