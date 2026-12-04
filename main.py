import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Smart Queue & Live Wait-Time Analyzer", layout="wide")
st.title("Smart Queue & Live Wait-Time Analyzer (YOLOv8)")

MODEL_PATH = "yolov8n.pt"
PERSON_CLASS_ID = 0


@st.cache_resource
def load_yolo(model_path: str = MODEL_PATH) -> YOLO:
    return YOLO(model_path)


def format_ts(seconds: float) -> str:
    mins, secs = divmod(max(0.0, seconds), 60)
    return f"{int(mins):02d}:{secs:05.2f}"


def congestion_level(count: int) -> str:
    if count == 0:
        return "Empty"
    if count <= 2:
        return "Low"
    if count <= 5:
        return "Moderate"
    return "High / Crowded"


def get_sorted_person_boxes(result, conf_thresh: float, queue_order: str):
    boxes = [
        b for b in result.boxes if int(b.cls[0]) == PERSON_CLASS_ID and float(b.conf[0]) >= conf_thresh
    ]
    if queue_order == "Right to Left (x2 desc)":
        boxes.sort(key=lambda b: float(b.xyxy[0][2]), reverse=True)
    elif queue_order == "Left to Right (x1 asc)":
        boxes.sort(key=lambda b: float(b.xyxy[0][0]))
    elif queue_order == "Bottom to Top (y2 desc)":
        boxes.sort(key=lambda b: float(b.xyxy[0][3]), reverse=True)
    else:
        boxes.sort(key=lambda b: float(b.xyxy[0][1]))
    return boxes


def draw_person_boxes(
    frame,
    result,
    conf_thresh: float,
    sec_per_person: float,
    queue_order: str,
    first_being_served: bool,
):
    annotated = frame.copy()
    ordered_boxes = get_sorted_person_boxes(result, conf_thresh, queue_order)

    for idx, box in enumerate(ordered_boxes, start=1):
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        score = float(box.conf[0])

        wait_mult = (idx - 1) if first_being_served else idx
        person_wait_sec = round(wait_mult * sec_per_person, 1)

        label = f"#{idx} ~{person_wait_sec:.0f}s ({score:.2f})"
        color = (0, 200, 100)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top_y = max(th + 8, y1 - 6)
        cv2.rectangle(
            annotated,
            (x1, top_y - th - 4),
            (x1 + tw + 6, top_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, top_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
        )

    return annotated


def get_frame_preview(
    video_path: str,
    frame_num: int,
    model: YOLO,
    conf: float,
    show_boxes: bool,
    sec_per_person: float,
    queue_order: str,
    first_being_served: bool,
):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        return None

    if show_boxes:
        results = model.predict(source=frame, conf=conf, classes=[PERSON_CLASS_ID], verbose=False)
        frame = draw_person_boxes(
            frame, results[0], conf, sec_per_person, queue_order, first_being_served
        )

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def transcode_to_h264_if_possible(src_path: str) -> str:
    """Ensures browser-friendly H.264 MP4 when ffmpeg is available."""
    if not shutil.which("ffmpeg"):
        return src_path

    out_path = str(Path(src_path).with_name(f"{Path(src_path).stem}_h264.mp4"))
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        src_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        out_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        return out_path
    except subprocess.SubprocessError:
        return src_path


def compute_dynamic_queue_metrics(
    raw_records: list[dict],
    fallback_service_sec: float,
    rate_mode: str,
    window_sec: float,
    first_being_served: bool,
) -> pd.DataFrame:
    """
    Estimates service time from decreases in queue size over a rolling window,
    then computes live & rolling wait times at every timestamp.
    """
    if not raw_records:
        return pd.DataFrame()

    df = pd.DataFrame(raw_records).sort_values("timestamp_sec").reset_index(drop=True)

    drop_events: list[tuple[float, int]] = []
    last_drop_time = float(df.loc[0, "timestamp_sec"])

    observed_rates = []
    live_rates = []
    live_waits = []
    flow_states = []

    prev_count = int(df.loc[0, "people_count"])

    for idx, row in df.iterrows():
        t = float(row["timestamp_sec"])
        curr_count = int(row["people_count"])

        if idx > 0:
            delta_n = curr_count - prev_count
            if delta_n < 0:
                departed = -delta_n
                drop_events.append((t, departed))
                last_drop_time = t
            if delta_n < 0:
                flow_states.append("Clearing / Moving")
            elif delta_n > 0:
                flow_states.append("Building Up")
            else:
                flow_states.append("Steady")
        else:
            flow_states.append("Start")

        recent_drops = [(et, dep) for (et, dep) in drop_events if (t - et) <= window_sec]
        total_departed = sum(dep for _, dep in recent_drops)

        if total_departed > 0:
            span = max(1.0, min(window_sec, t - float(df.loc[0, "timestamp_sec"])))
            obs_sec_per_person = max(1.0, min(300.0, span / total_departed))
        else:
            obs_sec_per_person = None

        if rate_mode == "Manual Fixed":
            effective_rate = float(fallback_service_sec)
        elif rate_mode == "Queue Movement (Dynamic)":
            effective_rate = obs_sec_per_person if obs_sec_per_person is not None else float(fallback_service_sec)
        else:
            if obs_sec_per_person is not None:
                effective_rate = 0.7 * obs_sec_per_person + 0.3 * float(fallback_service_sec)
            else:
                effective_rate = float(fallback_service_sec)

        effective_count = max(0, curr_count - 1) if (first_being_served and curr_count > 0) else curr_count
        est_wait = round(effective_count * effective_rate, 1)

        observed_rates.append(round(obs_sec_per_person, 2) if obs_sec_per_person is not None else None)
        live_rates.append(round(effective_rate, 2))
        live_waits.append(est_wait)
        prev_count = curr_count

    df["observed_sec_per_person"] = observed_rates
    df["effective_sec_per_person"] = live_rates
    df["live_est_wait_sec"] = live_waits
    df["queue_flow"] = flow_states

    rolling_vals = []
    times = df["timestamp_sec"].tolist()
    waits = df["live_est_wait_sec"].tolist()
    for i, t in enumerate(times):
        win_slice = [waits[j] for j in range(i + 1) if (t - times[j]) <= window_sec]
        rolling_vals.append(round(sum(win_slice) / max(1, len(win_slice)), 1))

    df["rolling_avg_wait_sec"] = rolling_vals
    return df


def extract_raw_detections(video_path: str, model: YOLO, conf: float):
    """Runs YOLO once per video/conf and caches frame detections."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    raw_records = []
    progress = st.progress(0.0, text="Detecting people across video frames...")

    results = model.predict(
        source=video_path,
        conf=conf,
        classes=[PERSON_CLASS_ID],
        stream=True,
        verbose=False,
    )

    for frame_idx, r in enumerate(results):
        person_boxes = [
            b for b in r.boxes if int(b.cls[0]) == PERSON_CLASS_ID and float(b.conf[0]) >= conf
        ]
        people_count = len(person_boxes)
        avg_conf = (
            round(sum(float(b.conf[0]) for b in person_boxes) / people_count, 3)
            if people_count > 0
            else 0.0
        )
        ts_sec = frame_idx / fps

        raw_records.append(
            {
                "frame": frame_idx,
                "timestamp_sec": round(ts_sec, 2),
                "timestamp": format_ts(ts_sec),
                "people_count": people_count,
                "congestion": congestion_level(people_count),
                "avg_conf": avg_conf,
            }
        )

        if total_frames > 0 and frame_idx % 5 == 0:
            progress.progress(
                min(1.0, (frame_idx + 1) / total_frames),
                text=f"Analyzing frame {frame_idx + 1}/{total_frames}...",
            )

    progress.empty()
    return raw_records, fps


def render_boxed_video_from_df(
    video_path: str,
    model: YOLO,
    conf: float,
    df: pd.DataFrame,
    queue_order: str,
    first_being_served: bool,
    fallback_pace: float,
) -> str:
    """Renders playable video with per-person queue # and estimated wait time on every bounding box."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    pace_by_frame = {int(r["frame"]): float(r["effective_sec_per_person"]) for _, r in df.iterrows()}

    raw_out = tempfile.NamedTemporaryFile(delete=False, suffix="_raw_boxed.mp4").name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_out, fourcc, fps, (width, height))

    progress = st.progress(0.0, text="Drawing per-person wait times onto video...")
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        pace = pace_by_frame.get(frame_idx, fallback_pace)
        results = model.predict(source=frame, conf=conf, classes=[PERSON_CLASS_ID], verbose=False)
        boxed_frame = draw_person_boxes(
            frame, results[0], conf, pace, queue_order, first_being_served
        )
        writer.write(boxed_frame)

        frame_idx += 1
        if total_frames > 0 and frame_idx % 5 == 0:
            progress.progress(
                min(1.0, frame_idx / total_frames),
                text=f"Rendering boxed frame {frame_idx}/{total_frames}...",
            )

    cap.release()
    writer.release()
    progress.progress(1.0, text="Finalizing playable video...")
    playable_path = transcode_to_h264_if_possible(raw_out)
    progress.empty()
    return playable_path


with st.sidebar:
    st.header("Queue & Wait-Time Settings")
    conf_threshold = st.slider("Person confidence threshold", 0.15, 0.90, 0.40, 0.05)

    wait_rate_mode = st.selectbox(
        "Service time calculation",
        options=["Hybrid (Blended)", "Queue Movement (Dynamic)", "Manual Fixed"],
        index=0,
    )
    fallback_service_sec = st.number_input(
        "Fallback / baseline sec per person", min_value=1.0, max_value=300.0, value=25.0, step=1.0
    )
    rolling_window_sec = st.slider(
        "Live movement window (sec)", min_value=5.0, max_value=60.0, value=15.0, step=5.0
    )

    st.divider()
    st.subheader("Per-Person Box Labels")
    queue_order = st.selectbox(
        "Queue order (front of line)",
        options=[
            "Right to Left (x2 desc)",
            "Left to Right (x1 asc)",
            "Bottom to Top (y2 desc)",
            "Top to Bottom (y1 asc)",
        ],
        index=0,
    )
    first_being_served = st.checkbox("Person #1 is already being served (0s wait)", value=False)

    play_boxed_video = st.toggle("Play boxed video (Boxes ON)", value=True)
    show_preview_boxes = st.toggle("Show boxes on frame snapshot", value=True)

model = load_yolo(MODEL_PATH)

uploaded_video = st.file_uploader("Upload a queue / counter / lobby video", type=["mp4", "avi", "mov", "mkv"])

if uploaded_video is not None:
    detection_sig = f"{uploaded_video.name}_{uploaded_video.size}_{conf_threshold}"

    if st.session_state.get("detection_sig") != detection_sig:
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_video.read())
            tmp_path = tmp.name

        raw_records, fps = extract_raw_detections(tmp_path, model, conf_threshold)

        st.session_state["detection_sig"] = detection_sig
        st.session_state["raw_video_path"] = tmp_path
        st.session_state["raw_records"] = raw_records
        st.session_state["fps"] = fps
        st.session_state["seek_sec"] = 0.0
        st.session_state["selected_frame"] = raw_records[0]["frame"] if raw_records else 0
        st.session_state.pop("boxed_video_sig", None)

    df = compute_dynamic_queue_metrics(
        st.session_state["raw_records"],
        fallback_service_sec=float(fallback_service_sec),
        rate_mode=wait_rate_mode,
        window_sec=float(rolling_window_sec),
        first_being_served=first_being_served,
    )

    boxed_sig = (
        f"{detection_sig}_{wait_rate_mode}_{fallback_service_sec}_"
        f"{rolling_window_sec}_{queue_order}_{first_being_served}"
    )
    if st.session_state.get("boxed_video_sig") != boxed_sig:
        st.session_state["boxed_video_path"] = render_boxed_video_from_df(
            st.session_state["raw_video_path"],
            model,
            conf_threshold,
            df,
            queue_order,
            first_being_served,
            float(fallback_service_sec),
        )
        st.session_state["boxed_video_sig"] = boxed_sig

    active_video = (
        st.session_state["boxed_video_path"]
        if play_boxed_video
        else st.session_state["raw_video_path"]
    )

    col_left, col_right = st.columns([2, 1])

    with col_left:
        filter_mode = st.selectbox(
            "Filter timeline",
            options=["All timestamps", "High / Crowded", "Moderate", "Low", "Empty", "People >= 3"],
        )
        min_people = st.slider(
            "Minimum people in frame",
            min_value=0,
            max_value=int(df["people_count"].max()) if not df.empty else 10,
            value=0,
        )

        lookup_query = st.text_input(
            "Lookup in video (timestamp, frame, people count, congestion, flow, or wait)",
            placeholder="Search e.g. 00:08, frame 205, 7 people, High, Clearing, >= 4, > 100s",
        ).strip()

        filtered = df.copy()

        if filter_mode in {"High / Crowded", "Moderate", "Low", "Empty"}:
            filtered = filtered[filtered["congestion"] == filter_mode]
        elif filter_mode == "People >= 3":
            filtered = filtered[filtered["people_count"] >= 3]

        if min_people > 0:
            filtered = filtered[filtered["people_count"] >= min_people]

        if lookup_query and not filtered.empty:
            q = lookup_query.lower().strip()
            q_num_only = re.sub(r"\b(frame|people|person|sec|seconds?|s)\b", "", q).strip()

            op_match = re.match(r"^(>=|<=|>|<|==|=)\s*(\d+(?:\.\d+)?)$", q_num_only)
            if op_match:
                op, val = op_match.group(1), float(op_match.group(2))
                ops = {
                    ">": lambda a, b: a > b,
                    "<": lambda a, b: a < b,
                    ">=": lambda a, b: a >= b,
                    "<=": lambda a, b: a <= b,
                    "==": lambda a, b: a == b,
                    "=": lambda a, b: a == b,
                }
                cmp_fn = ops[op]
                filtered = filtered[
                    filtered.apply(
                        lambda r: (
                            cmp_fn(float(r["people_count"]), val)
                            or cmp_fn(float(r["live_est_wait_sec"]), val)
                            or cmp_fn(float(r["timestamp_sec"]), val)
                            or cmp_fn(float(r["frame"]), val)
                        ),
                        axis=1,
                    )
                ]
            else:
                def _matches_row(r) -> bool:
                    haystack = " ".join([
                        str(r["frame"]),
                        f"frame {r['frame']}",
                        str(r["timestamp"]),
                        str(r["timestamp_sec"]),
                        f"{r['timestamp_sec']}s",
                        str(r["people_count"]),
                        f"{r['people_count']} people",
                        f"{r['people_count']} person",
                        str(r["congestion"]),
                        str(r["queue_flow"]),
                        str(r["live_est_wait_sec"]),
                        f"{r['live_est_wait_sec']}s",
                        str(r["rolling_avg_wait_sec"]),
                    ]).lower()
                    return q in haystack or (bool(q_num_only) and q_num_only in haystack)

                filtered = filtered[filtered.apply(_matches_row, axis=1)]

        if lookup_query and not filtered.empty:
            st.session_state["seek_sec"] = float(filtered.iloc[0]["timestamp_sec"])
            st.session_state["selected_frame"] = int(filtered.iloc[0]["frame"])

        player_slot = st.empty()
        with player_slot:
            st.video(active_video, start_time=int(st.session_state.get("seek_sec", 0.0)))

        if not filtered.empty:
            st.subheader(f"Matching Timestamps ({len(filtered)} frames)")

            jump_times = filtered["timestamp_sec"].astype(int).unique()[:20]
            btn_cols = st.columns(5)
            for idx, ts in enumerate(jump_times):
                with btn_cols[idx % 5]:
                    if st.button(f"▶ {format_ts(float(ts))}", key=f"q_jump_{ts}_{idx}"):
                        st.session_state["seek_sec"] = float(ts)
                        matching_frames = filtered[filtered["timestamp_sec"].astype(int) == int(ts)]["frame"].tolist()
                        if matching_frames:
                            st.session_state["selected_frame"] = int(matching_frames[0])
                        with player_slot:
                            st.video(active_video, start_time=int(ts))

            frame_options = filtered["frame"].tolist()[:100]
            row_lookup = {int(r["frame"]): r for _, r in filtered.iterrows()}

            current_frame = int(st.session_state.get("selected_frame", frame_options[0]))
            if current_frame not in frame_options:
                current_frame = int(frame_options[0])

            chosen_frame = st.selectbox(
                "Inspect snapshot frame",
                options=frame_options,
                index=frame_options.index(current_frame),
                format_func=lambda f: (
                    f"{row_lookup[f]['timestamp']} (frame {f}) — "
                    f"{row_lookup[f]['people_count']} people [{row_lookup[f]['queue_flow']}, "
                    f"live wait ~{row_lookup[f]['live_est_wait_sec']}s @ {row_lookup[f]['effective_sec_per_person']}s/p]"
                ),
            )
            st.session_state["selected_frame"] = int(chosen_frame)

            snap_row = row_lookup[int(chosen_frame)]
            s1, s2, s3 = st.columns(3)
            s1.metric("Live Est. Wait at Frame", f"{snap_row['live_est_wait_sec']}s")
            s2.metric("Rolling Avg Wait", f"{snap_row['rolling_avg_wait_sec']}s")
            s3.metric("Pace Used", f"{snap_row['effective_sec_per_person']}s / person")

            preview_img = get_frame_preview(
                st.session_state["raw_video_path"],
                int(chosen_frame),
                model,
                conf_threshold,
                show_preview_boxes,
                float(snap_row["effective_sec_per_person"]),
                queue_order,
                first_being_served,
            )
            if preview_img is not None:
                st.image(
                    preview_img,
                    caption=f"Frame {chosen_frame} ({format_ts(chosen_frame / st.session_state['fps'])}) — Boxes: {'ON' if show_preview_boxes else 'OFF'}",
                    use_container_width=True,
                )

            st.dataframe(filtered, use_container_width=True, hide_index=True)
        else:
            st.info("No frames match the current filter.")

    with col_right:
        st.subheader("Live Wait-Time & Queue Report")
        if not df.empty:
            peak_row = df.loc[df["live_est_wait_sec"].idxmax()]
            avg_count = round(float(df["people_count"].mean()), 2)
            max_count = int(df["people_count"].max())
            avg_live_wait = round(float(df["live_est_wait_sec"].mean()), 1)
            peak_live_wait = round(float(df["live_est_wait_sec"].max()), 1)
            avg_pace = round(float(df["effective_sec_per_person"].mean()), 1)

            m1, m2 = st.columns(2)
            m1.metric("Avg People in Queue", avg_count)
            m2.metric("Peak People Count", max_count)
            m3, m4 = st.columns(2)
            m3.metric("Avg Live Wait", f"{avg_live_wait}s")
            m4.metric("Peak Live Wait", f"{peak_live_wait}s")
            st.metric("Avg Service Pace", f"{avg_pace}s / person")

            st.caption(
                f"Peak live wait around **{peak_row['timestamp']}** "
                f"({int(peak_row['people_count'])} people, ~{peak_row['live_est_wait_sec']}s)."
            )

            st.line_chart(
                df.set_index("timestamp")[["people_count", "live_est_wait_sec", "rolling_avg_wait_sec"]]
            )

            congestion_breakdown = (
                df.groupby("congestion")
                .agg(
                    frames=("frame", "count"),
                    avg_people=("people_count", "mean"),
                    avg_live_wait_sec=("live_est_wait_sec", "mean"),
                )
                .reset_index()
            )
            congestion_breakdown["avg_people"] = congestion_breakdown["avg_people"].round(2)
            congestion_breakdown["avg_live_wait_sec"] = congestion_breakdown["avg_live_wait_sec"].round(1)
            st.dataframe(congestion_breakdown, use_container_width=True, hide_index=True)

            report_payload = {
                "video_name": uploaded_video.name,
                "model": MODEL_PATH,
                "fps": round(st.session_state["fps"], 2),
                "confidence_threshold": conf_threshold,
                "wait_rate_mode": wait_rate_mode,
                "fallback_service_sec_per_person": float(fallback_service_sec),
                "rolling_window_sec": float(rolling_window_sec),
                "queue_order": queue_order,
                "first_being_served": bool(first_being_served),
                "summary": {
                    "frames_analyzed": int(len(df)),
                    "avg_people_count": avg_count,
                    "peak_people_count": max_count,
                    "peak_timestamp": peak_row["timestamp"],
                    "avg_live_wait_sec": avg_live_wait,
                    "peak_live_wait_sec": peak_live_wait,
                    "avg_effective_sec_per_person": avg_pace,
                },
                "congestion_breakdown": congestion_breakdown.to_dict(orient="records"),
                "timeline": df.to_dict(orient="records"),
            }

            st.download_button(
                "Download Report (JSON)",
                data=json.dumps(report_payload, indent=2),
                file_name="queue_live_wait_report.json",
                mime="application/json",
            )

            st.download_button(
                "Download Timeline (CSV)",
                data=df.to_csv(index=False),
                file_name="queue_live_wait_timeline.csv",
                mime="text/csv",
            )