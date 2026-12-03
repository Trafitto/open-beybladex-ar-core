"""
Main loop: webcam capture, tracking, physics, debug overlay.
Exit with 'q'.
Use -v/--video <path> to use a video file instead of the webcam.
Use -s/--save to write the overlay output to output/videos/.
Use -d/--debug to show tuning info overlay.
Use -e/--effect to enable trail SFX under each bey.
Use -w/--web to broadcast tracking data via WebSocket for open_beybladex_ar_web SFX projection.
Use -c/--config to manually configure the arena (red zone + rail mask).
Use -l/--low-light to apply a low-light preset (higher exposure/gain, relaxed thresholds).
Use -p/--play to enable play mode with Italian countdown before each tracking round.
Use -m/--mic to time collisions with the microphone (PS3 Eye mic array by default).
Use --set KEY=VALUE (repeatable) to override any config.py value for this run.
"""
import argparse
import ast
import os
import signal
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

cv2.setNumThreads(os.cpu_count() or 4)

import config
from arena import setup_arena_roi
from audio import AudioImpactListener
from video_stream import WebcamVideoStream, is_live_source
from overlay.debug import draw_debug_overlay_from_config
from roi import (
    load_rail_mask_points,
    load_red_zone,
    save_rail_mask_points,
    save_red_zone,
    select_rail_mask_points,
    select_red_zone,
)
from overlay.effects import (
    draw_impact_effect_from_config,
    draw_impact_label_from_config,
    draw_trail_effect_from_config,
    draw_wall_hit_from_config,
)
from overlay.overlay import draw_overlay_from_config
from physics import CollisionDetector, detect_wall_collisions
from preprocess import preprocess_frame_hsv_from_config
from tracker import BeyTracker
from utils import get_bey_label
from play_mode import PlayModeController, PlayState
from web import build_tracking_data, push_tracking_web, run_websocket_server


def _live_preview(cap, *, proc_w: int = 0, proc_h: int = 0) -> "np.ndarray | None":
    """Show a live camera feed until the user presses SPACE to freeze a frame.

    Returns the frozen (and optionally resized) frame, or None if the user
    pressed 'q' to abort.
    """
    win = "Live Preview - press SPACE to freeze, Q to abort"
    print("Live preview: press SPACE to freeze the frame for calibration, Q to abort")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        if proc_w > 0 and proc_h > 0:
            fh, fw = frame.shape[:2]
            if fw != proc_w or fh != proc_h:
                frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            cv2.destroyWindow(win)
            return frame
        if key == ord("q"):
            cv2.destroyWindow(win)
            return None


def _config_value(raw: str):
    """--set value: a Python literal if it parses (40, 6.5, True, (35, 95)), else a plain string."""
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _run_main_loop(
    cap,
    tracker: BeyTracker,
    collision_detector: CollisionDetector,
    *,
    args,
    is_live: bool,
    pocket_angle_rad: float | None = None,
) -> None:
    video_fps = cap.get(cv2.CAP_PROP_FPS) if not is_live else None
    # For video files: frame delay handled by cv2.waitKey(delay_ms)
    # For live sources: cv2.waitKey(1) (non-blocking, just poll for 'q')
    wait_ms = max(1, int(1000.0 / video_fps)) if video_fps else 1

    prev_time = time.time()
    out_writer = None
    out_path = None
    trail_history: dict[int, deque] = {}
    impact_effect_remaining = 0
    impact_center: tuple[float, float] = (0.0, 0.0)
    impact_force: float = 0.0
    wall_hit_remaining: dict[int, int] = {}
    frame_index = 0
    ws_setter = None
    ws_client_count = lambda: 0
    if args.web:
        ws_host = getattr(config, "WEB_WS_HOST", "127.0.0.1")
        ws_port = getattr(config, "WEB_WS_PORT", 8765)
        ws_setter, ws_client_count = run_websocket_server(ws_host, ws_port)
        time.sleep(0.3)

    play_enabled = args.play and args.web
    if args.play and not args.web:
        print("Warning: -p/--play requires -w/--web -- play mode disabled")
    play_ctrl = PlayModeController(enabled=play_enabled)

    audio = None
    if args.mic and not is_live:
        print("Warning: -m/--mic needs a live camera -- mic disabled")
    elif args.mic:
        audio = AudioImpactListener(
            config.AUDIO_DEVICE,
            rate=config.AUDIO_RATE,
            channels=config.AUDIO_CHANNELS,
            block_ms=config.AUDIO_BLOCK_MS,
            peak_factor=config.AUDIO_PEAK_FACTOR,
            min_level=config.AUDIO_MIN_LEVEL,
            debug=config.DEBUG_PRINT,
        )
        if not audio.start():
            audio = None

    proc_w = getattr(config, "PROCESS_WIDTH", 0)
    proc_h = getattr(config, "PROCESS_HEIGHT", 0)

    # Per-stage timing, averaged and printed every 60 frames under -d, to localize
    # where the capture->light pipeline spends its time. ponytail: dict accumulator.
    perf = {"cap": 0.0, "proc": 0.0, "push": 0.0, "dt": 0.0, "n": 0}

    # SIGTERM (launcher "Ferma") ends the loop like 'q', so the cleanup below still
    # finalizes a saved video and stops the mic.
    stop_requested = []
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.append(True))

    while True:
        _t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if proc_w > 0 and proc_h > 0:
            fh, fw = frame.shape[:2]
            if fw != proc_w or fh != proc_h:
                frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        raw_frame = frame.copy() if args.debug else None

        frame_index += 1
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt <= 0:
            dt = 1.0 / (video_fps or config.TARGET_FPS)

        _t_cap = time.perf_counter()
        processed = preprocess_frame_hsv_from_config(frame, config)
        if play_ctrl.is_tracking_enabled():
            tracker.update(processed, dt)
            states = tracker.get_states()
        else:
            states = []
        play_ctrl.update(len(states), ws_client_count() > 0)

        positions = [b.position for b in states]
        velocities = [b.velocity for b in states]
        collision_margin = max(getattr(config, "BEY_COLLISION_MARGIN_PX", 2), 1)
        blade_r = float(getattr(config, "BEY_BLADE_RADIUS_PX", 17))
        radii = [blade_r + collision_margin for _ in states]
        detected_radii = [b.radius for b in states]

        predicted_velocities = [
            getattr(b, "predicted_velocity", None) for b in states
        ]
        if audio is not None and audio.alive:
            collision_event = collision_detector.update_with_audio(
                positions,
                radii,
                velocities,
                frame_index,
                audio_peak=audio.peak_within(config.AUDIO_MATCH_WINDOW_MS / 1000.0),
            )
        else:
            collision_event = collision_detector.update(
                positions,
                radii,
                velocities,
                frame_index,
                predicted_velocities=predicted_velocities,
                detected_radii=detected_radii,
            )
        collision = collision_event is not None

        if collision and config.DEBUG_PRINT:
            print(
                f"IMPACT #{collision_detector.event_count} "
                f"force={collision_event.impact_force:.0f} "
                f"speed={collision_event.relative_speed:.0f} "
                f"closing={collision_event.closing_speed:.0f}"
            )

        if collision and collision_event is not None:
            impact_center = collision_event.position
            impact_force = collision_event.impact_force
            if args.effect:
                impact_effect_remaining = getattr(config, "IMPACT_FLASH_FRAMES", 8)

        rim_circle = tracker.get_rim_circle()
        wall_hits: list[int] = []
        if rim_circle is not None and len(positions) > 0:
            margin = getattr(config, "WALL_COLLISION_MARGIN", 5)
            wall_hits = detect_wall_collisions(positions, radii, rim_circle, margin)
            for idx in wall_hits:
                bid = states[idx].id
                if bid not in wall_hit_remaining or wall_hit_remaining[bid] <= 0:
                    wall_hit_remaining[bid] = getattr(config, "WALL_FLASH_FRAMES", 6)
                    if config.DEBUG_PRINT:
                        print(f"WALL HIT bey#{bid}")

        _t_proc = time.perf_counter()
        # Push tracking data to the web SFX client BEFORE drawing the local
        # overlay/effects: those cosmetics only matter for the operator's OpenCV
        # window, and drawing them first delayed the projected light by their
        # per-frame cost. ponytail: data send hoisted above the draw calls.
        if args.web and ws_setter:
            h, w = frame.shape[:2]
            sorted_states = sorted(states, key=lambda b: b.id)
            identities = [
                get_bey_label(b, i, getattr(config, "BEY_IDENTITIES", None))
                for i, b in enumerate(sorted_states)
            ]
            arena_center = tracker.get_arena_center_px()
            data = build_tracking_data(
                w, h, states, collision, impact_center, wall_hits,
                collision_detector.event_count,
                collision_event=collision_event,
                radius_scale=config.BEY_RADIUS_SCALE,
                blade_radius_px=blade_r,
                identities=identities,
                mm_per_pixel=tracker.mm_per_pixel,
                arena_center_px=arena_center,
                arena_radius_px=tracker.get_arena_radius_px(),
                wall_hit_tolerance_mm=getattr(config, "WALL_HIT_TOLERANCE_MM", 15.0),
                pocket_angle_rad=pocket_angle_rad,
            )
            if play_ctrl.state is not PlayState.DISABLED:
                data["playMode"] = play_ctrl.get_countdown_data()
            push_tracking_web(data, ws_setter)

        if args.debug:
            _t_push = time.perf_counter()
            perf["cap"] += _t_cap - _t0
            perf["proc"] += _t_proc - _t_cap
            perf["push"] += _t_push - _t_proc
            perf["dt"] += dt
            perf["n"] += 1
            if perf["n"] >= 60:
                n = perf["n"]
                fps = n / perf["dt"] if perf["dt"] > 0 else 0.0
                pipe_ms = 1000.0 * (perf["cap"] + perf["proc"] + perf["push"]) / n
                print(
                    f"[perf] {fps:5.1f} fps | capture {1000*perf['cap']/n:5.2f}  "
                    f"process {1000*perf['proc']/n:5.2f}  push {1000*perf['push']/n:5.2f} ms"
                    f" | capture->light {pipe_ms:5.2f} ms/frame"
                )
                perf = {"cap": 0.0, "proc": 0.0, "push": 0.0, "dt": 0.0, "n": 0}

        if args.effect:
            draw_trail_effect_from_config(frame, states, trail_history, config)
            if impact_effect_remaining > 0:
                draw_impact_effect_from_config(
                    frame, impact_center, impact_effect_remaining, impact_force, config
                )
                draw_impact_label_from_config(
                    frame, impact_center, impact_effect_remaining, impact_force, config
                )
                impact_effect_remaining -= 1
            if rim_circle is not None:
                for b in states:
                    if wall_hit_remaining.get(b.id, 0) > 0:
                        draw_wall_hit_from_config(
                            frame, b, rim_circle, wall_hit_remaining[b.id], config
                        )
                        wall_hit_remaining[b.id] -= 1

        if args.debug:
            draw_overlay_from_config(
                frame, states, collision,
                impact_center if collision else None,
                config,
            )
            draw_debug_overlay_from_config(
                frame, tracker, collision_detector, frame_index, config
            )

        if args.save and out_writer is None:
            if getattr(args, "output", None):
                out_path = args.output
                os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            else:
                out_dir = "output/videos"
                os.makedirs(out_dir, exist_ok=True)
                out_name = f"arena_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                out_path = os.path.join(out_dir, out_name)
            fps = video_fps or config.TARGET_FPS
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
            print("Saving to", out_path)
        if out_writer is not None:
            out_writer.write(frame)

        if args.debug and raw_frame is not None:
            thresh = int(getattr(config, "CONTOUR_THRESHOLD", 60))
            rail_mask = tracker.get_rail_mask()

            # Mirror the tracker's simplified detection channel
            dbg_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            blur_k = getattr(config, "GAUSSIAN_BLUR_KSIZE", (9, 9))
            blur_s = float(getattr(config, "GAUSSIAN_BLUR_SIGMA", 2.0))
            det_ch = cv2.GaussianBlur(cv2.bitwise_not(dbg_gray), blur_k, blur_s)

            if rail_mask is not None:
                det_ch[rail_mask > 0] = 0
                rim_erode = int(getattr(config, "CONTOUR_RIM_ERODE", 15))
                if rim_erode > 0:
                    ek = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (rim_erode * 2 + 1, rim_erode * 2 + 1))
                    eroded = cv2.dilate(rail_mask, ek, iterations=1)
                    det_ch[eroded > 0] = 0

            _, binary = cv2.threshold(det_ch, thresh, 255, cv2.THRESH_BINARY)

            def _label(img, text, y=18):
                cv2.putText(img, text, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
                cv2.putText(img, text, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

            heat_color = cv2.applyColorMap(det_ch, cv2.COLORMAP_JET)
            binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            det_view = np.vstack([heat_color, binary_bgr])
            fh, fw = frame.shape[:2]
            det_view = cv2.resize(det_view, (fw, fh),
                                  interpolation=cv2.INTER_AREA)
            # Show pipeline diagnostics
            raw_c = getattr(tracker, '_dbg_raw_circles', 0)
            rej_rim = getattr(tracker, '_dbg_rejected_rim', 0)
            rej_edge = getattr(tracker, '_dbg_rejected_edge', 0)
            rej_hue = getattr(tracker, '_dbg_rejected_hue', 0)
            rim_hue = getattr(tracker, '_rim_hue', -1)
            _label(det_view, f"INV-GRAY (top) + THRESHOLD>{thresh} (bottom)")
            _label(det_view,
                   f"contours={raw_c} rej:rim={rej_rim} edge={rej_edge} hue={rej_hue} rim_hue={rim_hue:.0f}",
                   y=36)
            _label(frame, "CAMERA + OVERLAY")
            combined = np.hstack([det_view, frame])
            cv2.imshow("Beyblade X Arena", combined)
        else:
            cv2.imshow("Beyblade X Arena", frame)

        if cv2.waitKey(wait_ms) & 0xFF == ord("q") or stop_requested:
            break

    total_collisions = collision_detector.event_count
    if total_collisions > 0:
        print(f"\nSession summary: {total_collisions} collision(s) detected")
        for i, evt in enumerate(collision_detector.events):
            print(
                f"  #{i+1} frame={evt.frame} "
                f"pos=({evt.position[0]:.0f},{evt.position[1]:.0f}) "
                f"rel_speed={evt.relative_speed:.0f} "
                f"force={evt.impact_force:.0f}"
            )
    else:
        print("\nSession summary: no collisions detected")

    if audio is not None:
        audio.stop()
    cap.release()
    if out_writer is not None:
        out_writer.release()
        print("Saved", out_path)
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Beyblade X Arena tracker")
    parser.add_argument("-v", "--video", metavar="PATH", help="Use video file instead of webcam")
    parser.add_argument("-s", "--save", action="store_true", help="Save video output to output/videos/")
    parser.add_argument("-o", "--output", metavar="PATH", help="Output video path (use with -s)")
    parser.add_argument("-d", "--debug", action="store_true", help="Show tracking overlay and tuning params")
    parser.add_argument("-e", "--effect", action="store_true", help="Enable trail SFX under each bey")
    parser.add_argument("-w", "--web", action="store_true", help="Broadcast tracking data via WebSocket")
    parser.add_argument("-a", "--arena", action="store_true", help="Manually select the arena ROI on the first frame")
    parser.add_argument(
        "-c", "--config",
        action="store_true",
        help="Manually configure arena: select red zone (center + edge) then rail mask polygon (8-12 pts along rail)"
    )
    parser.add_argument(
        "-l", "--low-light",
        action="store_true",
        help="Apply low-light preset: higher exposure/gain, aggressive CLAHE, relaxed thresholds"
    )
    parser.add_argument(
        "-p", "--play",
        action="store_true",
        help="Enable play mode: Italian countdown before each tracking round (requires -w)"
    )
    parser.add_argument(
        "-m", "--mic",
        action="store_true",
        help="Time collisions with the microphone (AUDIO_* in config.py); falls back to CV-only if unavailable"
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config.py value for this run, e.g. --set PS3EYE_GAIN=40 (repeatable)"
    )
    args = parser.parse_args()

    if args.low_light:
        overrides = {
            "PS3EYE_EXPOSURE": 120,
            "PS3EYE_GAIN": 50,
            "PS3EYE_BRIGHTNESS": 180,
            "HSV_CLAHE_CLIP": 3.5,
            "CONTOUR_THRESHOLD": 40,
            "ADAPTIVE_THRESH_ENABLED": True,
            "COLOR_SAT_MIN": 10,
            "COLOR_VAL_MIN": 10,
        }
        for key, val in overrides.items():
            setattr(config, key, val)
        print("Low-light preset applied:", ", ".join(f"{k}={v}" for k, v in overrides.items()))

    for item in args.set:
        key, sep, raw = item.partition("=")
        if not sep or not hasattr(config, key):
            parser.error(f"--set {item}: expected KEY=VALUE with KEY defined in config.py")
        setattr(config, key, _config_value(raw))
    if args.set:
        print("Config overrides:", ", ".join(args.set))

    proc_w = getattr(config, "PROCESS_WIDTH", 0)
    proc_h = getattr(config, "PROCESS_HEIGHT", 0)

    source = args.video if args.video else config.CAMERA_INDEX
    is_live = is_live_source(source)

    if is_live:
        try:
            cap = WebcamVideoStream(
                source,
                target_fps=config.TARGET_FPS,
                width=proc_w,
                height=proc_h,
            ).start()
        except RuntimeError as exc:
            print(exc)
            return
        print(f"Live source: {source} (threaded capture)")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("Cannot open video:", source)
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or config.TARGET_FPS
        print(f"Video file: {source} (frame-paced at {fps:.1f} fps)")

    tracker = BeyTracker()
    collision_detector = CollisionDetector()

    needs_calibration = args.config

    if is_live and needs_calibration:
        first_frame = _live_preview(cap, proc_w=proc_w, proc_h=proc_h)
        if first_frame is None:
            print("Live preview aborted")
            cap.release()
            return
    else:
        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            print("Cannot read first frame")
            cap.release()
            return
        if proc_w > 0 and proc_h > 0:
            fh, fw = first_frame.shape[:2]
            if fw != proc_w or fh != proc_h:
                first_frame = cv2.resize(first_frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

    first_frame = preprocess_frame_hsv_from_config(first_frame, config)
    setup_arena_roi(tracker, first_frame, manual=args.arena)

    red_zone_file = getattr(config, "RED_ZONE_POINTS_FILE", "output/red_zone.json")
    if args.config:
        red_zone = select_red_zone(first_frame)
        if red_zone:
            cx, cy, r = red_zone
            save_red_zone(red_zone_file, cx, cy, r, frame_shape=first_frame.shape)
            tracker.set_arena_roi_high_only(cx, cy, r)
            print(f"Red zone saved: center=({cx},{cy}) r={r}")
        else:
            print("Red zone selection cancelled")
    else:
        red_zone = load_red_zone(red_zone_file, frame_shape=first_frame.shape)
        if red_zone:
            cx, cy, r = red_zone
            tracker.set_arena_roi_high_only(cx, cy, r)
            print(f"Red zone loaded: center=({cx},{cy}) r={r}")

    points_file = getattr(config, "RAIL_MASK_POINTS_FILE", "output/rail_mask_points.json")
    if args.config:
        points = select_rail_mask_points(first_frame)
        if points:
            save_rail_mask_points(points_file, points, frame_shape=first_frame.shape)
            mask_path = getattr(config, "RAIL_MASK_SAVE_PATH", "") or "output/rail_mask.png"
            if tracker.set_rail_mask_from_polygon(first_frame.shape, points, save_path=mask_path):
                print("Rail mask set from polygon (tracking area = inside)")
        else:
            print("Rail mask selection cancelled or too few points")
    else:
        points = load_rail_mask_points(points_file, frame_shape=first_frame.shape)
        if points:
            tracker.set_rail_mask_from_polygon(first_frame.shape, points)
            print("Rail mask loaded from", points_file)
        elif getattr(config, "RAIL_MASK_ENABLED", False):
            if tracker.build_rail_mask(first_frame):
                print("Rail mask built from first frame (green rail region masked)")
            else:
                print("Rail mask build failed; run with -c to define polygon")

    pocket_angle = tracker.detect_pocket_angle()

    if not is_live:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    _run_main_loop(cap, tracker, collision_detector, args=args, is_live=is_live, pocket_angle_rad=pocket_angle)


if __name__ == "__main__":
    main()
