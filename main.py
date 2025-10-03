
import argparse
import os
import time
import subprocess
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
VIDEO_DIR = Path("videos")
ALERT_THRESHOLD = 0.5  
RECORD_ON_DETECTION = True
TTS_ENABLED = True
DEBOUNCE_SECONDS = 4  
RECORD_MIN_SECONDS = 3 
RECORD_MAX_SECONDS = 60 


def speak(text: str):
	if not TTS_ENABLED:
		return
	try:
		subprocess.Popen(["espeak", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		return
	except Exception:
		print("[TTS espeak missing]", text)


def ensure_dir(path: Path):
	path.mkdir(parents=True, exist_ok=True)


def start_video_writer(path: Path, fps: float, frame_size):
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	writer = cv2.VideoWriter(str(path), fourcc, max(1.0, fps), frame_size)
	return writer


def main(args):
	ensure_dir(VIDEO_DIR)
	# Accept either an integer camera index or a file path for --source
	try:
		# if user passed an int-like string (e.g. "0") convert to int
		source = int(args.source)
	except Exception:
		source = args.source

	cap = cv2.VideoCapture(source)


	cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
	cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

	print("Loading YOLOv5n model (may download on first run)...")
	try:
		model = torch.hub.load("ultralytics/yolov5", "yolov5n", pretrained=True)
	except Exception as e:
		print("Model load failed:", e)
		cap.release()
		return

	model.conf = args.threshold

	last_spoken = {}
	recording = False
	writer = None
	record_start = None

	fps_est = cap.get(cv2.CAP_PROP_FPS) or 20.0

	window_name = "Percepta - dashcam"
	cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

	try:
		while True:
			t0 = time.time()
			ret, frame = cap.read()
			if not ret:
				print("Frame grab failed, exiting")
				break

			h, w = frame.shape[:2]

			results = model(frame)

			detections = results.xyxy[0].cpu().numpy() if hasattr(results, "xyxy") else np.array([])

			current_labels = set()
			for *box, conf, cls in detections:
				conf = float(conf)
				cls = int(cls)
				label = model.names[cls] if hasattr(model, "names") else str(cls)
				if conf < args.threshold:
					continue

				current_labels.add(label)

				x1, y1, x2, y2 = map(int, box)
				color = (0, 200, 0)
				cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
				caption = f"{label} {conf:.2f}"
				cv2.putText(frame, caption, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

				if label.lower() in args.important:
					now = time.time()
					last = last_spoken.get(label, 0)
					if now - last > DEBOUNCE_SECONDS:
						speak_text = f"{label} detected ahead"
						print("ALERT:", speak_text)
						speak(speak_text)
						last_spoken[label] = now

					if RECORD_ON_DETECTION and not recording and args.record:
						timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
						filename = VIDEO_DIR / f"percepta_{timestamp}.mp4"
						print(f"Starting record: {filename}")
						writer = start_video_writer(filename, fps_est, (w, h))
						recording = True
						record_start = now

			if recording and writer is not None:
				writer.write(frame)

				if (time.time() - record_start) > RECORD_MAX_SECONDS:
					print("Reached max recording length, stopping")
					recording = False
					writer.release()
					writer = None
				else:
					if len(current_labels.intersection(set(args.important))) == 0 and (time.time() - record_start) > RECORD_MIN_SECONDS:
						print("No important detections - finalizing clip")
						recording = False
						writer.release()
						writer = None

			 
			status = f"Recording={recording}  FPS~{1.0/max(1e-3, time.time()-t0):.1f}"
			cv2.putText(frame, status, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

			cv2.imshow(window_name, frame)

			key = cv2.waitKey(1) & 0xFF
			if key == ord("q") or key == 27:
				break

	finally:
		cap.release()
		if writer is not None:
			writer.release()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Percepta lightweight dashcam prototype")
	parser.add_argument("--source", default=0, help="camera source (int) or path to video file")
	parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD, help="confidence threshold")
	parser.add_argument("--record", action="store_true", help="enable recording on detection")
	parser.add_argument("--width", type=int, default=640, help="camera width")
	parser.add_argument("--height", type=int, default=480, help="camera height")
	parser.add_argument("--important", nargs="*", default=["person", "car", "truck", "bus", "motorbike"], help="important labels to alert/record for")
	args = parser.parse_args()

	args.record = args.record or RECORD_ON_DETECTION
	if args.threshold <= 0:
		args.threshold = ALERT_THRESHOLD if ALERT_THRESHOLD > 0 else 0.4

	main(args)