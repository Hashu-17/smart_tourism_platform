# Interview prep: footfall_AI

Benchmark numbers: MOT17-02/04/09, 205 true crossings, Apple M3 CPU (`docs/benchmark.csv`). Still to run: fine-tuned mAP (Colab) and Pi FPS.

## 30-second pitch

Shops, malls and transit sites count footfall by hand or with dedicated sensors. I built a camera counter that runs on a
Raspberry Pi: YOLOv8 finds people, a tracker follows them, and a directional line counter counts crossings.
The hard part isn't detection, it's that people hide behind each other and come back with a new id, which double
counts them. I measured that on MOT17, where ground-truth tracks give exact counts, and added appearance re-identification
to link lost people back. The same pipeline reads number plates for vehicles.

## The 8 points

1. **Problem.** Count people crossing an entrance, in each direction, in real time on cheap hardware, accurately
   enough to compare days and hours (conversion rate = buyers / visitors).
2. **Dataset.**
   - MOT17: 7 labelled sequences, 5,316 frames, 112k pedestrian boxes with persistent ids, including through occlusion.
   - Split by sequence so no test scene is seen in training:
     - train 05/10/11 (moving camera)
     - val 13
     - test 02/04/09 (static camera, like a real counter)
   - Plates: Vehicle Registration Plates (8.8k images, CC BY 4.0) for the detector, and 849 labelled plate crops for OCR.
   - Plus my own street videos for qualitative checks.
3. **EDA** (`footfall/eval/eda.py`, labels only).
   - 41% of boxes are under half visible.
   - 84–92% of people in the test sequences are hidden at some point.
   - 23% of boxes are shorter than 10% of the frame (57% in MOT17-02).
   - Crowd size is 10–45 people per frame.
   - Conclusions:
     - Occlusion causes identity breaks, so tracking and ReID matter, not just the detector.
     - The benchmark then showed missed people matter just as much: recall is 0.45 at best.
     - Small people make input size matter: 320 px finds 30% fewer people per frame than 640.
4. **Feature engineering.** In CV the CNN learns its features; my engineering is around it, and each piece is measured:
   - **Input size and frame skip:** speed vs small people and identity breaks.
   - **Foot point as the counting anchor:** feet are on the floor plane, so they cross a floor line cleanly; the box centre is affected by perspective.
   - **Dead band around the line** (10% of box height): jittering boxes don't flip back and forth.
   - **ReID embedding:** OSNet, 512-d, L2-normalised, cosine similarity.
     - It's a running average per person, updated only while they move and aren't overlapped, so the stored look isn't a blend of two people.
     - A **spatial gate** stops a link to someone too far away to have walked there.
   - **Plates:**
     - upscale and CLAHE contrast
     - a dynamic-programming layout fix that swaps O/0, B/8 and similar only where the plate format demands it
     - a sharpness score (Laplacian variance) feeding a weighted vote across reads
5. **Models.**
   - YOLOv8n/s: COCO-pretrained, then fine-tuned on MOT17.
   - SORT, which I implemented: Kalman filter + Hungarian.
   - ByteTrack.
   - OSNet-x0.25 trained on MSMT17 for ReID.
   - YOLOv8n fine-tuned for plates.
   - EasyOCR (CRAFT + CRNN).
6. **Why these.**
   - **YOLOv8n:** one-stage, so one pass per frame; at 3.2M parameters it's the only family that runs on a Pi in real time. NCNN gives ×1.5 more on the same detections.
   - **SORT:** under 1 ms per frame and fully explainable.
   - **ByteTrack:** keeps low-confidence boxes for half-hidden people.
   - **OSNet-x0.25:** a ReID-specific net at 0.2M params, about 1/100 of ResNet-50, which is the common ReID baseline but too heavy for a Pi.
   - **EasyOCR over Tesseract:** plates are short, skewed scene text; Tesseract is tuned for documents.
   - **Not two-stage detectors (Faster R-CNN):** too slow for edge.
   - **Not transformer trackers (MOTR):** GPU-only.
7. **Metrics.**
   - Detection: mAP@0.5 for person.
   - Tracking: MOTA, IDF1 and ID switches.
     - IDF1 matters most for counting.
     - Distractors (static people, reflections) are removed, like the official evaluation.
   - **Count error %** against ground-truth crossings: the business metric.
   - FPS per stage on Mac and Pi.
   - OCR: exact plate % and character error rate.
8. **Business impact.**
   - Hardware: a Pi + camera (a few thousand rupees) vs a commercial counter.
   - Count error 26% (yolov8s + ByteTrack + ReID) at 18 FPS on an M3 CPU; yolov8n is 29% at 33 FPS. Pi FPS still to measure.
   - Direction gives in/out and live occupancy: queue alerts and fire-code limits.
   - Hourly CSV for staffing.
   - Plates: parking entry/exit logs without a person at the gate.

## Key follow-ups

**Why this algorithm?** Show the measurements rather than argue:
- **Detector:** yolov8n → yolov8s cuts count error 34.6% → 29.8% (SORT) at half the FPS. Recall is 0.36 vs 0.41 with precision ~0.92, so the detector misses people rather than hallucinating them. Fine-tuned mAP: (Colab).
- **ReID:** with oracle detections, SORT and ByteTrack both leave ~21% count error, caused by identity breaks rather than detection. That's what ReID targets.
  - ReID result (yolov8s + ByteTrack, MSMT17, 0.7): ID switches 194 → 125, IDF1 0.487 → 0.529, count error 28.8% → 26.3%, ~5 ms/frame on M3.
  - MSMT17 weights beat ImageNet weights in every configuration: ReID needs identity training, not class training.
  - Honest caveat: count-error gaps between good configs are a few crossings out of 205; ID switches and IDF1 are the more reliable signal.

**Challenges.**
- **Double counting after occlusion**
  - The first ReID version used ImageNet OSNet weights and a 0.35 threshold. It matched people to *anyone* similar, including people still on screen.
  - The fix:
    - ReID-trained weights
    - only link to recently *lost* identities
    - a spatial gate
    - an ambiguity check (reject when the top two matches are close)
    - a threshold tuned on MOT17
  - On a dense Times Square clip, relinks fell from 156 to 21. Most of that came from the stricter threshold (0.6 → 0.8). The gate alone removed few, because close-up people are tall and can plausibly reach most of the frame.
- **Miscounting at the line.** Anchors landing exactly on the line were missed by a strict segment-intersection test; integer boxes made that common. A side-change test with a dead band fixed both misses and jitter.
- **Pi speed.** Fixed with:
  - NCNN export (my older script exported it but still loaded the `.pt`)
  - 320 px input
  - frame skip
  - a reader thread that drops stale frames
- **Pi camera hardware:**
  - The NoIR camera gives a colour cast.
  - The camera wasn't released between runs; fixed by closing it in `finally`.
- **OCR:** O/0 and B/8 confusions; partial reads while the car is far away. Preprocessing plus layout correction took exact-plate accuracy from 60.2% to 69.5% (CER 8.4% to 6.0%) on 849 crops. Voting across a vehicle's reads handles the far-away partial reads.

**How would you improve it?**
- **Detector:**
  - Fine-tune on CrowdHuman (heavy occlusion) and on night footage from the target camera.
  - INT8 quantisation for the Pi.
- **Tracking:**
  - Camera-motion compensation (BoT-SORT) for moving cameras.
  - Fine-tune OSNet on the store's own people with a few hours of footage.
- **Counting:** learn the line placement from the floor-plane homography; calibrate on 1 hour of hand counts per site.
- **Plates:**
  - Train the OCR on Indian plates; detect two-row plates explicitly.
  - Measure the per-vehicle vote against hand-labelled video.
- **Ops:** run per-site drift checks, comparing counts against door sensors weekly.

## CV questions to expect

- **IoU:** overlap / union. Used for NMS, matching tracks to detections, and the mAP threshold. Code: `geometry.iou_matrix`, vectorised with broadcasting.
- **NMS:** drop boxes overlapping a higher-scoring box above an IoU threshold. YOLOv8 still needs it; YOLOv10 is trained without it.
- **mAP@0.5 vs mAP@0.5:0.95:** a box counts at IoU ≥ 0.5, vs averaged over stricter thresholds that reward tight boxes.
- **One-stage vs two-stage:** YOLO predicts boxes and classes in one pass. Faster R-CNN proposes regions, then classifies them: more accurate on small objects, slower.
- **Kalman filter:**
  - Predicts each box's next position from constant velocity, then blends the prediction with the measurement, weighted by their uncertainties.
  - It bridges short occlusions (`test_sort_bridges_short_gaps_with_the_kalman_prediction`).
- **Hungarian algorithm:** optimal one-to-one assignment of detections to tracks on a cost matrix (1 − IoU). `scipy.optimize.linear_sum_assignment`.
- **ByteTrack:** second association round with low-score boxes, so a half-hidden person continues their track instead of being dropped.
- **ReID / metric learning:** the net is trained so that the same person in different images lands close in embedding space (cosine), and different people land far apart. It's trained on identities (MSMT17), not classes, so ImageNet weights are a poor fit.
- **Why is the backbone not ResNet?** YOLOv8 uses CSPDarknet with a PAN neck. ResNet-50 is the classic ReID baseline but 100× OSNet-x0.25's size; OSNet's multi-scale blocks were designed for ReID on small budgets.
- **Speeding up on edge:**
  - Smaller input, frame skip.
  - Export to NCNN/ONNX/TensorRT; FP16/INT8 quantisation.
  - Run detection in a thread, drop stale frames.
  - Only run OCR/ReID when needed (new track, not yet settled).

## Python and pandas in this repo

| Concept | Where |
|---|---|
| NumPy broadcasting | `geometry.iou_matrix` (N×M IoU without loops) |
| Linear algebra | `trackers/sort.py` (Kalman predict/update with matrices) |
| Dataclasses, default factories | `counting.LineCounter` |
| Generators | `video.py` |
| Threads + queue that drops old frames | `video._latest` |
| Dynamic programming with memoisation | `alpr/ocr.fit_format`, `alpr/eval_ocr.edit_distance` (Levenshtein, one rolling row) |
| pandas `groupby`, filters, `agg`, `read_csv` with column names | `eval/mot17.py`, `eval/eda.py`, `alpr/eval_ocr.py` |
| JSON → files (COCO → YOLO) | `alpr/plates.coco_to_yolo` |
| pytest fixtures with `tmp_path` | `tests/test_eval.py` |

## Where it came from

I rewrote it from my earlier scripts, with the same ideas but now measured:
- `simple_people_counter.py` (YOLOv8 + SORT + OSNet, motion-gated EMA gallery, directional zone)
- `optimizedfootfall.py` (threaded inference, frame skip, ROI)
- `simplecount_onpi.py` / `main5.py` (Pi camera, ROI drawing)
- `ANPR_to_firebase.py` (plate reads with a sharpness score)

The ANPR prototype was built on a public YOLOv8 plate-reading tutorial. This version is my own. The Pi pedestrian
script started from an open-source university project I extended.
