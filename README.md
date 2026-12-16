# License Plate Recognition with YOLO

A three-stage computer vision pipeline that finds vehicles in an image, locates their license plates and reads the plate characters, built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and OpenCV. Lightweight TensorFlow Lite exports of the models are included for edge deployment on a Raspberry Pi.

<!-- Add a result image here, for example:
![Example output](docs/example_output.png)
-->

## How it works

```
Input image
   │
   ▼
1. Vehicle detection      YOLOv5nu (pretrained)        → crop the vehicle
   │
   ▼
2. Plate detection        custom YOLO model            → crop the plate
   │
   ▼
3. Character detection    custom YOLOv8 model          → detect each character
   │
   ▼
Characters sorted left to right → plate text drawn on the image
```

1. **Vehicle detection.** A pretrained YOLOv5nu model finds the vehicle, so the plate search runs on a smaller crop instead of the whole frame.
2. **Plate detection.** A custom-trained YOLO model locates the license plate inside the vehicle crop. If no vehicle is found (for example, a close-up photo of a plate), the plate detector runs on the full image instead.
3. **Character recognition.** A custom YOLOv8 model detects each character on the plate as a separate object. The detections are sorted by their x-coordinate to rebuild the plate string, and a result is accepted only when more than five characters are found.

The recognised text and a bounding box are drawn on the image, which is shown on screen and saved to `outputs/`.

## Models

| File | Purpose |
| --- | --- |
| `models/yolov5nu.pt` | Vehicle detection (pretrained) |
| `models/plate_detect.pt` | License plate detection (custom-trained) |
| `models/yolo8_number_detection_30.pt` | Character detection (custom-trained) |
| `models/*_float32.tflite` | TensorFlow Lite exports of the models above, for edge devices |

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/zahramsve/license-plate-recognition-yolo.git
cd license-plate-recognition-yolo
pip install -r requirements.txt
```

Put your images in a folder named `test_image`, create an `outputs` folder, then run:

```bash
mkdir -p test_image outputs
python main.py
```

The script processes up to 10 images from `test_image/`, prints each recognised plate, shows the annotated image (press any key for the next one) and saves it to `outputs/`.

## Running on a Raspberry Pi

The `.tflite` files are float32 exports of the same models, for running inference on a Raspberry Pi. Ultralytics can load them directly, so you only need to change the model paths in `main.py`:

```python
car_detector = YOLO("models/yolov5nu_float32.tflite")
plate_detector = YOLO("models/plate_detect_float32.tflite")
number_detector = YOLO("models/yolo8_number_detection_30_float32.tflite")
```

<!-- Add your results here if you have them, for example accuracy on a test set
     and inference time per image on a PC and on the Raspberry Pi. -->

## Tech stack

Python · Ultralytics YOLO (v5, v8) · PyTorch · OpenCV · TensorFlow Lite · Raspberry Pi

## Author
**Hamid Reza Afraz** — [GitHub](https://github.com/hamidrezaafraz)
**Zahra Sadat Moosavi** — [GitHub](https://github.com/zahramsve)
