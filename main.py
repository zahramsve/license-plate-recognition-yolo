import cv2
from ultralytics import YOLO
import torch
import os
from time import time

main_path = os.path.join("test_image")
pathes = os.listdir(main_path)[:10]
start = time()
for path in pathes:
    image_file = os.path.join(main_path, path)
    if os.path.getsize(image_file) == 0:
        continue
    img = cv2.imread(image_file)
    car_detector = YOLO("models/yolov5nu.pt")
    plate_detector = YOLO("models/plate_detect.pt")
    number_detector = YOLO("models/yolo8_number_detection_30.pt")

    cars_results = car_detector.predict(img, conf=0.3, verbose=False)
    cars_detected = cars_results[0].boxes.xyxy.numpy().astype("int32")

    if len(cars_detected) == 0:
        plate_results = plate_detector(img, conf=0.4, verbose=False)
        plates_detected = plate_results[0].boxes.xyxy.numpy().astype("int32")

        single_plate = plates_detected[0]

        plate = img[
            single_plate[1] : single_plate[3], single_plate[0] : single_plate[2]
        ]

        number_res = number_detector(plate, conf=0.3, verbose=False)

        if number_res[0].boxes.shape[0] > 5:
            data = torch.stack(sorted(number_res[0].boxes.data, key=lambda a: a[0]))
            classes = data[..., -1]

            tag = ""
            for i in classes:
                tag += number_detector.names[int(i.numpy())]
            print(tag)
            cv2.putText(
                img,
                tag,
                (single_plate[0], single_plate[1] - 10),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (0, 0, 255),
                2,
                cv2.LINE_8,
            )
            cv2.rectangle(
                img,
                (single_plate[0], single_plate[1]),
                (single_plate[2], single_plate[3]),
                (0, 0, 255),
                3,
            )

    # for single_car in cars_detected:
    else:
        single_car = cars_detected[0]
        car = img[single_car[1] : single_car[3], single_car[0] : single_car[2]]

        plate_results = plate_detector(car, conf=0.4, verbose=False)

        plates_detected = plate_results[0].boxes.xyxy.numpy().astype("int32")

        if len(plates_detected) == 0:
            continue
        single_plate = plates_detected[0]
        # for single_plate in plates_detected:

        plate = car[
            single_plate[1] : single_plate[3], single_plate[0] : single_plate[2]
        ]

        number_res = number_detector(plate, conf=0.6, verbose=False)

        if number_res[0].boxes.shape[0] > 5:
            data = torch.stack(sorted(number_res[0].boxes.data, key=lambda a: a[0]))
            classes = data[..., -1]

            tag = ""
            for i in classes:
                tag += number_detector.names[int(i.numpy())]
            # ann = plate_results[0].plot(custom_label=tag)
            # img[single_car[1]: single_car[3], single_car[0]: single_car[2]] = ann
            print(tag)
            cv2.putText(
                car,
                tag,
                (single_plate[0], single_plate[1] - 10),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (0, 0, 255),
                2,
                cv2.LINE_8,
            )
            cv2.rectangle(
                car,
                (single_plate[0], single_plate[1]),
                (single_plate[2], single_plate[3]),
                (0, 0, 255),
                3,
            )
            img[single_car[1] : single_car[3], single_car[0] : single_car[2]] = car

    cv2.imshow(path, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imwrite(f'outputs/{path.split(".")[0]}.png', img)
# print((time() - start) * 1000)
