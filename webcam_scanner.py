import cv2
from decoder import decode_codes
from product_lookup import get_product_info


def run_webcam_scanner(use_yolo=False, preprocess_enabled=True, yolo_model_path=None):
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return

    print("🎥 Press 'q' to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = decode_codes(frame)

        for det in detections:
            value = det["value"]
            x, y, w, h = det["bbox"]

            product = get_product_info(value)

            label = f"{product['name']} | ₹{product['price']}"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(
                frame,
                label,
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Barcode Scanner", frame)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()