from ultralytics import YOLO
import cv2
import easyocr

# Load pre-trained YOLOv8 plate model
model = YOLO("best.pt")  # replace with actual free model path

# Read input image
img = cv2.imread("3.jpg")

# Detect plates
results = model(img)

# Initialize EasyOCR
reader = easyocr.Reader(['en'])

# Loop over detected plates
for r in results[0].boxes:
    x1, y1, x2, y2 = map(int, r.xyxy[0])
    plate_img = img[y1:y2, x1:x2]  # crop plate

    # OCR
    text = reader.readtext(plate_img, detail=0)
    print("Detected Plate:", text)

    # Draw box on original image
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,600,0), 2)
    cv2.putText(img, text[0] if text else "", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

# Show image
cv2.imshow("Plate Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
