import cv2
import pickle
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity
import time
import RPi.GPIO as GPIO
from RPLCD.i2c import CharLCD
import threading
from queue import Queue

model_name = "Facenet"
embedding_path = "/home/notgarryy/Downloads/face_embeddings.pkl"
threshold = 0.8
camera_index = 0
RECOGNITION_CONFIDENCE_COUNT = 1

RELAY_PIN = 17
PIR_PIN = 27
BUZZER_PIN = 22

GPIO.setmode(GPIO.BCM)
GPIO.setup(RELAY_PIN, GPIO.OUT)
GPIO.setup(PIR_PIN, GPIO.IN)
GPIO.setup(BUZZER_PIN, GPIO.OUT)

GPIO.output(RELAY_PIN, GPIO.HIGH)
GPIO.output(BUZZER_PIN, GPIO.LOW)

lcd = CharLCD(
    i2c_expander='PCF8574',
    address=0x27,       
    port=1,
    cols=16,
    rows=2,
    charmap='A00',
    auto_linebreaks=True
)

lcd_queue = Queue()
lcd_lock = threading.Lock()
last_lcd_content = ["", ""]

def safe_lcd_update(line1, line2):
    retries = 3
    with lcd_lock:
        for attempt in range(retries):
            try:
                lcd.clear()
                lcd.write_string(line1)
                if line2:
                    lcd.crlf()
                    lcd.write_string(line2)
                return
            except OSError as e:
                print(f"Attempt {attempt+1} failed: {e}")
                time.sleep(0.2)
            except Exception as e:
                print(f"Error: {e}")
                break

def lcd_worker():
    global last_lcd_content
    while True:
        line1, line2 = lcd_queue.get()
        if [line1, line2] != last_lcd_content:
            safe_lcd_update(line1, line2)
            last_lcd_content = [line1, line2]
        lcd_queue.task_done()

threading.Thread(target=lcd_worker, daemon=True).start()

def show_lcd(line1, line2=""):
    lcd_queue.put((line1, line2))

print("Loading model and data...")
try:
    model = DeepFace.build_model(model_name)
except Exception as e:
    print(f"Failed to load DeepFace model: {e}")
    GPIO.cleanup()
    show_lcd("Model load error")
    time.sleep(3)
    exit()

try:
    with open(embedding_path, "rb") as f:
        known_faces = pickle.load(f)
    print(f"Number of registered faces: {len(known_faces)}")
except Exception as e:
    print(f"Failed to load face embeddings: {e}")
    GPIO.cleanup()
    show_lcd("Embedding error")
    time.sleep(3)
    exit()

cap = cv2.VideoCapture(camera_index)
time.sleep(2)  

if not cap.isOpened():
    print("Camera could not start.")
    GPIO.cleanup()
    show_lcd("Camera error")
    time.sleep(3)
    exit()

print("Waiting for PIR motion...")
show_lcd("No person", "detected")

def pir_motion_detected(pin, debounce_time=0.5):
    try:
        if GPIO.input(pin):
            time.sleep(debounce_time)
            return GPIO.input(pin)
        return False
    except Exception as e:
        print(f"PIR read error: {e}")
        return False

try:
    last_identity = ""
    recognition_count = 0
    unknown_timer_started = False
    unknown_start_time = 0

    while True:
        motion_detected = pir_motion_detected(PIR_PIN)

        if motion_detected:
            print("PIR detected movement.")
            show_lcd("Scanning...", "")

            recognition_count = 0
            last_identity = ""
            motion_start_time = time.time()

            while pir_motion_detected(PIR_PIN) or (time.time() - motion_start_time < 10):
                try:
                    ret, frame = cap.read()
                    if not ret:
                        print("Failed to read from camera.")
                        continue

                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    try:
                        embedding_obj = DeepFace.represent(
                            img_path=rgb_frame,
                            model_name=model_name,
                            enforce_detection=True
                        )[0]
                    except Exception as e:
                        print(f"Face embedding failed: {e}")
                        continue

                    embedding = embedding_obj["embedding"]
                    identity = "Unknown"
                    highest_similarity = 0

                    for data in known_faces:
                        sim = cosine_similarity([embedding], [data["embedding"]])[0][0]
                        if sim > highest_similarity and sim > threshold:
                            highest_similarity = sim
                            identity = data["label"]

                    if identity == last_identity and identity != "Unknown":
                        recognition_count += 1
                        print(f"{identity} recognized {recognition_count} times")
                    else:
                        recognition_count = 1
                        last_identity = identity
                        if identity == "Unknown":
                            unknown_start_time = time.time()
                            unknown_timer_started = True
                            show_lcd("Unknown", "face")
                        else:
                            GPIO.output(BUZZER_PIN, GPIO.LOW)

                    
                    if recognition_count == RECOGNITION_CONFIDENCE_COUNT and identity != "Unknown":
                        print(f"Granted: {identity} recognized. Opening relay.")
                        show_lcd("Access Granted", identity)
                        GPIO.output(RELAY_PIN, GPIO.LOW)
                        time.sleep(5)
                        GPIO.output(RELAY_PIN, GPIO.HIGH)
                        show_lcd("No person", "detected")
                        break

                    if identity == "Unknown" and unknown_timer_started:
                        print("Unknown person detected. Buzzer ON.")
                        show_lcd("Unknown", "detected!")
                        GPIO.output(BUZZER_PIN, GPIO.HIGH)
                        time.sleep(2)
                        GPIO.output(BUZZER_PIN, GPIO.LOW)
                        unknown_timer_started = False

                    print(f"Recognized: {identity} (similarity: {highest_similarity:.2f})")
                    time.sleep(0.5)

                except Exception as e:
                    print(f"Frame processing error: {e}")
                    time.sleep(1)
                    continue

        else:
            if last_lcd_content != ["No person", "detected"]:
                show_lcd("No person", "detected")

        time.sleep(0.2)

except KeyboardInterrupt:
    print("\nProgram interrupted by user.")

finally:
    cap.release()
    GPIO.output(RELAY_PIN, GPIO.HIGH)
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO.cleanup()
    with lcd_lock:
        lcd.clear()


