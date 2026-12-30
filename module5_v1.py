import os
import json
import time
import threading
import sys
import tkinter as tk
from tkinter import messagebox, filedialog
from collections import deque, Counter

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3
from PIL import Image, ImageTk, ImageFont, ImageDraw

# =====================================================
# SETTINGS — NEON PURPLE THEME
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "alphabet_landmark_model_v2.keras")
CLASS_PATH = os.path.join(BASE_DIR, "models", "alphabet_landmark_classes_v2.json")

# Load the project's existing 10-language mappings.
TRANSLATION_DIR = os.path.join(BASE_DIR, "multilingual_translation")
if TRANSLATION_DIR not in sys.path:
    sys.path.insert(0, TRANSLATION_DIR)

try:
    from language_mapping import translations
except ImportError as error:
    raise ImportError(
        "Could not load multilingual_translation/language_mapping.py. "
        "Keep the multilingual_translation folder beside this script."
    ) from error

LANGUAGES = [
    "English", "Telugu", "Hindi", "Kannada", "Tamil",
    "Malayalam", "Bengali", "Marathi", "Gujarati", "Punjabi"
]

BG = "#0B0B16"
PANEL = "#17172A"
PANEL_DARK = "#101020"
ACCENT = "#A855F7"
ACCENT_HOVER = "#9333EA"
CYAN = "#22D3EE"
WHITE = "#F8FAFC"
MUTED = "#A1A1B5"
GREEN = "#4ADE80"
RED = "#FB7185"
BORDER = "#343451"

FONT_KEYWORDS = {
    "English": ["NotoSans", "Arial", "Nirmala"],
    "Telugu": ["NotoSansTelugu"],
    "Hindi": ["NotoSansDevanagari"],
    "Kannada": ["NotoSansKannada"],
    "Tamil": ["NotoSansTamil"],
    "Malayalam": ["NotoSansMalayalam"],
    "Bengali": ["NotoSansBengali"],
    "Marathi": ["NotoSansDevanagari"],
    "Gujarati": ["NotoSansGujarati"],
    "Punjabi": ["NotoSansGurmukhi"],
}

def find_language_font(language, size=30):
    folders = [
        os.path.join(BASE_DIR, "fonts"),
        r"C:\\Windows\\Fonts",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
    ]
    keywords = FONT_KEYWORDS.get(language, ["NotoSans"])
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for root_dir, _, filenames in os.walk(folder):
            for filename in filenames:
                lower = filename.lower()
                if lower.endswith((".ttf", ".otf")) and any(k.lower() in lower for k in keywords):
                    try:
                        return ImageFont.truetype(os.path.join(root_dir, filename), size)
                    except OSError:
                        pass
    return ImageFont.load_default()

CONFIDENCE_THRESHOLD = 0.85
STABLE_FRAMES_REQUIRED = 5
RELEASE_SECONDS = 0.6

# =====================================================
# LOAD MODEL
# =====================================================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}\n\n"
        "Check that the models folder is beside this script."
    )
if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError(f"Class file not found:\n{CLASS_PATH}")

print("Loading alphabet model...")
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_PATH, "r", encoding="utf-8") as file:
    classes = json.load(file)
print("Alphabet model loaded successfully!")

# Support either a list of labels or a label-to-index dictionary.
if isinstance(classes, dict):
    classes = [key for key, value in sorted(classes.items(), key=lambda item: item[1])]

# =====================================================
# MEDIAPIPE
# =====================================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

prediction_history = deque(maxlen=7)
detected_letter = "UNKNOWN"
detected_confidence = 0.0
hand_count = 0

# =====================================================
# TEXT TO SPEECH
# =====================================================
speech_engine = pyttsx3.init()
speech_engine.setProperty("rate", 150)
speech_engine.setProperty("volume", 1.0)
speech_lock = threading.Lock()

def speak_async(sentence):
    def worker():
        try:
            with speech_lock:
                speech_engine.say(sentence)
                speech_engine.runAndWait()
            if root.winfo_exists():
                root.after(0, lambda: status.config(text="Speech completed", fg=GREEN))
        except Exception as error:
            print("Speech error:", error)
    threading.Thread(target=worker, daemon=True).start()

# =====================================================
# LANDMARK NORMALIZATION
# =====================================================
def normalize_landmarks(hand_list):
    points = []
    for hand in hand_list:
        for landmark in hand.landmark:
            points.append([landmark.x, landmark.y, landmark.z])

    points = np.asarray(points, dtype=np.float32)
    min_x, max_x = points[:, 0].min(), points[:, 0].max()
    min_y, max_y = points[:, 1].min(), points[:, 1].max()
    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)
    scale = max(width, height, 1e-6)

    points[:, 0] = (points[:, 0] - min_x) / width
    points[:, 1] = (points[:, 1] - min_y) / height
    points[:, 2] = points[:, 2] / scale
    return points.flatten()

def predict_letter(hand_list):
    count = len(hand_list)
    if count == 0:
        return "UNKNOWN", 0.0, 0

    if count == 1:
        features = normalize_landmarks(hand_list)
        features = np.concatenate([features, np.zeros(63, dtype=np.float32)])
    else:
        ordered_hands = sorted(hand_list, key=lambda hand: hand.landmark[0].x)
        features = normalize_landmarks(ordered_hands)

    if len(features) != 126:
        return "UNKNOWN", 0.0, count

    probabilities = model.predict(features.reshape(1, 126), verbose=0)[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    letter = str(classes[index])

    if confidence < CONFIDENCE_THRESHOLD:
        return "UNKNOWN", confidence, count
    return letter, confidence, count

def get_stable_prediction():
    if not prediction_history:
        return "UNKNOWN"
    letter, count = Counter(prediction_history).most_common(1)[0]
    return letter if count >= STABLE_FRAMES_REQUIRED else "UNKNOWN"

# =====================================================
# WORD BUILDER AND APP STATE
# =====================================================
text = ""
camera = None
camera_running = False
camera_after_id = None
camera_image = None
letter_locked = False
release_started = None
detection_paused = False
selected_language = "English"

def update_text():
    text_display.config(state="normal")
    text_display.delete("1.0", tk.END)
    text_display.insert("1.0", text)
    text_display.config(state="disabled")

def append_letter(letter, automatic=False):
    global text
    if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        return
    text += letter
    update_text()
    status.config(
        text=f"Automatically added: {letter}" if automatic else f"Added letter: {letter}",
        fg=GREEN
    )

def add_manual_letter(event=None):
    letter = letter_entry.get().strip().upper()
    if len(letter) == 1 and letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        append_letter(letter)
        letter_entry.delete(0, tk.END)
    else:
        status.config(text="Enter exactly one letter from A to Z.", fg=RED)
    letter_entry.focus_set()

def add_detected_letter():
    if detected_letter == "UNKNOWN":
        status.config(text="No stable, confident letter detected.", fg=RED)
        return
    append_letter(detected_letter)

def add_space():
    global text
    if text and not text.endswith(" "):
        text += " "
        update_text()
        status.config(text="Space added", fg=CYAN)

def delete_last():
    global text
    if text:
        text = text[:-1]
        update_text()
        status.config(text="Last character deleted", fg=CYAN)
    else:
        status.config(text="There is nothing to undo.", fg=MUTED)

def undo_last():
    delete_last()

def clear_text():
    global text
    text = ""
    update_text()
    status.config(text="Text cleared", fg=CYAN)

def reset_session():
    global text, letter_locked, release_started
    text = ""
    letter_locked = False
    release_started = None
    prediction_history.clear()
    update_text()
    status.config(text="New session ready.", fg=CYAN)

def copy_text():
    if not text:
        status.config(text="No text to copy yet.", fg=RED)
        return
    root.clipboard_clear()
    root.clipboard_append(text)
    root.update()
    status.config(text="Text copied to clipboard!", fg=GREEN)

def save_text():
    if not text.strip():
        messagebox.showinfo("Save Text", "Build a word or sentence first.")
        return
    path = filedialog.asksaveasfilename(
        title="Save SignSpeak text",
        defaultextension=".txt",
        filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
    )
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
        status.config(text=f"Text saved: {os.path.basename(path)}", fg=GREEN)
    except OSError as error:
        messagebox.showerror("Save Error", f"Could not save the text:\n{error}")

def speak_text():
    sentence = text.strip()
    if not sentence:
        messagebox.showinfo("Speech", "Build a word or sentence first.")
        return
    status.config(text="Speaking...", fg=CYAN)
    speak_async(sentence)

# =====================================================
# AUTOMATIC CAPTURE
# =====================================================
def handle_auto_capture(raw_letter, confidence):
    global letter_locked, release_started

    if not auto_capture_var.get() or detection_paused:
        return

    valid_prediction = raw_letter != "UNKNOWN" and confidence >= CONFIDENCE_THRESHOLD
    if valid_prediction:
        release_started = None
        if not letter_locked:
            stable = get_stable_prediction()
            if stable != "UNKNOWN" and stable == raw_letter:
                append_letter(stable, automatic=True)
                letter_locked = True
    else:
        if release_started is None:
            release_started = time.monotonic()
        elif time.monotonic() - release_started >= RELEASE_SECONDS:
            letter_locked = False
            release_started = None

# =====================================================
# MULTILINGUAL DISPLAY
# =====================================================
def translated_letter(letter):
    if letter == "UNKNOWN":
        return "—"
    language_map = translations.get(selected_language, {})
    return str(language_map.get(letter, letter if selected_language == "English" else "—"))

def update_language(*args):
    global selected_language
    selected_language = language_var.get()
    language_name_label.config(text=f"Display language: {selected_language}")
    refresh_translation_display()
    status.config(text=f"Language changed to {selected_language}.", fg=CYAN)

def refresh_translation_display():
    translated = translated_letter(detected_letter)
    language_value_label.config(text=translated)
    translated_name_label.config(text=f"{selected_language} character")

# =====================================================
# CAMERA
# =====================================================
def start_camera():
    global camera, camera_running, letter_locked, release_started
    if camera_running:
        return

    if os.name == "nt":
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        camera = None
        messagebox.showerror(
            "Camera Error",
            "Could not open webcam. Close other apps using it and try again."
        )
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera_running = True
    letter_locked = False
    release_started = None
    prediction_history.clear()
    camera_button.config(text="■ Stop Camera", command=stop_camera, bg=RED)
    camera_status.config(text="● CAMERA ACTIVE", fg=GREEN)
    status.config(text="Show a sign to begin.", fg=GREEN)
    show_camera()

def show_camera():
    global camera_image, detected_letter, detected_confidence, hand_count, camera_after_id

    if not camera_running or camera is None:
        return

    success, frame = camera.read()
    if not success:
        camera_after_id = root.after(100, show_camera)
        return

    frame = cv2.flip(frame, 1)
    raw_letter = "UNKNOWN"
    confidence = 0.0

    if not detection_paused:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            hand_list = list(results.multi_hand_landmarks)
            for hand in hand_list:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            raw_letter, confidence, hand_count = predict_letter(hand_list)
            if raw_letter != "UNKNOWN":
                prediction_history.append(raw_letter)
            else:
                prediction_history.clear()
        else:
            hand_count = 0
            prediction_history.clear()

        detected_confidence = confidence
        detected_letter = get_stable_prediction()
        detected_label.config(
            text=detected_letter if detected_letter != "UNKNOWN" else "—",
            fg=GREEN if detected_letter != "UNKNOWN" else MUTED
        )
        confidence_label.config(text=f"Confidence: {confidence * 100:.1f}%")
        hands_label.config(text=f"Hands detected: {hand_count}")
        refresh_translation_display()
        handle_auto_capture(raw_letter, confidence)

        if auto_capture_var.get():
            if letter_locked:
                capture_status.config(
                    text="✓ Letter captured — briefly release hands for the next letter",
                    fg=GREEN
                )
            else:
                capture_status.config(
                    text=f"Auto capture ON · requires {CONFIDENCE_THRESHOLD:.0%} confidence",
                    fg=ACCENT
                )
        else:
            capture_status.config(
                text="Auto capture OFF · use Add Detected Letter",
                fg=MUTED
            )
    else:
        cv2.putText(
            frame, "DETECTION PAUSED", (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (210, 100, 247), 2, cv2.LINE_AA
        )
        capture_status.config(text="Detection paused — camera preview remains active.", fg=CYAN)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame)
    image.thumbnail((600, 380))
    camera_image = ImageTk.PhotoImage(image)
    camera_label.config(image=camera_image, text="")
    camera_after_id = root.after(30, show_camera)

def stop_camera():
    global camera, camera_running, camera_after_id, camera_image
    global detected_letter, detected_confidence, hand_count, letter_locked, release_started

    camera_running = False
    if camera_after_id is not None:
        try:
            root.after_cancel(camera_after_id)
        except tk.TclError:
            pass
        camera_after_id = None

    if camera is not None:
        camera.release()
        camera = None

    prediction_history.clear()
    detected_letter = "UNKNOWN"
    detected_confidence = 0.0
    hand_count = 0
    letter_locked = False
    release_started = None
    camera_image = None
    camera_label.config(
        image="", text="Camera stopped\n\nClick Start Camera to begin.",
        fg=MUTED, bg=PANEL_DARK
    )
    camera_button.config(text="▶ Start Camera", command=start_camera, bg=ACCENT)
    camera_status.config(text="● CAMERA OFFLINE", fg=MUTED)
    detected_label.config(text="—", fg=MUTED)
    confidence_label.config(text="Confidence: —")
    hands_label.config(text="Hands detected: 0")
    capture_status.config(text="Camera stopped", fg=MUTED)

def toggle_detection():
    global detection_paused, release_started, letter_locked
    detection_paused = not detection_paused
    prediction_history.clear()
    release_started = None
    letter_locked = False
    if detection_paused:
        pause_button.config(text="▶ Resume Detection", bg=CYAN, fg=BG)
        status.config(text="Detection paused. Camera preview is still running.", fg=CYAN)
        detected_label.config(text="Ⅱ", fg=CYAN)
        refresh_translation_display()
    else:
        pause_button.config(text="Ⅱ Pause Detection", bg="#30204A", fg=WHITE)
        status.config(text="Detection resumed.", fg=GREEN)
        detected_label.config(text="—", fg=MUTED)
        refresh_translation_display()

def close_app():
    if messagebox.askyesno("Exit SignSpeak", "Are you sure you want to exit SignSpeak?"):
        stop_camera()
        try:
            hands.close()
        except Exception:
            pass
        try:
            speech_engine.stop()
        except Exception:
            pass
        root.destroy()

# =====================================================
# USER INTERFACE
# =====================================================
root = tk.Tk()
root.title("SignSpeak Pro | Module 5")
root.geometry("1320x850")
root.minsize(1080, 740)
root.configure(bg=BG)
root.protocol("WM_DELETE_WINDOW", close_app)

def make_button(parent, label, command, bg, fg=WHITE, font_size=10, pady=9):
    return tk.Button(
        parent, text=label, command=command,
        bg=bg, fg=fg, activebackground=ACCENT_HOVER,
        activeforeground=WHITE, font=("Arial", font_size, "bold"),
        relief="flat", bd=0, padx=10, pady=pady,
        cursor="hand2", highlightthickness=1,
        highlightbackground=BORDER
    )

# Header
header = tk.Frame(root, bg=BG)
header.pack(fill="x", padx=24, pady=(18, 12))

brand = tk.Frame(header, bg=BG)
brand.pack(side="left")
tk.Label(
    brand, text="Sign", font=("Arial", 27, "bold"),
    bg=BG, fg=WHITE
).pack(side="left")
tk.Label(
    brand, text="Speak", font=("Arial", 27, "bold"),
    bg=BG, fg=ACCENT
).pack(side="left")
tk.Label(
    header, text="PRO  •  REAL-TIME SIGN LANGUAGE",
    font=("Arial", 9, "bold"), bg=BG, fg=CYAN
).pack(side="left", padx=18, pady=(13, 0))
camera_status = tk.Label(
    header, text="● CAMERA OFFLINE",
    font=("Arial", 10, "bold"), bg=BG, fg=MUTED
)
camera_status.pack(side="right", pady=10)

# Main layout
main = tk.Frame(root, bg=BG)
main.pack(fill="both", expand=True, padx=24, pady=8)
main.columnconfigure(0, weight=5)
main.columnconfigure(1, weight=6)
main.rowconfigure(0, weight=1)

# Left panel — camera
left = tk.Frame(main, bg=PANEL, padx=16, pady=16, highlightthickness=1, highlightbackground=BORDER)
left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
left.rowconfigure(1, weight=1)
left.columnconfigure(0, weight=1)

tk.Label(
    left, text="LIVE SIGN RECOGNITION",
    font=("Arial", 13, "bold"), bg=PANEL, fg=WHITE
).grid(row=0, column=0, sticky="w", pady=(0, 12))

camera_label = tk.Label(
    left, text="Camera is not started\n\nClick Start Camera below.",
    bg=PANEL_DARK, fg=MUTED, font=("Arial", 13), height=12
)
camera_label.grid(row=1, column=0, sticky="nsew")

prediction_panel = tk.Frame(left, bg=PANEL_DARK, padx=14, pady=12, highlightthickness=1, highlightbackground=BORDER)
prediction_panel.grid(row=2, column=0, sticky="ew", pady=(12, 0))
prediction_panel.columnconfigure(0, weight=1)
prediction_panel.columnconfigure(1, weight=1)

tk.Label(
    prediction_panel, text="DETECTED LETTER",
    bg=PANEL_DARK, fg=MUTED, font=("Arial", 9, "bold")
).grid(row=0, column=0, sticky="w")
detected_label = tk.Label(
    prediction_panel, text="—", bg=PANEL_DARK, fg=MUTED,
    font=("Arial", 30, "bold")
)
detected_label.grid(row=1, column=0, sticky="w")
confidence_label = tk.Label(
    prediction_panel, text="Confidence: —",
    bg=PANEL_DARK, fg=WHITE, font=("Arial", 10)
)
confidence_label.grid(row=2, column=0, sticky="w", pady=(3, 0))
hands_label = tk.Label(
    prediction_panel, text="Hands detected: 0",
    bg=PANEL_DARK, fg=WHITE, font=("Arial", 10)
)
hands_label.grid(row=2, column=1, sticky="e", pady=(3, 0))

camera_controls = tk.Frame(left, bg=PANEL)
camera_controls.grid(row=3, column=0, sticky="ew", pady=(12, 0))
camera_controls.columnconfigure(0, weight=1)
camera_controls.columnconfigure(1, weight=1)
camera_button = make_button(camera_controls, "▶ Start Camera", start_camera, ACCENT, font_size=10, pady=11)
camera_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
pause_button = make_button(camera_controls, "Ⅱ Pause Detection", toggle_detection, "#30204A", font_size=10, pady=11)
pause_button.grid(row=0, column=1, sticky="ew", padx=(5, 0))

# Right panel — word builder
right = tk.Frame(main, bg=PANEL, padx=18, pady=16, highlightthickness=1, highlightbackground=BORDER)
right.grid(row=0, column=1, sticky="nsew")
right.columnconfigure(0, weight=1)

tk.Label(
    right, text="WORD & SENTENCE BUILDER",
    font=("Arial", 15, "bold"), bg=PANEL, fg=WHITE
).grid(row=0, column=0, sticky="w", pady=(0, 4))
tk.Label(
    right, text="Turn recognized letters into text and speech.",
    font=("Arial", 10), bg=PANEL, fg=MUTED
).grid(row=1, column=0, sticky="w", pady=(0, 8))

# Multilingual language selector and live script display.
language_row = tk.Frame(right, bg=PANEL)
language_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
language_row.columnconfigure(1, weight=1)
tk.Label(
    language_row, text="🌍 DISPLAY LANGUAGE",
    font=("Arial", 9, "bold"), bg=PANEL, fg=CYAN
).grid(row=0, column=0, sticky="w", padx=(0, 10))
language_var = tk.StringVar(value="English")
language_menu = tk.OptionMenu(language_row, language_var, *LANGUAGES, command=lambda _value: update_language())
language_menu.config(
    bg="#30204A", fg=WHITE, activebackground=ACCENT,
    activeforeground=WHITE, relief="flat", bd=0,
    highlightthickness=0, font=("Arial", 9, "bold")
)
language_menu["menu"].config(bg=PANEL_DARK, fg=WHITE, activebackground=ACCENT, activeforeground=WHITE)
language_menu.grid(row=0, column=1, sticky="e")

translation_card = tk.Frame(
    right, bg=PANEL_DARK, padx=12, pady=7,
    highlightthickness=1, highlightbackground=BORDER
)
translation_card.grid(row=3, column=0, sticky="ew", pady=(0, 9))
translation_card.columnconfigure(0, weight=1)
language_name_label = tk.Label(
    translation_card, text="Display language: English",
    bg=PANEL_DARK, fg=MUTED, font=("Arial", 8, "bold")
)
language_name_label.grid(row=0, column=0, sticky="w")
language_value_label = tk.Label(
    translation_card, text="—", bg=PANEL_DARK,
    fg=ACCENT, font=("Arial", 25, "bold")
)
language_value_label.grid(row=1, column=0, sticky="w")
translated_name_label = tk.Label(
    translation_card, text="English character",
    bg=PANEL_DARK, fg=CYAN, font=("Arial", 8)
)
translated_name_label.grid(row=1, column=1, sticky="e")

auto_capture_var = tk.BooleanVar(value=True)
tk.Checkbutton(
    right, text="Automatic letter capture  ·  confidence ≥ 85%",
    variable=auto_capture_var, bg=PANEL, fg=WHITE,
    activebackground=PANEL, activeforeground=WHITE,
    selectcolor=PANEL_DARK, font=("Arial", 10, "bold"),
    cursor="hand2"
).grid(row=4, column=0, sticky="w", pady=(0, 8))

tk.Label(
    right, text="MANUAL LETTER ENTRY",
    font=("Arial", 9, "bold"), bg=PANEL, fg=MUTED
).grid(row=5, column=0, sticky="w")

entry_row = tk.Frame(right, bg=PANEL)
entry_row.grid(row=6, column=0, sticky="ew", pady=8)
entry_row.columnconfigure(0, weight=1)
letter_entry = tk.Entry(
    entry_row, font=("Arial", 15), bg=PANEL_DARK, fg=WHITE,
    insertbackground=WHITE, relief="flat",
    highlightthickness=1, highlightbackground=BORDER
)
letter_entry.grid(row=0, column=0, sticky="ew", ipady=8, padx=(0, 8))
letter_entry.bind("<Return>", add_manual_letter)
make_button(entry_row, "＋ Add", add_manual_letter, ACCENT, font_size=10, pady=8).grid(row=0, column=1)

make_button(
    right, "✦  Add Detected Letter", add_detected_letter,
    GREEN, fg="#052E16", font_size=11, pady=10
).grid(row=7, column=0, sticky="ew", pady=(3, 8))

capture_status = tk.Label(
    right, text="Auto capture ON",
    bg=PANEL, fg=ACCENT, font=("Arial", 9),
    anchor="w", wraplength=650
)
capture_status.grid(row=8, column=0, sticky="ew", pady=(0, 8))

tk.Label(
    right, text="GENERATED TEXT",
    font=("Arial", 9, "bold"), bg=PANEL, fg=MUTED
).grid(row=9, column=0, sticky="w", pady=(0, 6))

text_display = tk.Text(
    right, height=4, wrap="word", font=("Arial", 19, "bold"),
    bg=PANEL_DARK, fg=WHITE, insertbackground=WHITE,
    relief="flat", padx=12, pady=12,
    highlightthickness=1, highlightbackground=BORDER
)
text_display.grid(row=10, column=0, sticky="ew")
text_display.config(state="disabled")

# Utility buttons
controls = tk.Frame(right, bg=PANEL)
controls.grid(row=11, column=0, sticky="ew", pady=(10, 4))
for i in range(3):
    controls.columnconfigure(i, weight=1)

make_button(controls, "＋ Space", add_space, "#30204A", font_size=9, pady=9).grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=4)
make_button(controls, "↶ Undo", undo_last, "#30204A", font_size=9, pady=9).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
make_button(controls, "▣ Copy Text", copy_text, "#164E63", font_size=9, pady=9).grid(row=0, column=2, sticky="ew", padx=(4, 0), pady=4)
make_button(controls, "♫ Speak Text", speak_text, GREEN, fg="#052E16", font_size=9, pady=9).grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=4)
make_button(controls, "⇩ Save Text", save_text, "#164E63", font_size=9, pady=9).grid(row=1, column=1, sticky="ew", padx=4, pady=4)
make_button(controls, "✕ Clear Text", clear_text, "#4C2432", font_size=9, pady=9).grid(row=1, column=2, sticky="ew", padx=(4, 0), pady=4)

session_row = tk.Frame(right, bg=PANEL)
session_row.grid(row=12, column=0, sticky="ew", pady=(5, 0))
session_row.columnconfigure(0, weight=1)
make_button(session_row, "⟳ Reset Session", reset_session, "#30204A", font_size=9, pady=8).grid(row=0, column=0, sticky="ew", padx=(0, 5))
make_button(session_row, "⏻ Exit App", close_app, RED, font_size=9, pady=8).grid(row=0, column=1, sticky="ew", padx=(5, 0))

status = tk.Label(
    right, text="Ready — start the camera",
    bg=PANEL, fg=MUTED, font=("Arial", 10), anchor="w"
)
status.grid(row=13, column=0, sticky="ew", pady=(8, 0))

tk.Label(
    root, text="MODULE 5  •  NEON PURPLE EDITION  •  CONFIDENCE-BASED WORD FORMATION",
    bg=BG, fg=MUTED, font=("Arial", 9)
).pack(pady=(4, 12))

update_text()
refresh_translation_display()
root.mainloop()
