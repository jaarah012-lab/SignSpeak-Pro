# 🤟 SignSpeak Pro

### Real-Time Sign Language Recognition, Text Building and Speech Conversion

SignSpeak Pro is an AI-powered assistive communication application that recognizes English sign language alphabets (A–Z) through a webcam and converts recognized gestures into text and speech.

The project combines Computer Vision and Machine Learning to make basic sign language communication more accessible.

## ✨ Key Features

- 📷 **Real-Time Hand Detection:** Detects hand gestures using a webcam.
- 🔤 **Alphabet Recognition:** Recognizes English sign language alphabets from A to Z.
- ✍️ **Automatic Text Building:** Combines recognized letters to form words and sentences.
- 🌐 **Multilingual Display:** Displays mapped alphabet characters in 10 languages.
- 🔊 **Text-to-Speech:** Converts generated text into spoken audio.
- 📝 **Text Editing:** Supports manual entry, editing, deleting and undoing.
- 💾 **Save and Copy:** Allows users to save and copy generated text.
- 🖥️ **Interactive Interface:** Provides a user-friendly Tkinter application.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam and image processing |
| MediaPipe | Hand detection and landmark extraction |
| TensorFlow/Keras | Machine learning model |
| NumPy | Numerical processing |
| Tkinter | Graphical user interface |
| Pillow | Image processing |
| pyttsx3 | Text-to-Speech conversion |

## 🌍 Supported Languages

1. English
2. Telugu
3. Hindi
4. Kannada
5. Tamil
6. Malayalam
7. Bengali
8. Marathi
9. Gujarati
10. Punjabi

## 🧠 Model Performance

The trained alphabet recognition model achieved:

**Test Accuracy: 97.81%**

The model uses extracted and normalized hand landmark coordinates to classify sign language alphabet gestures.

## ⚙️ How It Works

1. The webcam captures live hand gestures.
2. MediaPipe detects the hands and extracts hand landmarks.
3. The landmark coordinates are normalized.
4. The trained TensorFlow/Keras model predicts the corresponding alphabet.
5. Stable alphabet predictions are automatically captured.
6. Recognized letters are combined to build words and sentences.
7. The application displays mapped characters in the selected language.
8. Generated text can be converted into speech.

## 📁 Project Files

- `module5_v1.py` – Main application.
- `alphabet_landmark_model_v2.keras` – Trained recognition model.
- `alphabet_landmark_classes_v2.json` – Alphabet class mapping.
- `language_mapping.py` – Multilingual character mappings.

## 🚀 Installation and Execution

**Requirements:** Python 3.10.9 or a compatible environment.

Install the required libraries:

```bash
pip install tensorflow==2.12.1 opencv-python==4.11.0.86 mediapipe==0.10.21 numpy==1.26.4 Pillow pyttsx3 scikit-learn==1.7.2
```

Run the application:

```bash
python module5_v1.py
```

Connect a webcam before starting the application.

## 🔮 Future Enhancements

- Recognition of complete sign language words.
- Dynamic gesture recognition.
- Facial expression recognition.
- Support for additional sign languages.
- Mobile application development.

## 📌 Project Scope

The current system recognizes individual static alphabet signs from A to Z. Words and sentences are created by combining recognized letters. The multilingual feature uses predefined character mappings and does not perform complete sentence translation.

## 👩‍💻 Project

**SignSpeak Pro – AI-Based Assistive Communication System**

Developed using Python, Computer Vision and Machine Learning.

---

⭐ If you find this project interesting, consider giving this repository a star!


## Application Interface

![SignSpeak Pro Interface](SignSpeak-Pro-Interface.webp.png)
