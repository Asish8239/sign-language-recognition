✋ Hand Gesture Recognition for Sign Language

A deep learning–based system that recognizes hand gestures corresponding to English alphabets (A–Z) using images and real-time webcam input.
The project uses a Convolutional Neural Network (CNN) trained on sign language hand gesture images, with an additional nothing class to improve real-time precision and eliminate false predictions.

📌 Features

✅ Image-based sign language letter prediction

✅ Real-time webcam gesture recognition

✅ High precision using a “nothing” (no-hand) class

✅ Reduced false positives on background

✅ Stable and responsive webcam inference

✅ Suitable for Final Year Project / Academic Submission

🛠️ Tech Stack

Programming Language: Python 3.11

Deep Learning: TensorFlow, Keras

Computer Vision: OpenCV

Numerical Computing: NumPy

IDE: VS Code

Platform: Windows

📂 Project Structure
Hand Gesture Recognition/
├── dataset/
│   └── train/
│       ├── A/
│       ├── B/
│       ├── ...
│       ├── Z/
│       └── nothing/
│
├── models/
│   └── sign_language_cnn.h5
│
├── src/
│   ├── capture_nothing.py
│   ├── train_model.py
│   ├── predict_image.py
│   ├── webcam_predict.py
│   └── check_dataset.py
│
├── venv/
├── README.md
└── requirements.txt

⚙️ Setup Instructions
1️⃣ Clone the Repository
git clone https://github.com/your-username/hand-gesture-recognition.git
cd hand-gesture-recognition

2️⃣ Create & Activate Virtual Environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install Dependencies
pip install -r requirements.txt

🚀 How to Run the Project
🔹 Train the CNN Model (A–Z + nothing)
python src/train_model.py


This will generate:

models/sign_language_cnn.h5

🔹 Predict a Single Image
python src/predict_image.py --image "dataset/train/A/A1.jpg"


(Replace the image path as needed)

🔹 Real-Time Webcam Prediction
python src/webcam_predict.py


Place your hand inside the bounding box

Hold the gesture steady for 1–2 seconds

Press q to exit

🔹 Capture Images for nothing Class (Optional)
python src/capture_nothing.py


Used to capture background / no-hand images for improving precision.

🧠 Model Details

Architecture: Convolutional Neural Network (CNN)

Input Size: 64 × 64 RGB images

Classes:

26 English alphabets (A–Z)

1 background class (nothing)

Optimizer: Adam

Loss Function: Categorical Crossentropy

🎯 Key Improvement: “Nothing” Class

To avoid false predictions when no hand is present, a nothing class was added during training.
This allows the model to explicitly learn background patterns and significantly improves real-time precision.

🎓 Academic Use

This project is well-suited for:

Final Year Engineering Projects

Machine Learning / Deep Learning coursework

Computer Vision demonstrations

📌 Future Enhancements

✨ Word and sentence formation

🔊 Text-to-Speech output

✋ MediaPipe-based hand tracking

📱 Mobile or web-based deployment

👤 Author

Asish Samiraju
Undergraduate | Front-End Development & Data Analytics
Interested in Machine Learning, Computer Vision, and AI

📄 License

This project is for educational purposes.
Feel free to use and modify it with proper credit.