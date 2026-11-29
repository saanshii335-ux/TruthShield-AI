# 🛡️ TruthShield AI
### AI-Powered Social Media Misinformation Detection System

TruthShield AI is an AI-powered web application designed to identify potentially misleading information in social media posts and online content.

It combines Machine Learning, Optical Character Recognition (OCR), and Google Gemini AI to analyse text-based and image-based content, providing classification results, model confidence scores, AI-generated explanations, and detection history.

## 🚀 Key Features

- **Text-Based Detection:** Analyse text posts for potential misinformation.
- **Image-Based Detection:** Upload images and extract text using OCR.
- **Machine Learning Classification:** Classify content as FAKE or REAL.
- **Confidence Score:** Display the model's estimated prediction confidence.
- **AI Reasoning Report:** Generate explanations using Google Gemini AI.
- **Detection History:** Store previous detection records using SQLite.
- **Interactive Interface:** Responsive design with drag-and-drop image uploads.
- **Cloud Deployment:** Hosted using Render.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Machine Learning | Scikit-learn |
| Feature Extraction | TF-IDF |
| Classification Model | Calibrated Linear SVM |
| Data Processing | Pandas, NumPy |
| OCR | OCR.Space API |
| Generative AI | Google Gemini |
| Database | SQLite |
| Deployment | Render |
| Version Control | Git, GitHub |

## 🧠 Machine Learning Approach

TruthShield AI uses a TF-IDF-based text classification pipeline with a calibrated Linear Support Vector Machine (SVM).

The current experimental V3 model was trained using a combined dataset containing approximately 100,588 unique articles after preprocessing and duplicate/conflicting-label removal.

The model produces two classifications:

- `0` – FAKE
- `1` – REAL

The model also provides estimated class probabilities for displaying prediction confidence.

**Important:** Model predictions are not independent verification of factual claims. Confidence scores should not be interpreted as guaranteed probabilities that an article is true or false.

## ⚙️ Project Workflow

1. User submits text or uploads an image.
2. OCR extracts text from uploaded images.
3. Text preprocessing cleans the extracted or submitted content.
4. TF-IDF converts text into numerical features.
5. The Machine Learning model predicts FAKE or REAL.
6. The application calculates the model confidence score.
7. Google Gemini generates an AI reasoning report.
8. Detection information is stored in SQLite.
9. Results are displayed through the web interface.

## 📂 Project Structure

```text
TruthShield-AI/
│
├── datasets/
│
├── static/
│   ├── style.css
│   └── script.js
│
├── templates/
│   ├── index.html
│   └── history.html
│
├── uploads/
│
├── app.py
├── database.py
├── text_preprocessing.py
├── train_model_v3.py
├── evaluate_generalization.py
│
├── model_v3.pkl
├── vectorizer_v3.pkl
│
├── requirements.txt
├── README.md
├── .env
└── .gitignore
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saanshii335-ux/TruthShield-AI.git
```

### 2. Navigate to the project directory

```bash
cd TruthShield-AI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file and configure the required API credentials for Google Gemini and OCR.Space.

Never upload API keys or sensitive credentials to GitHub.

### 5. Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## 🌐 Live Application

**TruthShield AI – Live Demo**

https://truthshield-ai-bnhh.onrender.com

## 📊 Model Evaluation

The current V3 model achieved:

- Random test split accuracy: 95.93%.
- WELFake exact-overlap-filtered evaluation accuracy: 52.18%.

These results come from different evaluation settings and should not be directly compared. The WELFake result indicates that further work is needed to improve performance on unfamiliar data sources.

## 🔮 Future Improvements

- Real-time fact verification using trusted news sources.
- Improved cross-source model generalization.
- Multilingual misinformation detection.
- Advanced Transformer models such as BERT and RoBERTa.
- Browser extension integration.
- Android mobile application.
- User authentication and personalised dashboards.

## 👨‍💻 Developer

**I. Anshith Ahmed**

Undergraduate – Department of Data Science  
Faculty of Computing  
Sabaragamuwa University of Sri Lanka

## 📄 License

Developed for educational and research purposes.