# 📰 NEWSIFY AI
### AI-Powered News Summarization Tool

## 📌 Project Description
NEWSIFY AI is an AI-powered web application that summarizes long news articles into short and meaningful summaries using Groq API.

## ✨ Features
- AI-powered news summarization
- Short, Medium and Detailed summaries
- Upload PDF, DOCX and TXT files
- Summary statistics and word reduction percentage
- NLP text preprocessing
- TF-IDF-based keyword extraction
- Key points extraction
- ROUGE score evaluation
- Sentiment analysis
- News category detection
- Text-to-Speech (Listen and Stop)
- Copy and download summaries

## 🛠️ Technologies Used
- Python
- Streamlit
- Groq API
- NLP
- ROUGE Score
- PyPDF
- Python-docx
- HTML, CSS and JavaScript

## 📂 Project Structure
```text
NEWSIFY_AI/
│
├── app.py
├── README.md
├── requirements.txt
│
└── .streamlit/
    └── config.toml
```

## ⚙️ Installation and Setup

### 1. Install Dependencies
```bash
py -m pip install -r requirements.txt
```

### 2. Configure Groq API Key

Create a file named `secrets.toml` inside the `.streamlit` folder.

Add your Groq API key:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Replace `your_groq_api_key` with your own API key.

### 3. Run the Application
```bash
py -m streamlit run app.py
```

The application will open in your web browser.

## 🔐 Security
Do not share your personal Groq API key. Do not include `secrets.toml` in the project submission ZIP file.

## 🎯 Project Objective
The main objective of NEWSIFY AI is to reduce the time required to read lengthy news articles by generating meaningful AI-powered summaries.

## 👩‍💻 Developed By
**M. Anitha**