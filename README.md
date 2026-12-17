# 📝 TextSummarizer AI
### AI-Powered Text Summarization Using a Fine-Tuned T5 Transformer

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface)](https://huggingface.co/docs/transformers)
[![Streamlit](https://img.shields.io/badge/Streamlit-Community%20Cloud-red?logo=streamlit)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)](https://fastapi.tiangolo.com/)

## 🚀 Live Demo

**Try TextSummarizer AI:** [Open Live Application](https://text-summarizer-ai-u9yuzzcmxhsxdjkxkfgddb.streamlit.app/)

**Trained Model:** [Hugging Face – T5 Text Summarizer](https://huggingface.co/Tarang1820/text-summarizer-t5)

---

## 📌 Project Overview

TextSummarizer AI is an AI-powered web application that automatically converts lengthy conversations and text into concise, meaningful summaries using a fine-tuned T5 (Text-to-Text Transfer Transformer) model.

The application allows users to select their preferred summary length — Short, Medium, or Long — and generates summaries through an easy-to-use web interface.

The project combines Natural Language Processing (NLP), Deep Learning, Transformer architecture, and web application development to demonstrate a practical application of AI.

## ✨ Key Features

- **AI-Powered Summarization:** Uses a fine-tuned T5 Transformer model.
- **Three Summary Lengths:** Choose Short, Medium, or Long summaries.
- **Interactive Web Interface:** Simple and user-friendly Streamlit interface.
- **Real-Time Generation:** Generates summaries based on user input.
- **Loading Indicators:** Displays progress while the AI model generates a summary.
- **Input Validation:** Handles empty inputs and invalid requests.
- **Download Summary:** Download generated summaries as text files.
- **Public Deployment:** Accessible online through Streamlit Community Cloud.

## 🧠 Model Information

| Component | Details |
|---|---|
| Model Architecture | T5 (Text-to-Text Transfer Transformer) |
| Model Type | Encoder-Decoder Transformer |
| Task | Abstractive Text Summarization |
| Training Dataset | SAMSum Dataset |
| Framework | Hugging Face Transformers |
| Model Hosting | Hugging Face Hub |
| Inference Device | CPU |

The model was fine-tuned on the SAMSum conversational dataset to generate meaningful summaries from dialogue-style text.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pre-trained and fine-tuned T5 model |
| Streamlit | Interactive web application and deployment |
| FastAPI | REST API backend |
| Pydantic | Input validation |
| Jinja2 | HTML template rendering |
| Git & GitHub | Version control and source code hosting |
| Hugging Face Hub | Trained model hosting |

## ⚙️ Application Workflow

1. User enters text or a conversation.
2. User selects the desired summary length.
3. Input text is cleaned and preprocessed.
4. The tokenizer converts the input into model-compatible tokens.
5. The fine-tuned T5 model processes the input.
6. The model generates a summary using beam search.
7. The generated summary is decoded into readable text.
8. The result is displayed on the website and can be downloaded.

## 📂 Project Structure

```text
text-summarizer-ai/
│
├── streamlit_app.py       # Streamlit web application
├── app.py                 # FastAPI backend
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignored files
├── .python-version        # Python version configuration
│
└── templates/
    └── index.html         # FastAPI frontend
```

The trained model is hosted separately on Hugging Face Hub rather than being stored directly in the GitHub repository.

## 💻 Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Tarang182045/text-summarizer-ai.git
```

### 2. Navigate to the Project

```bash
cd text-summarizer-ai
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run streamlit_app.py
```

The application will open in your browser.

### Optional: Run the FastAPI Backend

```bash
uvicorn app:app --reload
```

Open the API documentation at:

```text
http://127.0.0.1:8000/docs
```

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

The trained model is hosted on **Hugging Face Hub**, allowing the application to download the model when it starts.

- Web Application: Streamlit Community Cloud
- Model Repository: Hugging Face Hub
- Source Code: GitHub

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding Transformer-based NLP models.
- Fine-tuning a T5 model for text summarization.
- Working with PyTorch and Hugging Face Transformers.
- Text preprocessing and tokenization.
- Generating text using beam search.
- Building interactive AI applications with Streamlit.
- Developing REST APIs using FastAPI.
- Hosting trained models on Hugging Face Hub.
- Deploying AI applications using cloud platforms.

## 🔮 Future Improvements

- Support for multiple languages.
- Improved summarization for articles and documents.
- PDF and document upload functionality.
- Additional summarization models.
- Further optimization of model inference speed.
- More advanced summary customization.

## 👨‍💻 Developer

**Tarang Tank**

B.Tech Computer Science and Engineering Student

**Areas of Interest:** Artificial Intelligence, Machine Learning, Deep Learning, Generative AI, and Agentic AI.

- GitHub: [Tarang182045](https://github.com/Tarang182045)
- LinkedIn: [Tarang Tank](https://linkedin.com/in/tarang-tank-95085a282/)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!

**Built with Python, PyTorch, Hugging Face Transformers, and Streamlit.**
