# 🧠 Health Assistant Chatbot (RAG + LangChain + FAISS)

An AI-powered healthcare chatbot built using **LangChain**, **FAISS**, and **Flask**, capable of answering health-related queries and suggesting medicines intelligently.

## 🚀 Features
- LangChain RAG pipeline for contextual responses
- FAISS vector search for fast document retrieval
- Dual dataset: Hospital info + Medicine suggestions
- Voice input/output functionality
- Modern UI with HTML, CSS, JS

## Tech Stack
- **Backend:** Python (Flask)
- **AI Frameworks:** LangChain, Groq API, HuggingFace
- **Vector Store:** FAISS
- **Frontend:** HTML, CSS, JavaScript
- **Embeddings:** `all-MiniLM-L6-v2`

## 💡 Future Enhancements
- Google Maps API for nearby hospitals
- Real-time medical chatbot via API integration  


### Environment Setup
Create a `.env` file in the project root with:
GROQ_API_KEY=your_groq_api_key


## ▶️ How to Run
```bash
git clone https://github.com/<>/healthcare_chatbot_llm.git
cd healthcare_chatbot_llm
pip install -r requirements.txt
python app.py
