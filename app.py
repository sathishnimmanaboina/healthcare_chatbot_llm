import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from pathlib import Path
import pandas as pd

# --- Load environment variables ---
load_dotenv()

# --- LangChain & Groq setup ---
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Initialize Flask
app = Flask(__name__)


#  RAG CORPUS SETUP


data_dir = Path("rag_corpus")
data_dir.mkdir(exist_ok=True)

raw_docs = []
for f in data_dir.glob("*.*"):
    if f.suffix.lower() in [".txt", ".md"]:
        raw_docs.append(
            Document(
                page_content=f.read_text(encoding="utf-8"),
                metadata={"source": f.name}
            )
        )

#  Embeddings
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=EMB_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

#  Split text
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
chunks = splitter.split_documents(raw_docs)

#  FAISS retriever
faiss_store = FAISS.from_documents(chunks, embeddings)
retriever = faiss_store.as_retriever(search_kwargs={"k": 3})

#  LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="groq/compound-mini",
    temperature=0.2
)

#  Prompt
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert in the healthcare domain. "
     "Answer only based on the provided context. "
     "If the answer isn't in the context, say you don’t have that information. "
     "End your response with: 'Thank you for reaching out.'"),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:")
])

#  Chain
def format_docs(docs):
    return "\n\n".join(f"[source:{d.metadata.get('source')}] {d.page_content}" for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)


#  MEDICINE CSV SETUP


MED_CSV_PATH = Path("medicines.csv")

def load_medicines_df():
    if not MED_CSV_PATH.exists():
        print("⚠️ medicines.csv not found!")
        return pd.DataFrame(columns=["disease", "medicine_name", "category", "notes", "source"])
    df = pd.read_csv(MED_CSV_PATH, on_bad_lines="skip")
    # Ensure correct column names
    expected_cols = ["disease", "medicine_name", "category", "notes", "source"]
    df.columns = [c.strip().lower() for c in df.columns]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = ""
    df["disease"] = df["disease"].astype(str).str.lower().str.strip()
    return df

meds_df = load_medicines_df()

def suggest_medicines_from_csv(disease: str):
    disease = disease.lower().strip()
    matches = meds_df[meds_df["disease"].str.contains(disease, case=False, na=False)]
    if matches.empty:
        return []
    return matches.to_dict(orient="records")


#  FLASK ROUTES


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    query = request.form.get("question", "").strip()
    if not query:
        return jsonify({"error": "No question provided"}), 400
    answer = rag_chain.invoke(query)
    return jsonify({"response": answer})

@app.route("/medicine", methods=["POST"])
def suggest_medicine():
    disease = request.form.get("disease", "").strip().lower()
    if not disease:
        return jsonify({"error": "Please enter a disease name."}), 400

    results = suggest_medicines_from_csv(disease)
    if results:
        return jsonify({"medicines": results})
    else:
        return jsonify({"error": f"No medicines found for '{disease}'."})


#   Run

if __name__ == "__main__":
    app.run(debug=True)
