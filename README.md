# 📚 Smart Librarian AI  

An AI-powered book recommendation assistant built with **Streamlit**, **ChromaDB**, and **OpenAI GPT**.  
The app helps users discover books based on **themes, genres, moods, or specific requests**.  

---

## 🚀 Features
- 🔎 **Semantic search** with OpenAI embeddings + ChromaDB  
- 🤖 **AI chat assistant** (GPT-4o-mini) for conversational recommendations  
- 📖 **Detailed book summaries** via tool calling (`get_summary_by_title`)  
- 🎨 **Streamlit UI** with chat history, sidebar examples, and styled layout  
- 🗑️ **Clear chat history** button  

---

## 📂 Project Structure
```
SMART_LIBRARIAN/
├── chroma_db/              # Persistent ChromaDB storage
├── data/
│   └── book_summaries.json # Metadata + summaries for books
├── src/
│   ├── ai_agent.py         # SmartLibrarian class (OpenAI + ChromaDB)
│   ├── database.py         # BookDatabase class (embeddings + Chroma)
├── app.py                  # Streamlit app entry point
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚙️ Setup

### 1. Clone repo & install deps
```bash
git clone <your-repo-url>
cd SMART_LIBRARIAN
pip install -r requirements.txt
```

### 2. Add OpenAI API key
Create a `.env` file:
```env
OPENAI_API_KEY=your_api_key_here
```

### 3. Prepare ChromaDB
Load book embeddings into ChromaDB:
```bash
python -m src.database
```

---

## ▶️ Run the App
Start Streamlit:
```bash
streamlit run app.py
```

App will be available at: [http://localhost:8501](http://localhost:8501)

---

## 📌 Notes
- Default model: **gpt-4o-mini** (fast + cost-effective).  
- All book data is stored in `data/book_summaries.json` and `src/database.py`.  
