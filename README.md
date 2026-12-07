# 📚 PDF Study Buddy (RAG App)

An AI-powered study assistant built with **Python**, **Streamlit**, **ChromaDB**, and **Google Gemini** that lets users upload PDFs and ask follow-up questions grounded strictly in the document.

## ✨ Features
- **True RAG Pipeline:** Splits PDFs into overlapping text chunks, embeds them locally in **ChromaDB**, and retrieves only the top relevant passages.
- **Conversational Memory:** Multi-turn chat interface with follow-up question support.
- **Source Transparency:** Displays the exact retrieved PDF chunks and page numbers for every answer.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Vector Database:** ChromaDB
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via `google-genai`
- **PDF Parsing:** `pypdf`

## 🚀 Run Locally
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/TdTheRealOne/pdf-study-buddy.git](https://github.com/TdDebugger/pdf-study-buddy.git)
   cd pdf-study-buddy

## Application Link ##
Public App Link :  https://pdf-study-buddy-8zptsa9vzytb4hapf3sodt.streamlit.app/



**This app can be accessed through this public link**
