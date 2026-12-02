# ClaimCheck

A lightweight, document-grounded insurance policy assistant. Upload a policy PDF, ask a question, and receive an answer based only on retrieved policy passages with page-level evidence.

## Run locally

1. **Install dependencies**

   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Add a free Gemini API key**

   Create a file named `.env` beside `app.py`, copy the line in `.env.example`, and replace `your_api_key_here` with a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).

3. **Start the app**

   ```bash
   streamlit run app.py
   ```

Then open the local URL Streamlit prints, upload a text-based policy PDF, and start asking questions.

## What makes answers trustworthy?

- PyMuPDF extracts text page by page; each chunk keeps its source page.
- Gemini embeddings and an in-memory FAISS index retrieve the most relevant passages.
- Gemini Flash is explicitly instructed to use only those passages and to use the fallback response when the answer is absent.
- Source excerpts are shown beneath every answer. Nothing is persisted after the Streamlit session ends.

## Hackathon design choices

ClaimCheck intentionally does not claim that an insurance claim will be approved. It helps users understand the wording in their uploaded policy and flags when the available evidence is insufficient. This keeps the product useful, transparent, and safer for a prototype.
