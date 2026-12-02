# ✦ ClaimCheck

**Check before you claim.**

ClaimCheck is an AI assistant that reads your insurance policy PDF and tells you, in simple English, what is covered, what is not, and what may stop your claim. Every answer is backed by the exact passage from your own document.

> ⚠️ ClaimCheck is an information tool. It is **not** a claim decision, insurance advice, or legal advice.

 ![Overview screenshot](output/overview.png)

<!-- Add screenshots here -->
<!-- ![Overview](docs/overview.png) -->
<!-- ![Ask](docs/ask.png) -->
<!-- ![Check my situation](docs/situation.png) -->

---

## Table of contents

- [Why ClaimCheck](#why-claimcheck)
- [Main feature](#main-feature)
- [Sections of the app](#sections-of-the-app)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Privacy](#privacy)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

---

## Why ClaimCheck

Insurance policies are long, full of jargon, and the important rules (waiting periods, room rent limits, exclusions, co-payment) are buried in the fine print. Most people find out about them only **after** a claim is rejected.

ClaimCheck lets you find the catch **before** you claim.

## Main feature

### 🔎 Check my situation

Describe your case in plain words, for example:

> *"I need knee surgery. My policy is 8 months old. The room costs Rs 6,000 a day."*

ClaimCheck will:

1. Give you a **short, direct answer** to your situation.
2. Run a **checklist** against your policy: waiting period, pre-existing illness, exclusions, room rent limit, your share of the bill, and claim steps and documents.
3. Mark each point as **Possible blocker**, **Needs attention**, **No problem seen**, or **Not found**.
4. Show **proof**: the exact quote from your PDF, verified against the real document text, with the page shown and the line highlighted.
5. Suggest **questions to ask your insurer**.
6. Let you **ask follow-up questions** in a chat that remembers your situation.
7. Let you **download the report** as a text file.

A green "No problem seen" is only shown when a real quote from your PDF backs it up. If the quote cannot be verified, the point is downgraded to "Needs attention".

## Sections of the app

### 📋 Overview
A quick summary of your policy in 3 short sentences, plus "fine print" cards (sum insured, room rent limit, waiting periods, co-payment, and so on), each with its page number. It also gives starter questions the document can answer. The overview is built only when you open this tab, so the app stays fast after upload.

### 💬 Ask
A chat for any question about your policy.

- Answers use only your policy text and are written in simple English.
- Each answer has a one-click **Copy** button.
- Each answer has a **Sources** popover to see the exact passages used.
- Suggested follow-up questions appear after every answer.
- Short follow-ups such as "and for ICU?" are understood from the chat history.
- Optional **web search** explains general insurance words only. It is never used to decide what your policy covers.
- If the policy does not answer the question, ClaimCheck says so instead of guessing.

### 🧭 Check my situation
The main feature described [above](#main-feature): short answer, checklist, proof, insurer questions, report download, and follow-up chat.

### Sample policy
No PDF at hand? Click **Try a sample policy** to explore the app with a made-up policy.

## How it works

ClaimCheck is a **Retrieval-Augmented Generation (RAG)** app.

```
PDF  →  extract text per page  →  split into overlapping chunks
     →  embed chunks (Gemini)  →  FAISS vector index

Question  →  embed query  →  top-k similar chunks
          →  Gemini answers using ONLY those chunks (streamed)
          →  answer + sources + follow-up questions
```

Key design choices:

- **Grounded answers.** Facts about the policy come only from retrieved excerpts. The model is told never to guess terms, dates or amounts, and never to say a claim is approved.
- **Prompt-injection safe.** Text inside the PDF and web notes is treated as data, not instructions.
- **Verified proof.** In the situation check, every quote is matched back against the PDF text. Unmatched quotes are flagged.
- **Fast by default.** No planner call before each answer, streaming responses, lazy overview, and a light loading indicator.
- **Privacy-aware web search.** The web query is the question only, and the toggle is off by default.
- **Friendly errors and retries** for rate limits and busy servers.

Default settings: chunks of 900 characters with 160 overlap, top 4 passages per question.

## Tech stack

| Part | Tool |
|------|------|
| UI | [Streamlit](https://streamlit.io) with custom CSS |
| LLM and embeddings | Google Gemini (`google-genai`) |
| Vector search | [FAISS](https://github.com/facebookresearch/faiss) |
| PDF reading and page highlights | [PyMuPDF](https://pymupdf.readthedocs.io) |
| Config | `python-dotenv` |
| Math | NumPy |

Models (all configurable):

- Embeddings: `gemini-embedding-001`
- Chat: `gemini-3.5-flash-lite` (override with `CHAT_MODEL`)
- Web search: `gemini-2.5-flash-lite` (override with `SEARCH_MODEL`)

## Getting started

### Prerequisites

- Python 3.10 or newer
- A [Gemini API key](https://aistudio.google.com/apikey)

### Installation

```bash
git clone https://github.com/<your-username>/claimcheck.git
cd claimcheck

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install streamlit google-genai faiss-cpu pymupdf numpy python-dotenv
```

> Tip: save these in a `requirements.txt` so others can run `pip install -r requirements.txt`.

### Set your API key

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key_here
```

### Run

```bash
streamlit run app.py
```

Open the link shown in the terminal (usually `http://localhost:8501`).

### Use it

1. Upload your policy PDF in the sidebar (or click **Try a sample policy**).
2. Open **Ask** to chat, **Overview** for the summary, or **Check my situation** for your case.

## Configuration

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `GEMINI_API_KEY` | Yes | none | Your Google Gemini API key |
| `CHAT_MODEL` | No | `gemini-3.5-flash-lite` | Model for answers and reports |
| `SEARCH_MODEL` | No | `gemini-2.5-flash-lite` | Model for web-search explanations |

Tuning constants are at the top of `app.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`.

## Project structure

```
claimcheck/
├── app.py            # the whole app: PDF reading, RAG, agent, UI
├── .env              # your API key (never commit this)
├── .env.example      # template for the .env file
├── requirements.txt  # dependencies
└── README.md
```

Add `.env` to your `.gitignore` so your key is never pushed to GitHub.

## Privacy

- Your policy text and questions are sent to **Google Gemini** for processing.
- Do not upload anything you are not comfortable sharing.
- Documents are kept only in your session, with no database and no storage on disk.
- When web search is on, only the general question is searched, not your document.

## Limitations

- Works with **text PDFs** only. Scanned photos need OCR first.
- Answers depend on the passages retrieved. Very long or oddly formatted policies may miss details.
- AI can make mistakes. Always check the quoted proof and confirm with your insurer.
- Free Gemini API limits can cause temporary "busy" messages.

## Disclaimer

ClaimCheck explains what your policy document says. It does not approve or reject claims and is not legal, financial or insurance advice. Always confirm with your insurer.