# ✦ Folio · PDF passage search

[![Open Folio on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://gemini-pdf-app-rag.streamlit.app/)

**[Try the live app](https://gemini-pdf-app-rag.streamlit.app/)** with the sample AI handbook or upload your own PDF.

Find the page that explains a concept in your notes. Folio turns Krisha’s Gemini RAG practice notebook into an interactive Streamlit app. It covers the retrieval stage of RAG and returns original passages with page numbers and cosine scores.

![Folio home screen with the sample AI handbook](images/home.png)

## Run locally

Extract the ZIP and open its folder in VS Code. In a Windows Command Prompt with Python 3.12, run

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Keep **AI handbook** and **Local keywords** selected. Try asking **How does machine learning use data and knowledge?** The machine learning passage on page 2 should appear first. Change **Maximum results** to narrow the list.

![Ranked passages from a local keyword search](images/results.png)

## Search your notes

Choose **Upload PDF** and select a PDF with selectable text. For scanned notes, run OCR first. Each page is split into passages of up to 250 words with a 50-word overlap. Splitting restarts on each page to keep citations precise.

| Method | How it ranks passages | Setup |
| --- | --- | --- |
| Local keywords | TF-IDF with English stop words removed, then cosine similarity | Runs on the Streamlit server without a key |
| Gemini embeddings | Gemini embeds each passage and question. NumPy compares normalized vectors. | Requires a Gemini API key and model access |

Higher scores mean closer matches within the same search. Scores are not probabilities. Only positive matches appear. Use **Explore all passages** to inspect the extracted text.

## Enable Gemini

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). Create a file named `.env` beside `app.py` and add

```dotenv
GEMINI_API_KEY=your_key_here
```

Restart the app and select **Gemini embeddings**. The first search sends each passage and the question to Google using `gemini-embedding-2`. Subsequent searches reuse the current document’s vectors in session memory. Large PDFs can take longer and incur API charges. Use only documents you can share with the provider.

## Deploy on Streamlit Community Cloud

Push the extracted project to GitHub, including `images/` for both screenshots and `.streamlit/config.toml` for the theme. Keep the supplied `.gitignore` and never commit your API key. Select the repository and `app.py` on [Streamlit Community Cloud](https://share.streamlit.io/). For Gemini, add the following in the app’s Secrets settings and replace the placeholder.

```toml
GEMINI_API_KEY = "your_key_here"
```

Visitors can consume the configured key’s quota. Limit access if needed.

## Notebook adaptation

The app uses an in-memory index instead of the notebook’s JSON and ChromaDB stores. Refreshing the session clears the index. The sample uses three short AI topics, so no separate handbook PDF is required.

Built by [Krisha](https://github.com/krisha12345819).
