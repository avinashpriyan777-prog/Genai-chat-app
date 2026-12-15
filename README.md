# AI Chat Application — LLM APIs & Application Development

**Program:** Codomax Generative AI Internship — Module 03  
**Topic:** LLM APIs & Application Development  

## Key Objectives Covered
1. **LLM APIs & Authentication:** Connects to Google Gemini and OpenAI via Python using environment variables (`.env`), plus an offline Demo Mode for instant testing.
2. **Conversation & Parameter Management:** Maintains `system` / `user` / `assistant` message history, trims sliding context windows, and tunes `temperature`, `top_p`, and `max_output_tokens`.
3. **Structured Responses, Error Handling & Cost Control:** Supports JSON response mode, retry logic with exponential backoff for transient errors, token estimation, and a configurable session budget cap.
4. **Interactive AI Chat UI:** Available both as a Python **Streamlit** app (`app.py`) and as a zero-backend **GitHub Pages** web app (`docs/index.html`).

## Project Structure
```text
module-03-llm-chat-app/
├── README.md
├── requirements.txt
├── .env.example
├── llm_client.py
├── app.py
├── docs/
│   └── index.html
└── linkedin-post.txt
```

## Run Locally (Python + Streamlit)
```bash
pip install -r requirements.txt
cp .env.example .env  # Add GEMINI_API_KEY or OPENAI_API_KEY (optional: works in Demo Mode without keys)
streamlit run app.py
```

## Deploy Live Website (2 Fast Options)
### Option A: GitHub Pages (Fastest — ~30 seconds)
1. Push this folder to a public GitHub repository.
2. Go to **Settings -> Pages -> Build and deployment -> Deploy from a branch**.
3. Select branch `main` and folder **`/docs`**, then click **Save**.
4. Your live website URL (`https://<your-username>.github.io/<repo-name>/`) will be ready in under a minute.

### Option B: Streamlit Community Cloud
1. Push this folder to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io), select your repo and `app.py`, and optionally add `GEMINI_API_KEY` or `OPENAI_API_KEY` in **Secrets**.
3. Deploy to get your `*.streamlit.app` Live Website URL.
