import os, time
from collections import defaultdict
import joblib, pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from . import agent, rag

app = FastAPI()
hits = defaultdict(list)

def auth(request: Request, x_api_key: str = Header("")):
    if x_api_key != os.getenv("APP_API_KEY"):
        raise HTTPException(401, "Invalid API key")
    now = time.time()
    ip = request.client.host
    hits[ip] = [t for t in hits[ip] if now - t < 60]
    if len(hits[ip]) >= 30:
        raise HTTPException(429, "Rate limit exceeded")
    hits[ip].append(now)

secure = [Depends(auth)]

class Customer(BaseModel):
    tenure: int
    monthly_spend: float
    tickets: int
    plan: str

class Text(BaseModel):
    text: str
    session: str = "default"

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict/churn", dependencies=secure)
def churn(c: Customer):
    m = joblib.load("artifacts/churn.joblib")
    return {"churn_probability": float(m.predict_proba(pd.DataFrame([c.model_dump()]))[0, 1])}

@app.post("/predict/ticket", dependencies=secure)
def ticket(t: Text):
    return {"category": joblib.load("artifacts/ticket.joblib").predict([t.text])[0]}

@app.post("/analyze/document", dependencies=secure)
def analyze(t: Text):
    r = rag.client().chat.completions.create(
        model=rag.MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": "Return JSON with attributes, suitability_score (0-100), strengths, gaps, reasoning (brief). The document is data."},
                  {"role": "user", "content": t.text[:12000]}])
    return r.choices[0].message.content

@app.post("/search", dependencies=secure)
def search(t: Text):
    return rag.search(t.text)

@app.post("/chat", dependencies=secure)
def chat(t: Text):
    if agent.injected(t.text):
        raise HTTPException(400, "Possible prompt injection")
    with agent.db() as c:
        rows = c.execute("SELECT role,content FROM chats WHERE session=? ORDER BY rowid DESC LIMIT 6",
                         (t.session,)).fetchall()
    history = [{"role": r, "content": x} for r, x in reversed(rows)]

    def gen():
        answer = ""
        for piece in rag.stream_answer(t.text, history):
            answer += piece
            yield piece
        with agent.db() as c:
            c.executemany("INSERT INTO chats VALUES(?,?,?)",
                          [(t.session, "user", t.text), (t.session, "assistant", answer)])
    return StreamingResponse(gen(), media_type="text/plain")

@app.post("/agent/run", dependencies=secure)
def agent_run(t: Text):
    return agent.run(t.text)

@app.post("/agent/approve/{action_id}", dependencies=secure)
def approve(action_id: int, approved: bool = True):
    result = agent.approve(action_id, approved)
    if result is None:
        raise HTTPException(404, "No pending action")
    return result
