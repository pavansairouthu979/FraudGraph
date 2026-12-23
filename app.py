import secrets, sqlite3, json, time
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
import engine

app = FastAPI(title=engine.name)
db = Path("history.db")
with sqlite3.connect(db) as c:
    c.execute(
        "CREATE TABLE IF NOT EXISTS runs(owner TEXT, stamp INTEGER, payload TEXT)"
    )
    c.execute("CREATE INDEX IF NOT EXISTS recent ON runs(owner, stamp)")


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/state")
def state(request: Request, response: Response):
    key = request.cookies.get(engine.name)
    if not key:
        key = secrets.token_hex(32)
        response.set_cookie(engine.name, key, httponly=True, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    with sqlite3.connect(db) as c:
        rows = c.execute(
            "SELECT payload FROM runs WHERE owner=? ORDER BY stamp DESC LIMIT 10",
            (key,),
        )
        return dict(
            name=engine.name, **engine.info, history=[json.loads(r[0]) for r in rows]
        )


@app.post("/api/run")
def run(data: engine.Input, request: Request):
    start = time.perf_counter()
    result = engine.run(data)
    result["ms"] = round((time.perf_counter() - start) * 1000, 2)
    key = request.cookies.get(engine.name)
    if key:
        with sqlite3.connect(db) as c:
            c.execute(
                "INSERT INTO runs VALUES(?,?,?)",
                (key, time.time_ns(), json.dumps(result)),
            )
    return result
