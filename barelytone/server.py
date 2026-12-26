"""Local web server: song library, processing jobs, stem rendering."""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import pipeline

ROOT = Path(__file__).resolve().parent.parent
LIB = Path(os.environ.get("BARELYTONE_LIBRARY") or ROOT / "library")  # the variable is for trying things on a copy
LIB.mkdir(exist_ok=True)

app = FastAPI(title="Barelytone")
jobs = ThreadPoolExecutor(max_workers=1)  # one song at a time: the models want the whole GPU
meta_lock = threading.Lock()
upgrade_lock = threading.Lock()


def set_meta(sid: str, **kw) -> dict:
    with meta_lock:
        p = LIB / sid / "meta.json"
        meta = json.loads(p.read_text()) if p.exists() else {}
        meta.update(kw)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta))
        tmp.replace(p)
        return meta


def song_dir(sid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", sid) or not (LIB / sid / "meta.json").exists():
        raise HTTPException(404, "Unknown song")
    return LIB / sid


def process(sid: str, upload: Path | None, url: str | None):
    d = LIB / sid
    step = lambda s: set_meta(sid, step=s)  # noqa: E731
    try:
        src = d / "source.flac"
        if not src.exists():
            if url:
                step("Downloading")
                set_meta(sid, title=pipeline.download(url, d))
            else:
                step("Converting")
                pipeline.convert(upload, src)
        if upload:  # also covers a re-added song whose source was already converted
            upload.unlink(missing_ok=True)
        if not all((d / "stems" / f"{s}.flac").exists() for s in pipeline.STEMS):
            pipeline.separate(src, d / "stems", step)
        pipeline.analyze(d, step)
        set_meta(sid, status="ready", step="")
    except Exception as e:
        traceback.print_exc()
        set_meta(sid, status="error", step=str(e)[:300] or type(e).__name__)


# A job that was running when the server stopped will never finish; say so.
for _p in LIB.glob("*/meta.json"):
    if json.loads(_p.read_text()).get("status") == "processing":
        set_meta(_p.parent.name, status="error", step="Interrupted - add the song again to resume")


@app.get("/api/songs")
def list_songs():
    songs = [json.loads(p.read_text()) for p in LIB.glob("*/meta.json")]
    return sorted(songs, key=lambda m: -m.get("added", 0))


@app.post("/api/songs")
def add_song(file: UploadFile | None = File(None), url: str | None = Form(None)):
    url = (url or "").strip()
    upload = None
    if file is not None and file.filename:
        h = hashlib.sha1()
        tmp = LIB / f"upload-{time.time_ns()}"
        with tmp.open("wb") as out:
            while chunk := file.file.read(1 << 20):
                h.update(chunk)
                out.write(chunk)
        sid, title = h.hexdigest()[:12], Path(file.filename).stem
        (LIB / sid).mkdir(exist_ok=True)
        upload = LIB / sid / "upload"
        tmp.replace(upload)
    elif re.match(r"https?://", url):
        sid, title = hashlib.sha1(url.encode()).hexdigest()[:12], url
        (LIB / sid).mkdir(exist_ok=True)
    else:
        raise HTTPException(400, "Send an audio file or an http(s) link")
    meta = set_meta(sid)
    if meta.get("status") in ("ready", "processing"):  # already in the library
        if upload and meta["status"] == "ready":
            upload.unlink()
        return meta
    meta = set_meta(sid, id=sid, title=meta.get("title", title), status="processing", step="Queued", added=meta.get("added", time.time()))
    jobs.submit(process, sid, upload, url or None)
    return meta


@app.get("/api/songs/{sid}/analysis")
def analysis(sid: str):
    d = song_dir(sid)
    if not (d / "analysis.json").exists():
        raise HTTPException(409, "Song is not processed yet")
    with upgrade_lock:
        pipeline.upgrade(d)
    # no-cache: lyrics and hand edits change this file, and a stale copy would bring the old ones back
    return FileResponse(d / "analysis.json", media_type="application/json", headers={"Cache-Control": "no-cache"})


@app.get("/api/lyrics")
def lyrics_search(q: str = Query(..., min_length=2, max_length=200)):
    try:
        return pipeline.search_lyrics(q)
    except Exception:
        raise HTTPException(502, "Could not reach the lyrics services")


class LyricsText(BaseModel):
    text: str


@app.put("/api/songs/{sid}/lyrics")
def set_lyrics(sid: str, body: LyricsText):
    d = song_dir(sid)
    if not (d / "analysis.json").exists():
        raise HTTPException(409, "Song is not processed yet")
    with upgrade_lock:
        try:
            a = pipeline.set_lyrics(d, body.text)
        except ValueError as e:
            raise HTTPException(400, str(e))
    return {k: a[k] for k in ("words", "lyrics", "notes", "f0", "hop", "tuning") if k in a}


class Note(BaseModel):
    t: float = Field(ge=0)
    d: float = Field(gt=0)
    midi: int = Field(ge=0, le=127)


class Word(BaseModel):
    t: float = Field(ge=0)
    d: float = Field(ge=0)
    w: str = Field(min_length=1, max_length=100)
    nl: bool | None = None


class Edits(BaseModel):
    notes: list[Note] | None = Field(None, max_length=20000)
    words: list[Word] | None = Field(None, max_length=20000)


@app.put("/api/songs/{sid}/edits")
def save_edits(sid: str, body: Edits):
    d = song_dir(sid)
    if not (d / "analysis.json").exists():
        raise HTTPException(409, "Song is not processed yet")
    with upgrade_lock:
        pipeline.save_edits(
            d,
            None if body.notes is None else [n.model_dump() for n in body.notes],
            None if body.words is None else [w.model_dump(exclude_none=True) for w in body.words],
        )
    return {"ok": True}


@app.get("/api/songs/{sid}/stems/{stem}")
def stem_audio(sid: str, stem: str, semitones: int = Query(0, ge=-12, le=12), speed: float = Query(1.0, ge=0.5, le=1.5)):
    d = song_dir(sid)
    if stem not in pipeline.STEMS:
        raise HTTPException(404, "Unknown stem")
    src = d / "stems" / f"{stem}.flac"
    if not src.exists():
        raise HTTPException(409, "Song is not processed yet")
    if stem == "drums":
        semitones = 0  # pitch-shifted drums just sound wrong; they only follow the tempo
    speed = round(speed, 2)
    if semitones == 0 and speed == 1:
        return FileResponse(src, media_type="audio/flac")
    out = d / "renders" / f"{stem}_{semitones}_{speed:.2f}.flac"
    if not out.exists():
        pipeline.render(src, out, semitones, speed)
    return FileResponse(out, media_type="audio/flac")


@app.delete("/api/songs/{sid}")
def delete_song(sid: str):
    d = song_dir(sid)
    if json.loads((d / "meta.json").read_text()).get("status") == "processing":
        raise HTTPException(409, "Song is still processing")
    shutil.rmtree(d)
    return {"ok": True}


class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        res = await super().get_response(path, scope)
        res.headers["Cache-Control"] = "no-cache"
        return res


app.mount("/", _NoCacheStaticFiles(directory=ROOT / "web", html=True))
