# Copyright (c) 2025-2026 Sunet.
# Contributor: Kristofer Hallin
#
# This file is part of Sunet Scribe.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A long-lived child process that transcribes, and keeps the most recently used
whisper models (and the diarization models) loaded between jobs, so a job
does not pay for starting Python, importing torch and loading a model.

It is still a child process, so that the OS reclaims all RAM and VRAM when it
ends. It ends, and is started again by the next job, after
ENGINE_RECYCLE_JOBS jobs and after any failure.
"""

import gc
import multiprocessing as mp
import time
import torch

from collections import OrderedDict
from typing import Optional

from utils.log import get_context, get_logger, set_context
from utils.settings import get_settings

settings = get_settings()
log = get_logger()


def _vram() -> str:
    """
    GPU memory in use, for the lines that load or drop a model.
    """
    if not torch.cuda.is_available():
        return "no GPU"

    free, total = torch.cuda.mem_get_info()

    return f"VRAM {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GB used"


def preload_models() -> list[str]:
    """
    The whisper models for the languages in WHISPER_PRELOAD, once each.
    """
    names: list[str] = []

    for language in settings.WHISPER_PRELOAD:
        for name in settings.WHISPER_MODELS_HF.get(language, {}).values():
            if name not in names:
                names.append(name)

    return names


def _evict_for(models: OrderedDict, cache_size: int) -> list:
    """
    Drop the least recently used models until there is room for one more.
    Done before the new model is loaded, so that VRAM never holds more than
    cache_size models.
    """
    dropped = []

    while models and len(models) >= max(cache_size, 1):
        name, _ = models.popitem(last=False)
        dropped.append(name)

    if dropped:
        gc.collect()
        torch.cuda.empty_cache()
        log.info(f"Dropped model {', '.join(dropped)}; {_vram()}")

    return dropped


def _get_model(models: OrderedDict, name: str, cache_size: int) -> tuple:
    """
    Returns (model, info). info says whether it was in memory, and otherwise
    what it cost, for the job's summary line.
    """
    from utils.whisper import load_whisper_model

    if name in models:
        models.move_to_end(name)
        return models[name], {"cache": "hit"}

    evicted = _evict_for(models, cache_size)

    t0 = time.monotonic()
    model = load_whisper_model(name, log)
    load_s = time.monotonic() - t0

    if cache_size > 0:
        models[name] = model

    log.info(f"Loaded model '{name}' in {load_s:.1f}s; {_vram()}")

    return model, {"cache": "miss", "load_s": load_s, "evicted": evicted}


def _run_job(request: dict, model: object, diarizer: object, info: dict) -> dict:
    from utils.whisper import WhisperAudioTranscriber

    output_format = request["output_format"]
    speakers = request["speakers"]

    transcriber = WhisperAudioTranscriber(
        audio_data=request["wav_data"],
        model_name=request["model"],
        language=request["language"],
        speakers=speakers,
        model=model,
        diarizer=diarizer,
    )

    # A transcript needs diarization. Subtitles use it for speaker dashes, but
    # can do without, so a failure there must not fail the job, and a job
    # with a single speaker has nobody to tell apart.
    diarize_required = output_format == "txt"
    diarize_optional = (
        not diarize_required
        and settings.SUBTITLE_SPEAKER_DASHES
        and int(speakers or 0) != 1
    )

    # Diarization does not depend on the transcription, so it runs beside it.
    if diarize_required or diarize_optional:
        transcriber.start_diarization()

    transcribed_seconds = transcriber.transcribe()

    if transcribed_seconds is None:
        return {"transcribed_seconds": None, "engine": info}

    drz = None

    if diarize_required:
        drz = transcriber.diarization()
    elif diarize_optional:
        try:
            transcriber.diarization()
        except Exception:
            log.exception("Diarization for subtitles failed, no speaker dashes")

    return {
        "transcribed_seconds": transcribed_seconds,
        "srt_data": transcriber.subtitles(),
        # Word timings apply to subtitles and transcriptions alike, so they
        # are collected regardless of the requested output format.
        "words_data": transcriber.words(),
        "json_data": drz if drz else None,
        "engine": info,
    }


def _engine_main(conn, cache_size: int, preload: list, worker: str) -> None:
    """
    The child's loop: take a job from the pipe, send back its result. Any
    failure is reported and ends the process, which resets the GPU state too.
    """
    from utils.diarization import Diarizer
    from utils.whisper import get_torch_device

    set_context(worker=f"{worker}-engine" if worker else "engine")

    models: OrderedDict = OrderedDict()
    device, _ = get_torch_device()
    diarizer = Diarizer(device, log)

    # Load these before the first job, up to what the cache holds. A job that
    # arrives meanwhile waits in the pipe.
    for name in preload[:cache_size]:
        try:
            _get_model(models, name, cache_size)
        except Exception:
            log.exception(f"Could not preload model '{name}'")

    log.info(
        f"Engine ready, models in memory: {', '.join(models) or 'none'}; {_vram()}"
    )

    while True:
        try:
            request = conn.recv()
        except EOFError:
            # The parent is gone or has closed its end.
            return

        if request is None:
            return

        set_context(job=request.get("job"))

        try:
            model, info = _get_model(models, request["model"], cache_size)
            result = _run_job(request, model, diarizer, info)
        except BaseException as e:
            log.exception("Transcription engine failed")
            try:
                conn.send(("error", repr(e)))
            finally:
                return

        del request, model
        set_context(job=None)
        gc.collect()
        torch.cuda.empty_cache()

        conn.send(("ok", result))


class TranscriptionEngine:
    """
    The parent's handle on the child. One job at a time; not thread safe.

    cache_size is how many whisper models the child keeps loaded (0: none, and
    a fresh child for every job). recycle_after is how many jobs a child does
    before it is replaced.
    """

    def __init__(
        self,
        cache_size: int,
        recycle_after: int,
        preload: Optional[list] = None,
    ) -> None:
        self.__preload = preload or []
        self.__cache_size = max(cache_size, 0)
        self.__recycle_after = 1 if self.__cache_size == 0 else max(recycle_after, 1)
        self.__process = None
        self.__conn = None
        self.__jobs = 0

    def __start(self) -> None:
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()

        self.__process = ctx.Process(
            target=_engine_main,
            args=(
                child_conn,
                self.__cache_size,
                self.__preload,
                get_context()["worker"],
            ),
        )
        self.__process.start()
        log.info(
            f"Engine started (pid {self.__process.pid}), keeping "
            f"{self.__cache_size} model(s), replaced every "
            f"{self.__recycle_after} job(s)"
        )

        # Only the child may hold this end, so that its death shows up here
        # as EOF.
        child_conn.close()

        self.__conn = parent_conn
        self.__jobs = 0

    def start(self) -> None:
        """
        Start the child now, so that it has loaded its models by the time a
        job arrives. A no-op when it runs, or when no models are kept (a child
        that is replaced for every job gains nothing from it).
        """
        if self.__cache_size > 0 and self.__process is None:
            self.__start()

    def __restart(self, reason: str) -> None:
        self.__stop(reason)
        self.start()

    def __stop(self, reason: str = "") -> None:
        process, conn = self.__process, self.__conn
        self.__process = self.__conn = None

        if conn is not None:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass
            conn.close()

        if process is None:
            return

        t0 = time.monotonic()
        process.join(30)

        if process.is_alive():
            process.terminate()
            process.join(10)

        if process.is_alive():
            process.kill()
            process.join()

        if reason:
            log.info(
                f"Engine stopped ({reason}), took {time.monotonic() - t0:.1f}s"
            )

    def close(self) -> None:
        self.__stop("closing")

    def run(
        self,
        wav_data: bytes,
        model: str,
        language: str,
        speakers: int,
        output_format: str,
    ) -> Optional[dict]:
        """
        Transcribe. Returns the result dict, whose transcribed_seconds is None
        when nothing could be transcribed, or None if the engine failed.
        """

        if self.__process is None or not self.__process.is_alive():
            self.__stop("not running")
            self.__start()

        request = {
            "wav_data": wav_data,
            "model": model,
            "language": language,
            "speakers": speakers,
            "output_format": output_format,
            "job": get_context()["job"],
        }

        try:
            self.__conn.send(request)

            while not self.__conn.poll(1.0):
                if not self.__process.is_alive():
                    raise EOFError(f"exit code {self.__process.exitcode}")

            status, payload = self.__conn.recv()
        except (EOFError, OSError) as e:
            log.error(f"Transcription engine died: {e}")
            self.__restart("it died")
            return None

        if status != "ok":
            log.error(f"Transcription engine failed: {payload}")
            self.__restart("it failed")
            return None

        self.__jobs += 1

        if self.__jobs >= self.__recycle_after:
            self.__restart(f"after {self.__jobs} job(s)")

        return payload
