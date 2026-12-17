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

import multiprocessing as mp

from collections import OrderedDict
from typing import Optional

from utils.log import get_logger
from utils.settings import get_settings

settings = get_settings()
log = get_logger()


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


def _evict_for(models: OrderedDict, cache_size: int) -> None:
    """
    Drop the least recently used models until there is room for one more.
    Done before the new model is loaded, so that VRAM never holds more than
    cache_size models.
    """
    import gc

    import torch

    dropped = False

    while models and len(models) >= max(cache_size, 1):
        name, _ = models.popitem(last=False)
        log.info(f"Dropping model '{name}' from memory")
        dropped = True

    if dropped:
        gc.collect()
        torch.cuda.empty_cache()


def _get_model(models: OrderedDict, name: str, cache_size: int) -> object:
    from utils.whisper import load_whisper_model

    if name in models:
        models.move_to_end(name)
        log.info(f"Using model '{name}' from memory")
        return models[name]

    _evict_for(models, cache_size)

    model = load_whisper_model(name, log)

    if cache_size > 0:
        models[name] = model

    return model


def _run_job(request: dict, model: object, diarizer: object) -> dict:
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
        return {"transcribed_seconds": None}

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
    }


def _engine_main(conn, cache_size: int, preload: list) -> None:
    """
    The child's loop: take a job from the pipe, send back its result. Any
    failure is reported and ends the process, which resets the GPU state too.
    """
    import gc

    import torch

    from utils.diarization import Diarizer
    from utils.whisper import get_torch_device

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

    while True:
        try:
            request = conn.recv()
        except EOFError:
            # The parent is gone or has closed its end.
            return

        if request is None:
            return

        try:
            model = _get_model(models, request["model"], cache_size)
            result = _run_job(request, model, diarizer)
        except BaseException as e:
            log.exception("Transcription engine failed")
            try:
                conn.send(("error", repr(e)))
            finally:
                return

        del request, model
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
            target=_engine_main, args=(child_conn, self.__cache_size, self.__preload)
        )
        self.__process.start()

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

    def __restart(self) -> None:
        self.__stop()
        self.start()

    def __stop(self) -> None:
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

        process.join(30)

        if process.is_alive():
            process.terminate()
            process.join(10)

        if process.is_alive():
            process.kill()
            process.join()

    def close(self) -> None:
        self.__stop()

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
            self.__stop()
            self.__start()

        request = {
            "wav_data": wav_data,
            "model": model,
            "language": language,
            "speakers": speakers,
            "output_format": output_format,
        }

        try:
            self.__conn.send(request)

            while not self.__conn.poll(1.0):
                if not self.__process.is_alive():
                    raise EOFError(f"exit code {self.__process.exitcode}")

            status, payload = self.__conn.recv()
        except (EOFError, OSError) as e:
            log.error(f"Transcription engine died: {e}")
            self.__restart()
            return None

        if status != "ok":
            log.error(f"Transcription engine failed: {payload}")
            self.__restart()
            return None

        self.__jobs += 1

        if self.__jobs >= self.__recycle_after:
            self.__restart()

        return payload
