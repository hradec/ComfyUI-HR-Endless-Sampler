import base64
import io as pyio
import logging
import math
import queue
import threading
import time
import wave
from collections import OrderedDict

import torch
import torch.nn as nn
from PIL import Image, ImageOps

import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import folder_paths
from aiohttp import web
from comfy.taesd.taesd import Block, Clamp, conv
from comfy_api.latest import io


try:
    from server import PromptServer
except ImportError:
    PromptServer = None


PREVIEW_WRAPPER_KEY = "hr_endless_sampler_preview"
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
_PREVIEW_CACHE_LIMIT = 8
_PREVIEW_CACHE = OrderedDict()
_PREVIEW_CACHE_LOCK = threading.Lock()
_PREVIEW_EXECUTION_ID = 0
_PREVIEW_ANNOTATIONS = {}


def _preview_annotation(node_id):
    """Return the current one-line annotation associated with one preview."""
    with _PREVIEW_CACHE_LOCK:
        return _PREVIEW_ANNOTATIONS.get(str(node_id), "")


def _cache_payload(payload):
    node_id = payload.get("node_id")
    execution = payload.get("execution")
    if node_id is None or execution is None:
        return
    node_id = str(node_id)
    action = payload.get("action")
    with _PREVIEW_CACHE_LOCK:
        state = _PREVIEW_CACHE.get(node_id)
        if action == "reset":
            state = {
                "execution": execution,
                "reset": payload.copy(),
                "sample_start": None,
                "progress": None,
                "complete": None,
                "phase": None,
                "chunks": {},
                "audio_first": None,
                "audio_chunks": [],
                "deltas": [],
                "step_times": [],
            }
            _PREVIEW_CACHE[node_id] = state
            _PREVIEW_CACHE.move_to_end(node_id)
            while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_LIMIT:
                del _PREVIEW_CACHE[next(iter(_PREVIEW_CACHE))]
            return
        if state is None or state["execution"] != execution:
            return
        if action == "sample_start":
            state["sample_start"] = payload.copy()
            state["progress"] = None
            state["complete"] = None
            state["deltas"] = []
            state["step_times"] = []
        elif action == "progress":
            state["progress"] = payload.copy()
            step = int(payload.get("step") or 0)
            if step > 0:
                for key, source in (("deltas", "delta"), ("step_times", "step_ms")):
                    values = state[key]
                    while len(values) < step:
                        values.append(None)
                    values[step - 1] = payload.get(source)
        elif action == "phase":
            state["phase"] = payload.copy()
        elif action in ("chunk", "chunk_final", "chunk_audio_first"):
            chunk_index = int(payload["chunk"])
            cached_chunk = state["chunks"].get(chunk_index)
            # Full-VAE frames and their decoded audio are authoritative for a
            # completed chunk.  The latent encoder and websocket/state restore
            # travel on independent asynchronous paths, so a delayed live
            # ``chunk`` payload can otherwise arrive after ``chunk_final`` and
            # downgrade a refreshed preview back to Latent2RGB/tiny-VAE frames.
            if action == "chunk" and cached_chunk is not None \
                    and cached_chunk.get("action") == "chunk_final":
                return
            if action == "chunk_audio_first" and cached_chunk is not None \
                    and cached_chunk.get("action") in ("chunk", "chunk_final"):
                if cached_chunk.get("action") == "chunk":
                    for key in ("audio", "audio_mime", "audio_sample_rate"):
                        if key in payload:
                            cached_chunk[key] = payload[key]
                return
            state["chunks"][chunk_index] = payload.copy()
        elif action == "audio_first":
            state["audio_first"] = payload.copy()
        elif action == "audio_chunk_complete":
            chunk_index = int(payload["chunk"])
            if chunk_index not in state["audio_chunks"]:
                state["audio_chunks"].append(chunk_index)
        elif action == "chunk_audio_update":
            chunk_index = int(payload["chunk"])
            cached_chunk = state["chunks"].get(chunk_index)
            if cached_chunk is None or cached_chunk.get("action") != "chunk_final":
                return
            audio = payload.get("audio")
            if isinstance(audio, str) and audio:
                cached_chunk["audio"] = audio
                cached_chunk["audio_mime"] = payload.get("audio_mime", "audio/wav")
                if payload.get("audio_sample_rate") is not None:
                    cached_chunk["audio_sample_rate"] = int(payload["audio_sample_rate"])
        elif action == "chunk_metadata":
            # Metadata is sent as soon as Gemma has directed a chunk, before
            # the first preview image is encoded. Keep it inside reset's
            # durable timeline payload so a browser refresh restores tooltip
            # text for both completed and currently sampling chunks.
            try:
                chunk_index = int(payload["chunk"])
            except (KeyError, TypeError, ValueError):
                return
            chunk_ranges = state["reset"].get("chunk_ranges", ())
            # Preview payloads index chunks from zero, while the human-facing
            # ``chunk`` number stored in each range starts at one.
            if 0 <= chunk_index < len(chunk_ranges):
                description = payload.get("gemma_detailed_description")
                if isinstance(description, str) and description.strip():
                    chunk_ranges[chunk_index]["gemma_detailed_description"] = description.strip()
                retention_analysis = payload.get("gemma_retention_analysis")
                if isinstance(retention_analysis, str) and retention_analysis.strip():
                    chunk_ranges[chunk_index]["gemma_retention_analysis"] = retention_analysis.strip()
                h3_prompt = payload.get("h3_prompt")
                if isinstance(h3_prompt, str) and h3_prompt.strip():
                    chunk_ranges[chunk_index]["h3_prompt"] = h3_prompt.strip()
                audio_prompt = payload.get("audio_teacher_prompt")
                if isinstance(audio_prompt, str) and audio_prompt.strip():
                    chunk_ranges[chunk_index]["audio_teacher_prompt"] = audio_prompt.strip()
                # Which of the two stage texts is still a plan, so a refreshed page keeps saying so
                # instead of presenting a planned text as one the model was handed.
                for planned_field in ("h3_prompt_planned", "audio_teacher_prompt_planned"):
                    if isinstance(payload.get(planned_field), bool):
                        chunk_ranges[chunk_index][planned_field] = payload[planned_field]
                # The attempt sequence outlives the prompt-of-record, so a refresh
                # mid-render keeps the first take next to every retry.
                attempts = payload.get("audio_teacher_attempts")
                if isinstance(attempts, list):
                    listed = [str(item).strip() for item in attempts if isinstance(item, str) and item.strip()]
                    if listed:
                        chunk_ranges[chunk_index]["audio_teacher_attempts"] = listed
                # Empty slots are kept, because a retry is identified by its
                # position: dropping one would move a hearing onto another retry.
                # Empty slots are kept, because an attempt is identified by its position:
                # dropping one would move a hearing onto another attempt.
                heard = payload.get("audio_teacher_attempt_transcripts")
                if isinstance(heard, list) and any(isinstance(item, str) and item.strip() for item in heard):
                    chunk_ranges[chunk_index]["audio_teacher_attempt_transcripts"] = [str(item or "").strip() for item in heard]
                written = payload.get("subchunk_prompts")
                if isinstance(written, dict) and written:
                    chunk_ranges[chunk_index]["subchunk_prompts"] = {str(key): str(value) for key, value in written.items()}
                silent_numbers = payload.get("subchunk_silent_numbers")
                if isinstance(silent_numbers, list) and silent_numbers:
                    chunk_ranges[chunk_index]["subchunk_silent_numbers"] = [int(number) for number in silent_numbers]
                    chunk_ranges[chunk_index]["subchunk_silent_prompt"] = str(payload.get("subchunk_silent_prompt") or "")
                # Empty slots are kept, because a sub-chunk is identified by its position:
                # dropping one would move a transcript onto another sub-chunk.
                subchunk_transcripts = payload.get("subchunk_transcripts")
                if isinstance(subchunk_transcripts, list) and any(isinstance(item, str) and item.strip() for item in subchunk_transcripts):
                    chunk_ranges[chunk_index]["subchunk_transcripts"] = [str(item or "").strip() for item in subchunk_transcripts]
                subtitle = payload.get("subtitle")
                if isinstance(subtitle, str):
                    chunk_ranges[chunk_index]["subtitle"] = subtitle
                for key in (
                    "audio_retry_start_ms",
                    "audio_retry_end_ms",
                    "taomate_completed_frames",
                    "taomate_completed_phases",
                    "h3_render_seconds",
                    "gemma_seconds",
                    "gemma_preproduction_seconds",
                    "chunk_total_seconds",
                ):
                    value = payload.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                        chunk_ranges[chunk_index][key] = float(value)
        elif action == "complete":
            state["complete"] = payload.copy()


def _cached_snapshot(node_id):
    with _PREVIEW_CACHE_LOCK:
        state = _PREVIEW_CACHE.get(str(node_id))
        if state is None and node_id:
            suffix = f":{node_id}"
            for cached_id in reversed(_PREVIEW_CACHE):
                if cached_id == str(node_id) or cached_id.endswith(suffix):
                    state = _PREVIEW_CACHE[cached_id]
                    break
        if state is None:
            return None
        return {
            "execution": state["execution"],
            "reset": state["reset"].copy(),
            "sample_start": None if state["sample_start"] is None else state["sample_start"].copy(),
            "progress": None if state["progress"] is None else state["progress"].copy(),
            "complete": None if state["complete"] is None else state["complete"].copy(),
            "phase": None if state["phase"] is None else state["phase"].copy(),
            "chunks": [state["chunks"][index].copy() for index in sorted(state["chunks"])],
            "audio_first": None if state.get("audio_first") is None else state["audio_first"].copy(),
            "audio_chunks": list(state.get("audio_chunks", [])),
            "deltas": list(state["deltas"]),
            "step_times": list(state["step_times"]),
        }


def build_cached_final_preview_snapshot(node_id, chunk_ranges, shot_ranges, chunks, *, fps,
                                        max_resolution=0, quality=75, progress_callback=None):
    """Encode finalized replay media into one browser-restorable snapshot.

    This deliberately consumes the sampler's CPU checkpoint media only.  It
    is used after a browser refresh when no model wrapper is executing, so it
    must not instantiate a Tiny VAE or reload any sampling model.
    """
    # Zero is intentionally below every live wrapper execution id. A later
    # sampler reset must always replace this dormant cache snapshot; a
    # nanosecond timestamp would exceed JavaScript's safe integer range.
    execution = 0
    resolved_fps = max(0.001, float(fps))
    resolved_resolution = max(0, int(max_resolution))
    resolved_quality = max(1, min(100, int(quality)))
    normalized_ranges = [dict(item) for item in chunk_ranges]
    reset = {
        "node_id": str(node_id),
        "action": "reset",
        "execution": execution,
        "chunk_count": len(normalized_ranges),
        "chunk_ranges": normalized_ranges,
        "shot_ranges": [dict(item) for item in shot_ranges],
        "reusing_cached_chunks": True,
        "cached_chunk_count": len(chunks),
        "reused_chunk_numbers": sorted(int(item["index"]) + 1 for item in chunks),
        "total_frames": max((int(item.get("end", -1)) for item in normalized_ranges), default=-1) + 1,
        "fps": resolved_fps,
        "elapsed_ms": 0.0,
        "phase": "Restored finalized cached chunks",
    }
    _cache_payload(reset)

    for position, chunk in enumerate(chunks):
        if progress_callback is not None:
            progress_callback(position, len(chunks))
        frames = chunk.get("frames")
        if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or not int(frames.shape[0]):
            continue
        index = int(chunk["index"])
        output_start = int(chunk["output_start"])
        output_end = output_start + int(frames.shape[0]) - 1
        images = [_tensor_image(frame, resolved_resolution) for frame in frames]
        encoded, durations = _encode_frame_group(
            images,
            _exact_frame_durations(int(frames.shape[0]), resolved_fps),
            resolved_quality,
        )
        payload = {
            "node_id": str(node_id),
            "action": "chunk_final",
            "execution": execution,
            "chunk": index,
            "chunk_count": len(normalized_ranges),
            "step": 0,
            "steps": 0,
            "output_start": output_start,
            "output_end": output_end,
            "frame_numbers": list(range(output_start, output_end + 1)),
            "duration_ms": sum(durations),
            "frame_durations_ms": durations,
            "width": images[0].width,
            "height": images[0].height,
            "fps": resolved_fps,
            "previewer": "Full VAE (cached)",
            "finalized": True,
            "elapsed_ms": 0.0,
            "frames": encoded,
        }
        waveform = chunk.get("audio")
        sample_rate = chunk.get("audio_sample_rate")
        if isinstance(waveform, torch.Tensor) and sample_rate is not None:
            payload["audio"] = _encode_audio_wav(waveform, int(sample_rate))
            payload["audio_mime"] = "audio/wav"
            payload["audio_sample_rate"] = int(sample_rate)
        for key in (
            "gemma_detailed_description",
            "gemma_retention_analysis",
            "h3_prompt",
            "h3_render_seconds",
            "gemma_seconds",
            "gemma_preproduction_seconds",
            "chunk_total_seconds",
        ):
            if key in chunk and chunk[key] is not None:
                payload[key] = chunk[key]
        _cache_payload(payload)

    _cache_payload({
        "node_id": str(node_id),
        "action": "complete",
        "execution": execution,
        "elapsed_ms": 0.0,
    })
    if progress_callback is not None:
        progress_callback(len(chunks), len(chunks))
    return _cached_snapshot(node_id)


_PROMPT_SERVER = None if PromptServer is None else getattr(PromptServer, "instance", None)
if _PROMPT_SERVER is not None:
    @_PROMPT_SERVER.routes.post("/hr_endless_sampler_preview/annotation")
    async def hr_endless_sampler_preview_annotation(request):
        """Store an annotation only for the active execution of its preview."""
        try:
            data = await request.json()
            node_id = str(data.get("node_id", ""))
            annotation = data.get("annotation", "")
            execution = data.get("execution")
            if not isinstance(annotation, str):
                raise ValueError("Annotation must be text.")
            if len(annotation) > 256:
                raise ValueError("Annotation must be 256 characters or fewer.")
            annotation = " ".join(annotation.splitlines()).strip()
            with _PREVIEW_CACHE_LOCK:
                state = _PREVIEW_CACHE.get(node_id)
                if state is None or str(state.get("execution")) != str(execution):
                    return web.json_response({"error": "This preview is no longer attached to the active render."}, status=409)
                _PREVIEW_ANNOTATIONS[node_id] = annotation
                state["reset"]["annotation"] = annotation
            return web.json_response({"annotation": annotation})
        except (TypeError, ValueError) as error:
            return web.json_response({"error": str(error)}, status=400)

    @_PROMPT_SERVER.routes.get("/hr_endless_sampler_preview/state")
    async def hr_endless_sampler_preview_state(request):
        snapshot = _cached_snapshot(request.rel_url.query.get("node_id", ""))
        return web.json_response(snapshot or {}, headers={"Cache-Control": "no-store"})


class _LatestEncoder:
    def __init__(self):
        self.tasks = queue.Queue(maxsize=1)
        self.stopping = False
        self.thread = threading.Thread(target=self._run, name="hr_endless_sampler_preview_encoder", daemon=True)
        self.thread.start()

    def submit(self, task):
        try:
            self.tasks.put_nowait(task)
        except queue.Full:
            try:
                self.tasks.get_nowait()
            except queue.Empty:
                pass
            try:
                self.tasks.put_nowait(task)
            except queue.Full:
                pass

    def _run(self):
        while True:
            try:
                task = self.tasks.get(timeout=0.1)
            except queue.Empty:
                if self.stopping:
                    return
                continue
            try:
                task()
            except Exception:
                logging.exception("HR Endless Sampler preview encoding failed")
            if self.stopping and self.tasks.empty():
                return

    def close(self):
        self.stopping = True
        self.thread.join(timeout=10.0)


def _build_tiny_decoder(state_dict):
    first_key = next(iter(state_dict))
    if not first_key.split(".", 1)[0].isdigit():
        prefix = first_key.split(".", 1)[0] + "."
        state_dict = {key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)}

    entries = {}
    for key, value in state_dict.items():
        index, separator, tail = key.partition(".")
        if not separator or not index.isdigit():
            raise ValueError(f"unsupported tiny VAE key: {key}")
        entries.setdefault(int(index), {})[tail] = value

    layers = []
    for index in range(max(entries) + 1):
        values = entries.get(index)
        if values is None:
            layers.append(Clamp() if index == 0 else nn.ReLU() if index == 2 else nn.Upsample(scale_factor=2))
        elif "conv.0.weight" in values:
            weight = values["conv.0.weight"]
            layers.append(Block(weight.shape[1], weight.shape[0], use_midblock_gn="pool.0.weight" in values))
        elif "weight" in values:
            weight = values["weight"]
            layers.append(conv(weight.shape[1], weight.shape[0], bias="bias" in values))
        else:
            raise ValueError(f"unsupported tiny VAE layer {index}")
    decoder = nn.Sequential(*layers)
    decoder.load_state_dict(state_dict)
    return decoder


class _TinyDecoder:
    def __init__(self, name, device=None):
        path = folder_paths.get_full_path("vae_approx", name)
        if path is None:
            raise ValueError(f"tiny VAE '{name}' was not found in models/vae_approx")
        state_dict = comfy.utils.load_torch_file(path, safe_load=True)
        self.model = _build_tiny_decoder(state_dict)
        self.latent_channels = self.model[1].weight.shape[1]
        # The CPU fallback asks for a second, host-side copy of the same decoder.
        self.device = device if device is not None else comfy.model_management.vae_device()
        on_cpu = torch.device(self.device).type == "cpu"
        self.dtype = torch.float32 if on_cpu else comfy.model_management.vae_dtype(self.device, [torch.float16, torch.bfloat16])
        self.model = self.model.eval().to(device=self.device, dtype=self.dtype)
        if not on_cpu and torch.device(self.device).type == "cuda":
            self.model.to(memory_format=torch.channels_last)

    def decode_frame(self, latent):
        decoded = self.model(latent.to(device=self.device, dtype=self.dtype))
        return decoded[0].movedim(0, -1).to(device="cpu", dtype=torch.float32)


def _packed_video(x0, latent_shapes):
    if getattr(x0, "is_nested", False):
        return x0.unbind()[0]
    if latent_shapes and x0.ndim == 3:
        target = latent_shapes[0]
        count = math.prod(int(size) for size in target[1:])
        return x0[:, :, :count].reshape([x0.shape[0]] + list(target)[1:])
    return x0


def _latent_signature(latent, limit=65536):
    flat = latent.detach().reshape(-1)
    stride = max(1, math.ceil(flat.numel() / limit))
    return flat[::stride][:limit].to(device="cpu", dtype=torch.float32)


def _resize_pil(image, max_resolution):
    if max_resolution > 0 and (image.width > max_resolution or image.height > max_resolution):
        return ImageOps.contain(image, (max_resolution, max_resolution), Image.Resampling.LANCZOS)
    return image


def _tensor_image(tensor, max_resolution):
    pixels = tensor.mul(255.0).clamp(0, 255).to(torch.uint8).numpy()
    return _resize_pil(Image.fromarray(pixels), max_resolution)


def _latent_rgb_frames(video, latent_format, indices, max_resolution):
    factors = getattr(latent_format, "latent_rgb_factors", None)
    if factors is None or video.ndim != 5:
        return []
    reshape = getattr(latent_format, "latent_rgb_factors_reshape", None)
    if reshape is not None:
        video = reshape(video)
    bias = getattr(latent_format, "latent_rgb_factors_bias", None)
    factor_tensor = torch.tensor(factors, device=video.device, dtype=video.dtype).transpose(0, 1)
    bias_tensor = torch.tensor(bias, device=video.device, dtype=video.dtype) if bias is not None else None
    selected = video[0, :, indices].movedim(0, -1)
    rgb = torch.nn.functional.linear(selected, factor_tensor, bias=bias_tensor)
    rgb = rgb.add(1.0).mul(0.5).clamp(0, 1).to(device="cpu", dtype=torch.float32)
    return [_tensor_image(frame, max_resolution) for frame in rgb]


# The host-side fallback decodes a quarter as many frames and keeps to a couple
# of threads, so it cannot starve the sampler's own CPU work while it runs.
CPU_FALLBACK_FRAME_STRIDE = 4
CPU_FALLBACK_THREADS = 2


def _tiny_frames(video, decoder, indices, max_resolution):
    if decoder.latent_channels != video.shape[1]:
        raise ValueError(f"tiny VAE expects {decoder.latent_channels} latent channels, but the active video latent uses {video.shape[1]}")
    return [_tensor_image(decoder.decode_frame(video[0, :, index].unsqueeze(0)), max_resolution) for index in indices]


def _frame_selection(video_t, trim_steps, stride, fps, output_start=0, temporal_offset=0):
    indices = list(range(trim_steps, video_t, stride))
    durations = []
    frame_numbers = []
    preview_frames = 0
    for index in indices:
        frame_numbers.append(int(output_start) + preview_frames)
        span = sum(FRAME_PER_TOKEN[(temporal_offset + position) % len(FRAME_PER_TOKEN)] for position in range(index, min(video_t, index + stride)))
        next_preview_frames = preview_frames + span
        durations.append(max(1, round(next_preview_frames * 1000.0 / fps) - round(preview_frames * 1000.0 / fps)))
        preview_frames = next_preview_frames
    return indices, durations, frame_numbers


def _encode_frame_group(frames, durations, quality):
    # WebP's quality 100 is the finest *lossy* setting, not a lossless one, so
    # 100 selects Pillow's lossless encoder by name. With it, quality becomes
    # the compression effort. Lossless frames are bit-exact and, on smooth video
    # content, smaller than lossy quality 100.
    lossless = int(quality) >= 100
    encoded = []
    for frame in frames:
        buffer = pyio.BytesIO()
        frame.save(buffer, format="WEBP", quality=quality, method=3, lossless=lossless)
        encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return encoded, list(durations)


def _exact_frame_durations(frame_count, fps):
    """Return integer millisecond durations without accumulating rounding drift."""
    durations = []
    for index in range(max(0, int(frame_count))):
        durations.append(max(1, round((index + 1) * 1000.0 / fps) - round(index * 1000.0 / fps)))
    return durations


def _encode_audio_wav(waveform, sample_rate):
    """Encode one decoded ComfyUI waveform as browser-compatible PCM16 WAV."""
    if not isinstance(waveform, torch.Tensor):
        raise ValueError("final preview audio must be a torch tensor")
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim != 2 or not waveform.shape[0] or not waveform.shape[1]:
        raise ValueError("final preview audio must have shape [B,C,S] or [C,S]")
    channels = int(waveform.shape[0])
    pcm = waveform.detach().to(device="cpu", dtype=torch.float32)
    pcm = pcm.clamp(-1.0, 1.0).movedim(0, 1).mul(32767.0).round().to(torch.int16).contiguous()
    buffer = pyio.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(int(sample_rate))
        output.writeframes(pcm.numpy().tobytes())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _send(payload):
    _cache_payload(payload)
    prompt_server = None if PromptServer is None else getattr(PromptServer, "instance", None)
    if prompt_server is not None:
        try:
            prompt_server.send_sync("hr_endless_sampler_preview", payload, prompt_server.client_id)
        except Exception as error:
            logging.warning(f"HR Endless Sampler preview could not send an update: {error}")


class _PreviewExecution:
    def __init__(self, wrappers, chunk_ranges, shot_ranges, reusing_cached_chunks=False,
                 cached_chunk_count=0, reused_chunk_numbers=()):
        self.items = [(
            wrapper,
            wrapper.begin(
                chunk_ranges,
                shot_ranges,
                reusing_cached_chunks=reusing_cached_chunks,
                cached_chunk_count=cached_chunk_count,
                reused_chunk_numbers=reused_chunk_numbers,
            ),
        ) for wrapper in wrappers]

    def annotation(self):
        """Return the annotation for this sampler's connected preview node."""
        for wrapper, _execution_id in self.items:
            if wrapper.node_id:
                return _preview_annotation(wrapper.node_id)
        return ""

    def set_chunk(self, index, sampled_start, sampled_end, output_start, output_end, trim_steps,
                  gemma_detailed_description=None, gemma_retention_analysis=None, h3_prompt=None):
        for wrapper, execution_id in self.items:
            wrapper.set_chunk(
                execution_id,
                index,
                sampled_start,
                sampled_end,
                output_start,
                output_end,
                trim_steps,
                gemma_detailed_description,
                gemma_retention_analysis,
                h3_prompt,
            )

    def set_phase(self, phase, *, chunk=None, audio_step_ms=None):
        for wrapper, execution_id in self.items:
            wrapper.set_phase(execution_id, phase, chunk=chunk, audio_step_ms=audio_step_ms)

    def set_subchunk_prompts(self, chunk, numbers, prompt, transcripts=None, phase_prompts=None):
        """Publish what each sub-chunk of one chunk is prompted with, and what it heard.

        Every phase of a chunk shares one conditioning, so only a sub-chunk whose audio
        window holds no speech deviates: its prompt drops the dialogue so H3 is not told to
        speak where the take was silent. ``transcripts`` holds the words the take spoke
        inside each phase's own window, one entry per phase, empty where it said nothing.
        ``phase_prompts`` carries what each sub-chunk is prompted with whenever it departs from
        the chunk's own text, which is what the editor authors and what a silent window derives.
        The preview's Ctrl+Shift view shows both for the sub-chunk under the pointer.
        """
        listed = sorted(int(number) for number in numbers)
        heard = [str(item or "").strip() for item in (transcripts or ())]
        if not listed and not heard and not phase_prompts:
            return
        for wrapper, execution_id in self.items:
            payload = {"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": chunk}
            if phase_prompts:
                payload["subchunk_prompts"] = {str(int(number)): str(value) for number, value in phase_prompts.items()}
            if listed:
                payload["subchunk_silent_numbers"] = listed
                payload["subchunk_silent_prompt"] = str(prompt)
            if heard:
                payload["subchunk_transcripts"] = heard
            _send(payload)

    def set_audio_attempt_transcripts(self, chunk, transcripts):
        """Publish what each teacher-audio take of one chunk heard, as it is transcribed.

        The prompt list and the first hearing travel with ``set_audio_prompt``, which only
        runs when a retry happens; this is how a chunk that was accepted on its first take
        publishes that take's own words, and how the retry's words arrive after it.
        """
        listed = [str(item or "").strip() for item in (transcripts or ())]
        if not any(listed):
            return
        for wrapper, execution_id in self.items:
            _send({"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": chunk, "audio_teacher_attempt_transcripts": listed})

    def set_audio_prompt(self, chunk, prompt, subtitle, attempts=None, attempt_transcripts=None):
        """Publish the prompt a chunk's teacher audio was really sampled with.

        Only the audio field is written: the video stage is a different text encoded by a different
        pass, and it publishes its own. ``attempts`` is the whole prompt sequence this chunk's
        teacher audio was sampled with, in order, so Ctrl-hover can show the first take next to
        every retry that rejected one. ``attempt_transcripts`` holds what each take
        heard, one entry per attempt, empty where the take said nothing or was never
        transcribed, so the tooltip can show it under that attempt's prompt.
        """
        listed = [str(item).strip() for item in (attempts or ()) if str(item).strip()]
        heard = [str(item or "").strip() for item in (attempt_transcripts or ())]
        for wrapper, execution_id in self.items:
            payload = {"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": chunk, "audio_teacher_prompt": prompt, "audio_teacher_prompt_planned": False, "subtitle": subtitle}
            if listed:
                payload["audio_teacher_attempts"] = listed
            if any(heard):
                payload["audio_teacher_attempt_transcripts"] = heard
            _send(payload)

    def set_video_prompt(self, chunk, prompt, subtitle=None):
        """Publish the prompt a chunk's video stage was really encoded with.

        The video text exists only once that chunk's own pass reaches it, so this is also what
        tells the panel that a chunk it has not reached yet is still showing a plan.
        """
        for wrapper, execution_id in self.items:
            payload = {"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": chunk, "h3_prompt": prompt, "h3_prompt_planned": False}
            if subtitle is not None:
                payload["subtitle"] = subtitle
            _send(payload)

    def set_subchunk(self, index, start, end, temporal_offset, subchunk_number):
        """Set the current TaoMate phase without resetting its five-second group."""
        for wrapper, execution_id in self.items:
            if execution_id == wrapper.execution_id and wrapper.current_chunk is not None and wrapper.current_chunk["index"] == index:
                wrapper.current_chunk = dict(wrapper.current_chunk, subchunk_start=start, subchunk_end=end, temporal_offset=temporal_offset, subchunk=subchunk_number)

    def set_subchunk_progress(self, chunk, completed_frames, completed_phases):
        """Publish frame-exact TaoMate completion through restorable metadata."""
        for wrapper, execution_id in self.items:
            _send({"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": chunk, "taomate_completed_frames": completed_frames, "taomate_completed_phases": completed_phases})

    def set_audio_chunk_complete(self, chunk):
        """Mark teacher audio ready for one timeline chunk, including reconnect state."""
        for wrapper, execution_id in self.items:
            _send({"node_id": wrapper.node_id, "execution": execution_id, "action": "audio_chunk_complete", "chunk": int(chunk)})

    def set_audio_retry(self, chunk, finished=False):
        """Persist retry wall-clock boundaries so ETA can exclude them after reload."""
        for wrapper, execution_id in self.items:
            key = "audio_retry_end_ms" if finished else "audio_retry_start_ms"
            _send({"node_id": wrapper.node_id, "execution": execution_id, "action": "chunk_metadata", "chunk": int(chunk), key: wrapper._elapsed_ms()})

    def restore_chunks(self, chunks, latent_format):
        """Rebuild completed replay chunks before new sampling resumes."""
        try:
            for restored_index, chunk in enumerate(chunks, 1):
                chunk_index = int(chunk.get("index", restored_index - 1))
                self.set_phase(
                    f"Restoring cached preview Chunk {restored_index}/{len(chunks)}",
                    chunk=chunk_index,
                )
                for wrapper, execution_id in self.items:
                    wrapper.restore_chunk(execution_id, latent_format=latent_format, **chunk)
        finally:
            for wrapper, execution_id in self.items:
                wrapper.release_restore_decoder(execution_id)

    def set_chunk_timing(self, index, *, h3_render_seconds, gemma_seconds,
                         gemma_preproduction_seconds, chunk_total_seconds):
        for wrapper, execution_id in self.items:
            wrapper.set_chunk_timing(
                execution_id,
                index,
                h3_render_seconds=h3_render_seconds,
                gemma_seconds=gemma_seconds,
                gemma_preproduction_seconds=gemma_preproduction_seconds,
                chunk_total_seconds=chunk_total_seconds,
            )

    def finalize_chunk(self, index, frames, output_start, output_end, *,
                       audio_waveform=None, audio_sample_rate=None,
                       gemma_detailed_description=None, gemma_retention_analysis=None):
        for wrapper, execution_id in self.items:
            wrapper.finalize_chunk(
                execution_id,
                index,
                frames,
                output_start,
                output_end,
                audio_waveform=audio_waveform,
                audio_sample_rate=audio_sample_rate,
                gemma_detailed_description=gemma_detailed_description,
                gemma_retention_analysis=gemma_retention_analysis,
            )

    def replace_audio_tail(self, index, waveform, sample_rate):
        """Retroactively install a generated overlap before ``index``."""
        for wrapper, execution_id in self.items:
            wrapper.replace_audio_tail(execution_id, index, waveform, sample_rate)

    def replace_audio_timeline(self, waveform, sample_rate, ranges, fps):
        """Publish slices of the final continuous audio decode to existing chunks."""
        for wrapper, execution_id in self.items:
            wrapper.replace_audio_timeline(execution_id, waveform, sample_rate, ranges, fps)

    def publish_audio_first(self, waveform, sample_rate):
        """Make the complete audio timeline playable while the preview is black."""
        for wrapper, execution_id in self.items:
            wrapper.publish_audio_first(execution_id, waveform, sample_rate)

    def publish_chunk_audio_first(self, index, waveform, sample_rate, output_start, output_end):
        """Publish a teacher audio segment before its video chunk starts."""
        for wrapper, execution_id in self.items:
            wrapper.publish_chunk_audio_first(execution_id, index, waveform, sample_rate, output_start, output_end)

    def replace_video_tail(self, index, frames, output_start, output_end, *,
                           gemma_detailed_description=None, gemma_retention_analysis=None):
        """Re-publish one finalized chunk after its decoded tail is replaced."""
        for wrapper, execution_id in self.items:
            wrapper.finalize_chunk(
                execution_id, index, frames, output_start, output_end,
                gemma_detailed_description=gemma_detailed_description,
                gemma_retention_analysis=gemma_retention_analysis,
            )

    def clear_chunk(self):
        for wrapper, execution_id in self.items:
            wrapper.clear_chunk(execution_id)

    def close(self):
        for wrapper, execution_id in self.items:
            wrapper.finish(execution_id)


def begin_preview_execution(model_patcher, chunk_ranges, shot_ranges=(), reusing_cached_chunks=False,
                            cached_chunk_count=0, reused_chunk_numbers=()):
    wrappers = model_patcher.get_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, PREVIEW_WRAPPER_KEY)
    return _PreviewExecution(
        wrappers,
        chunk_ranges,
        shot_ranges,
        reusing_cached_chunks=reusing_cached_chunks,
        cached_chunk_count=cached_chunk_count,
        reused_chunk_numbers=reused_chunk_numbers,
    ) if wrappers else None


class _AccumulatedPreviewWrapper:
    def __init__(self, node_id, max_resolution, quality, fps, frame_stride, tiny_vae):
        self.node_id = str(node_id) if node_id is not None else None
        self.max_resolution = max_resolution
        self.quality = quality
        self.fps = fps
        self.frame_stride = frame_stride
        self.tiny_vae_name = tiny_vae
        self.execution_id = 0
        self.chunk_count = 0
        self.current_chunk = None
        self.current_step = 0
        self.decoder = None
        self.decoder_failed = False
        self.decoder_oom = False
        # Host-side fallback: one decoder copy, one decode at a time, and one
        # finished result waiting to be shown by a later step.
        self.cpu_decoder = None
        self.cpu_decoder_failed = False
        self.cpu_job = None
        self.cpu_result = None
        self.cpu_lock = threading.Lock()
        self.started_at = None
        self.started_at_ms = None
        self.final_audio = {}
        self.final_audio_rates = {}
        self.live_subchunks = {}

    def _elapsed_ms(self):
        return None if self.started_at is None else (time.perf_counter() - self.started_at) * 1000.0

    def begin(self, chunk_ranges, shot_ranges=(), reusing_cached_chunks=False,
              cached_chunk_count=0, reused_chunk_numbers=()):
        """Start a render with an ordered ID shared across wrapper instances."""
        global _PREVIEW_EXECUTION_ID
        # Microseconds fit JavaScript's safe integers and survive server restarts.
        # ponytail: assumes the system clock does not jump backward across restarts;
        # explicit Reconnect can adopt the server snapshot if that ever happens.
        with _PREVIEW_CACHE_LOCK:
            _PREVIEW_EXECUTION_ID = max(time.time_ns() // 1000, _PREVIEW_EXECUTION_ID + 1)
            self.execution_id = _PREVIEW_EXECUTION_ID
            # An annotation describes one rendered video, so a new execution
            # starts clean instead of inheriting the previous video's label.
            if self.node_id is not None:
                _PREVIEW_ANNOTATIONS.pop(self.node_id, None)
        if isinstance(chunk_ranges, int):
            chunk_ranges = [{"chunk": index + 1} for index in range(chunk_ranges)]
        chunk_ranges = [dict(item) for item in chunk_ranges]
        shot_ranges = [dict(item) for item in shot_ranges]
        self.chunk_count = len(chunk_ranges)
        self.current_chunk = None
        self.decoder = None
        self.decoder_failed = False
        self.started_at = time.perf_counter()
        # Wall time survives browser reconnects, unlike perf_counter's local value.
        self.started_at_ms = int(time.time() * 1000.0)
        self.final_audio = {}
        self.final_audio_rates = {}
        self.live_subchunks = {}
        _send({
            "node_id": self.node_id,
            "action": "reset",
            "execution": self.execution_id,
            "chunk_count": self.chunk_count,
            "chunk_ranges": chunk_ranges,
            "shot_ranges": shot_ranges,
            "reusing_cached_chunks": bool(reusing_cached_chunks),
            "cached_chunk_count": max(0, min(int(cached_chunk_count), self.chunk_count)),
            "reused_chunk_numbers": [
                number for number in (int(value) for value in reused_chunk_numbers)
                if 1 <= number <= self.chunk_count
            ],
            "total_frames": max((int(item.get("end", -1)) for item in chunk_ranges), default=-1) + 1,
            "fps": self.fps,
            "elapsed_ms": 0.0,
            "started_at_ms": self.started_at_ms,
            "phase": "Preparing sampler",
            "annotation": _preview_annotation(self.node_id),
        })
        return self.execution_id

    def set_phase(self, execution_id, phase, *, chunk=None, audio_step_ms=None, layer_step_ms=None, layer_fraction=None, layer_eta_ms=None):
        if execution_id != self.execution_id:
            return
        payload = {
            "node_id": self.node_id,
            "action": "phase",
            "execution": execution_id,
            "phase": str(phase),
            "elapsed_ms": self._elapsed_ms(),
        }
        if chunk is not None:
            payload["chunk"] = int(chunk)
        if audio_step_ms is not None:
            payload["audio_step_ms"] = float(audio_step_ms)
        if layer_step_ms is not None:
            payload["layer_step_ms"] = float(layer_step_ms)
        if layer_fraction is not None:
            payload["layer_fraction"] = float(layer_fraction)
        if layer_eta_ms is not None:
            payload["layer_eta_ms"] = float(layer_eta_ms)
        _send(payload)

    def set_chunk(self, execution_id, index, sampled_start, sampled_end, output_start, output_end, trim_steps,
                  gemma_detailed_description=None, gemma_retention_analysis=None, h3_prompt=None):
        if execution_id == self.execution_id:
            self.current_chunk = {
                "index": index,
                "sampled_start": sampled_start,
                "sampled_end": sampled_end,
                "output_start": output_start,
                "output_end": output_end,
                "trim_steps": trim_steps,
            }
            metadata = {
                "node_id": self.node_id,
                "action": "chunk_metadata",
                "execution": execution_id,
                "chunk": index,
            }
            if isinstance(gemma_detailed_description, str) and gemma_detailed_description.strip():
                description = gemma_detailed_description.strip()
                self.current_chunk["gemma_detailed_description"] = description
                metadata["gemma_detailed_description"] = description
            if isinstance(gemma_retention_analysis, str) and gemma_retention_analysis.strip():
                retention_analysis = gemma_retention_analysis.strip()
                self.current_chunk["gemma_retention_analysis"] = retention_analysis
                metadata["gemma_retention_analysis"] = retention_analysis
            if isinstance(h3_prompt, str) and h3_prompt.strip():
                prompt = h3_prompt.strip()
                self.current_chunk["h3_prompt"] = prompt
                metadata["h3_prompt"] = prompt
            if len(metadata) > 4:
                _send(metadata)

    def clear_chunk(self, execution_id):
        if execution_id == self.execution_id:
            self.current_chunk = None

    def restore_chunk(self, execution_id, *, index, video, sampled_start, sampled_end,
                      output_start, output_end, trim_steps, latent_format,
                      gemma_detailed_description=None, gemma_retention_analysis=None,
                      h3_prompt=None):
        """Publish a cached completed latent as an ordinary playable chunk."""
        if execution_id != self.execution_id:
            return
        try:
            if not isinstance(video, torch.Tensor) or video.ndim != 5:
                raise ValueError("cached replay video must be a [B,C,T,H,W] tensor")
            indices, durations, frame_numbers = _frame_selection(
                int(video.shape[2]),
                int(trim_steps),
                self.frame_stride,
                self.fps,
                output_start,
            )
            decoder = self._decoder()
            previewer_name = f"Tiny VAE: {self.tiny_vae_name} (replay restore)" if decoder is not None else "Latent2RGB (replay restore)"
            if decoder is not None and decoder.latent_channels != int(video.shape[1]):
                logging.warning(
                    "HR Endless Sampler preview ignored '%s' while restoring replay Chunk %d: "
                    "it expects %d latent channels, but the cached video has %d.",
                    self.tiny_vae_name,
                    index + 1,
                    decoder.latent_channels,
                    int(video.shape[1]),
                )
                self.decoder = None
                self.decoder_failed = True
                decoder = None
                previewer_name = "Latent2RGB (replay restore)"
            if decoder is not None:
                try:
                    frames = _tiny_frames(video, decoder, indices, self.max_resolution)
                except Exception as error:
                    logging.warning(
                        "HR Endless Sampler tiny VAE replay restore failed for Chunk %d; "
                        "using Latent2RGB: %s",
                        index + 1,
                        error,
                    )
                    self.decoder = None
                    self.decoder_failed = True
                    frames = _latent_rgb_frames(video, latent_format, indices, self.max_resolution)
                    previewer_name = "Latent2RGB (replay restore; tiny VAE failed)"
            else:
                frames = _latent_rgb_frames(video, latent_format, indices, self.max_resolution)
            if not frames:
                raise ValueError("the active latent format cannot decode cached replay preview frames")
            encoded, frame_durations = _encode_frame_group(frames, durations, self.quality)
            if not encoded:
                raise ValueError("cached replay preview encoded no frames")
            payload = {
                "node_id": self.node_id,
                "action": "chunk",
                "execution": execution_id,
                "chunk": int(index),
                "chunk_count": self.chunk_count,
                "step": 0,
                "steps": 0,
                "sampled_start": int(sampled_start),
                "sampled_end": int(sampled_end),
                "output_start": int(output_start),
                "output_end": int(output_end),
                "frame_numbers": frame_numbers,
                "duration_ms": sum(durations),
                "frame_durations_ms": frame_durations,
                "width": frames[0].width,
                "height": frames[0].height,
                "fps": self.fps,
                "previewer": previewer_name,
                "elapsed_ms": self._elapsed_ms(),
                "frames": encoded,
            }
            if isinstance(gemma_detailed_description, str) and gemma_detailed_description.strip():
                payload["gemma_detailed_description"] = gemma_detailed_description.strip()
            if isinstance(gemma_retention_analysis, str) and gemma_retention_analysis.strip():
                payload["gemma_retention_analysis"] = gemma_retention_analysis.strip()
            if isinstance(h3_prompt, str) and h3_prompt.strip():
                payload["h3_prompt"] = h3_prompt.strip()
            _send(payload)
        except Exception as error:
            logging.warning(
                "HR Endless Sampler could not restore cached preview Chunk %d; "
                "sampling will continue: %s",
                index + 1,
                error,
            )

    def release_restore_decoder(self, execution_id):
        if execution_id == self.execution_id:
            # A replay restore happens before Gemma/Qwen/H3 preparation. Do not
            # keep an unmanaged tiny-decoder CUDA allocation across that work;
            # live sampling can load it again when its first callback arrives.
            self.decoder = None

    def set_chunk_timing(self, execution_id, index, *, h3_render_seconds, gemma_seconds,
                         gemma_preproduction_seconds, chunk_total_seconds):
        if execution_id != self.execution_id:
            return
        _send({
            "node_id": self.node_id,
            "action": "chunk_metadata",
            "execution": execution_id,
            "chunk": index,
            "h3_render_seconds": float(h3_render_seconds),
            "gemma_seconds": float(gemma_seconds),
            "gemma_preproduction_seconds": float(gemma_preproduction_seconds),
            "chunk_total_seconds": float(chunk_total_seconds),
        })

    def finalize_chunk(self, execution_id, index, frames, output_start, output_end, *,
                       audio_waveform=None, audio_sample_rate=None,
                       gemma_detailed_description=None, gemma_retention_analysis=None):
        """Atomically replace a latent preview group with every final VAE frame."""
        if execution_id != self.execution_id:
            return
        try:
            if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or not frames.shape[0]:
                raise ValueError("final video VAE frames must have shape [T,H,W,C]")
            expected_frames = max(0, int(output_end) - int(output_start) + 1)
            if expected_frames and int(frames.shape[0]) != expected_frames:
                logging.warning(
                    "HR Endless Sampler final preview Chunk %d decoded %d frames for a %d-frame output range; "
                    "publishing the available intersection.",
                    int(index) + 1,
                    int(frames.shape[0]),
                    expected_frames,
                )
            frame_count = min(int(frames.shape[0]), expected_frames or int(frames.shape[0]))
            frames = frames[:frame_count].detach().to(device="cpu", dtype=torch.float32)
            durations = _exact_frame_durations(frame_count, self.fps)
            images = [_tensor_image(frame, self.max_resolution) for frame in frames]
            encoded, frame_durations = _encode_frame_group(images, durations, self.quality)
            if not encoded:
                raise ValueError("final video VAE preview encoded no frames")

            payload = {
                "node_id": self.node_id,
                "action": "chunk_final",
                "execution": execution_id,
                "chunk": int(index),
                "chunk_count": self.chunk_count,
                "step": 0,
                "steps": 0,
                "output_start": int(output_start),
                "output_end": int(output_start) + frame_count - 1,
                "frame_numbers": list(range(int(output_start), int(output_start) + frame_count)),
                "duration_ms": sum(durations),
                "frame_durations_ms": frame_durations,
                "width": images[0].width,
                "height": images[0].height,
                "fps": self.fps,
                "previewer": "Full VAE (final)",
                "finalized": True,
                "elapsed_ms": self._elapsed_ms(),
                "frames": encoded,
            }
            if audio_waveform is not None and audio_sample_rate is not None:
                stored_audio = audio_waveform.detach().to(device="cpu", dtype=torch.float32).clone()
                self.final_audio[int(index)] = stored_audio
                self.final_audio_rates[int(index)] = int(audio_sample_rate)
                payload["audio"] = _encode_audio_wav(audio_waveform, audio_sample_rate)
                payload["audio_mime"] = "audio/wav"
                payload["audio_sample_rate"] = int(audio_sample_rate)
            elif int(index) in self.final_audio:
                # A final output-only color pass replaces image frames after
                # audio has already been finalized. Re-publish that existing
                # chunk audio so the browser does not lose synchronization.
                stored_audio = self.final_audio[int(index)]
                stored_rate = self.final_audio_rates[int(index)]
                payload["audio"] = _encode_audio_wav(stored_audio, stored_rate)
                payload["audio_mime"] = "audio/wav"
                payload["audio_sample_rate"] = stored_rate
            if isinstance(gemma_detailed_description, str) and gemma_detailed_description.strip():
                payload["gemma_detailed_description"] = gemma_detailed_description.strip()
            if isinstance(gemma_retention_analysis, str) and gemma_retention_analysis.strip():
                payload["gemma_retention_analysis"] = gemma_retention_analysis.strip()
            _send(payload)
        except Exception as error:
            logging.warning(
                "HR Endless Sampler could not publish final VAE preview Chunk %d; "
                "keeping its last latent preview: %s",
                int(index) + 1,
                error,
            )

    def replace_audio_timeline(self, execution_id, waveform, sample_rate, ranges, fps):
        """Replace each group's provisional audio using global sample boundaries."""
        if execution_id != self.execution_id:
            return
        for index, chunk in enumerate(ranges):
            # Round absolute boundaries, never accumulate per-group rounding errors.
            start = round(int(chunk["start"]) * sample_rate / float(fps))
            end = round((int(chunk["end"]) + 1) * sample_rate / float(fps))
            audio = waveform[..., start:end].detach().to(device="cpu", dtype=torch.float32).clone()
            self.final_audio[index] = audio
            self.final_audio_rates[index] = int(sample_rate)
            _send({
                "node_id": self.node_id,
                "action": "chunk_audio_update",
                "execution": execution_id,
                "chunk": index,
                "audio": _encode_audio_wav(audio, sample_rate),
                "audio_mime": "audio/wav",
                "audio_sample_rate": int(sample_rate),
            })

    def publish_audio_first(self, execution_id, waveform, sample_rate):
        """Publish the complete decoded teacher audio before any video frames."""
        if execution_id != self.execution_id:
            return
        _send({
            "node_id": self.node_id,
            "action": "audio_first",
            "execution": execution_id,
            "audio": _encode_audio_wav(waveform, sample_rate),
            "audio_mime": "audio/wav",
            "audio_sample_rate": int(sample_rate),
            "fps": self.fps,
            "elapsed_ms": self._elapsed_ms(),
        })

    def publish_chunk_audio_first(self, execution_id, index, waveform, sample_rate, output_start, output_end):
        """Publish one decoded teacher segment before its video chunk starts."""
        if execution_id != self.execution_id:
            return
        _send({
            "node_id": self.node_id,
            "action": "chunk_audio_first",
            "execution": execution_id,
            "chunk": int(index),
            "output_start": int(output_start),
            "output_end": int(output_end),
            "fps": self.fps,
            "audio": _encode_audio_wav(waveform, sample_rate),
            "audio_mime": "audio/wav",
            "audio_sample_rate": int(sample_rate),
            "elapsed_ms": self._elapsed_ms(),
        })

    def replace_audio_tail(self, execution_id, index, waveform, sample_rate):
        """Replace finalized preview audio immediately before one chunk.

        Masked AV sampling owns the generated overlap retroactively: it
        replaces the tail of previously accumulated audio and is then trimmed
        from the new chunk. Browser preview groups must mirror that ownership
        instead of dropping the overlap from both sides of the visible seam.
        """
        if execution_id != self.execution_id:
            return
        try:
            replacement = waveform.detach().to(device="cpu", dtype=torch.float32)
            if replacement.ndim != 3 or not replacement.shape[-1]:
                return
            sample_rate = int(sample_rate)
            remaining = int(replacement.shape[-1])
            available = sum(
                int(self.final_audio[chunk_index].shape[-1])
                for chunk_index in range(int(index))
                if chunk_index in self.final_audio
                and self.final_audio_rates.get(chunk_index) == sample_rate
            )
            if available < remaining:
                raise ValueError(
                    f"preview has only {available} prior audio samples for a {remaining}-sample overlap"
                )
            source_end = remaining
            changed = []
            for chunk_index in range(int(index) - 1, -1, -1):
                target = self.final_audio.get(chunk_index)
                if target is None:
                    continue
                if self.final_audio_rates.get(chunk_index) != sample_rate:
                    raise ValueError("preview audio sample rate changed between chunks")
                if target.shape[:-1] != replacement.shape[:-1]:
                    raise ValueError("preview audio channel layout changed between chunks")
                take = min(int(target.shape[-1]), remaining)
                source_start = source_end - take
                updated = target.clone()
                updated[..., -take:] = replacement[..., source_start:source_end]
                self.final_audio[chunk_index] = updated
                changed.append(chunk_index)
                remaining -= take
                source_end = source_start
                if remaining == 0:
                    break

            for chunk_index in reversed(changed):
                _send({
                    "node_id": self.node_id,
                    "action": "chunk_audio_update",
                    "execution": execution_id,
                    "chunk": chunk_index,
                    "audio": _encode_audio_wav(self.final_audio[chunk_index], sample_rate),
                    "audio_mime": "audio/wav",
                    "audio_sample_rate": sample_rate,
                })
        except Exception as error:
            logging.warning(
                "HR Endless Sampler could not update finalized preview audio before Chunk %d: %s",
                int(index) + 1,
                error,
            )

    def finish(self, execution_id):
        if execution_id != self.execution_id:
            return
        _send({
            "node_id": self.node_id,
            "action": "complete",
            "execution": execution_id,
            "chunk_count": self.chunk_count,
            "elapsed_ms": self._elapsed_ms(),
        })
        self.current_chunk = None
        self.decoder = None
        self.final_audio = {}
        self.final_audio_rates = {}
        self.started_at = None

    def _decoder(self):
        if self.tiny_vae_name == "none" or self.decoder_failed:
            return None
        if self.decoder_oom:
            # An allocation failure is not a permanent verdict: every sub-chunk
            # starts from the sampler's released baseline, so try the card again.
            self.decoder_oom = False
            self.decoder = None
        if self.decoder is None:
            try:
                self.decoder = _TinyDecoder(self.tiny_vae_name)
                logging.info(f"HR Endless Sampler preview is using tiny VAE '{self.tiny_vae_name}'.")
            except Exception as error:
                logging.warning(f"HR Endless Sampler preview could not load '{self.tiny_vae_name}', using Latent2RGB: {error}")
                self.decoder_failed = True
        return self.decoder

    def _cpu_decoder(self):
        """Load the host-side copy the fallback uses, at most once per render."""
        if self.cpu_decoder is not None or self.cpu_decoder_failed:
            return self.cpu_decoder
        try:
            self.cpu_decoder = _TinyDecoder(self.tiny_vae_name, device="cpu")
        except Exception as error:
            logging.warning(f"HR Endless Sampler CPU tiny VAE fallback could not load '{self.tiny_vae_name}': {error}")
            self.cpu_decoder_failed = True
        return self.cpu_decoder

    def _take_cpu_frames(self, key):
        """Collect one finished background decode, if it belongs to this step."""
        with self.cpu_lock:
            result = self.cpu_result
            self.cpu_result = None
        if result is None or result[0] != key:
            return None
        return result[1], result[2], result[3]

    def _queue_cpu_frames(self, video, indices, durations, frame_numbers, key):
        """Decode one tight step's frames on the host, so the render never waits."""
        with self.cpu_lock:
            if self.cpu_job or self.cpu_decoder_failed:
                return
            latents = [video[0, :, index].detach().to(device="cpu", dtype=torch.float32, copy=True) for index in indices]
            job = threading.Thread(target=self._cpu_decode_job, args=(latents, durations, frame_numbers, key), daemon=True)
            self.cpu_job = job
        job.start()

    def _cpu_decode_job(self, latents, durations, frame_numbers, key):
        """Decode frames off the sampler's critical path and publish them for a later step."""
        frames = []
        decoder = self._cpu_decoder()
        if decoder is not None:
            # Keep the fallback from competing with the sampler's own CPU work.
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(CPU_FALLBACK_THREADS)
            try:
                for latent in latents:
                    frames.append(_tensor_image(decoder.decode_frame(latent.unsqueeze(0)), self.max_resolution))
            except Exception as error:
                logging.warning(f"HR Endless Sampler CPU tiny VAE fallback failed: {error}")
                frames = []
            finally:
                torch.set_num_threads(previous_threads)
        with self.cpu_lock:
            self.cpu_result = (key, frames, durations, frame_numbers) if frames else None
            self.cpu_job = None

    def merge_subchunk_preview(self, payload):
        """Replace only the current phase's frames and retain earlier phase previews."""
        if "subchunk_start" not in payload:
            return payload
        pieces = self.live_subchunks.setdefault(payload["chunk"], {})
        pieces[payload["subchunk_start"]] = payload
        ordered = [pieces[start] for start in sorted(pieces)]
        merged = dict(payload)
        for key in ("frames", "frame_durations_ms", "frame_numbers"):
            merged[key] = [value for part in ordered for value in part[key]]
        merged["output_start"] = ordered[0]["output_start"]
        merged["output_end"] = ordered[-1]["output_end"]
        merged["duration_ms"] = sum(merged["frame_durations_ms"])
        return merged

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes):
        standalone_execution = None
        chunk = self.current_chunk
        if chunk is None:
            # Standalone ComfyUI samplers (e.g. SamplerCustomAdvanced with HR Endless Chunk per Layer Patch)
            # do not call begin_preview_execution(), so auto-open a single-video preview session from the latent.
            sample_source = latent_image if isinstance(latent_image, torch.Tensor) else noise
            video_probe = _packed_video(sample_source, latent_shapes) if isinstance(sample_source, torch.Tensor) else None
            if video_probe is None or video_probe.ndim != 5 or int(video_probe.shape[2]) <= 0:
                return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
            total_frames = sum(FRAME_PER_TOKEN[pos % len(FRAME_PER_TOKEN)] for pos in range(int(video_probe.shape[2])))
            end_frame = max(0, total_frames - 1)
            standalone_execution = self.begin([{"chunk": 1, "start": 0, "end": end_frame}])
            self.set_chunk(standalone_execution, 0, sampled_start=0, sampled_end=end_frame, output_start=0, output_end=end_frame, trim_steps=0)
            chunk = self.current_chunk

        model_patcher = executor.class_obj.model_patcher
        latent_format = model_patcher.model.latent_format
        encoder = _LatestEncoder()
        original_callback = callback
        execution_id = self.execution_id
        chunk_index = chunk["index"]
        sigmas_list = sigmas.detach().cpu().tolist() if sigmas is not None else []
        decoder = self._decoder()
        previewer_name = f"Tiny VAE: {self.tiny_vae_name}" if decoder is not None else "Latent2RGB"
        if decoder is not None and latent_shapes and decoder.latent_channels != int(latent_shapes[0][1]):
            logging.warning(
                f"HR Endless Sampler preview ignored '{self.tiny_vae_name}': it expects {decoder.latent_channels} "
                f"latent channels, but the video latent has {latent_shapes[0][1]}."
            )
            self.decoder = None
            self.decoder_failed = True
            decoder = None
            previewer_name = "Latent2RGB"

        initial_signature = None
        try:
            if sigmas is not None and len(sigmas) > 0:
                sigma = sigmas[0].to(noise.device) if hasattr(sigmas[0], "to") else sigmas[0]
                initial_signature = _latent_signature(_packed_video(noise * sigma, latent_shapes))
        except Exception as error:
            logging.warning(f"HR Endless Sampler preview could not initialize the latent-change graph: {error}")
        timing = {"last_time": time.perf_counter(), "step_ms": [], "signature": initial_signature}
        self.current_step = 0
        _send({
            "node_id": self.node_id,
            "action": "sample_start",
            "subchunk": chunk.get("subchunk"),
            "execution": execution_id,
            "chunk": chunk_index,
            "chunk_count": self.chunk_count,
            "steps": max(0, len(sigmas_list) - 1),
            "sigmas": sigmas_list,
            "fps": self.fps,
            "previewer": previewer_name,
            "elapsed_ms": self._elapsed_ms(),
        })

        def preview_callback(step, x0, x, callback_total):
            nonlocal decoder, previewer_name
            self.current_step = int(step) + 1
            try:
                video = _packed_video(x0, latent_shapes)
                if video.ndim == 5:
                    now = time.perf_counter()
                    step_ms = (now - timing["last_time"]) * 1000.0
                    timing["last_time"] = now
                    timing["step_ms"].append(step_ms)
                    if len(timing["step_ms"]) > 8:
                        timing["step_ms"].pop(0)
                    average_step_ms = sum(timing["step_ms"]) / len(timing["step_ms"])

                    signature = _latent_signature(video)
                    previous_signature = timing["signature"]
                    timing["signature"] = signature
                    delta = None
                    if previous_signature is not None and previous_signature.shape == signature.shape:
                        difference = signature - previous_signature
                        delta = (difference.norm() / max(1, difference.numel()) ** 0.5).item()

                    _send({
                        "node_id": self.node_id,
                        "action": "progress",
                        "subchunk": chunk.get("subchunk"),
                        "execution": execution_id,
                        "chunk": chunk_index,
                        "chunk_count": self.chunk_count,
                        "step": step + 1,
                        "steps": callback_total,
                        "sigmas": sigmas_list,
                        "sigma": sigmas_list[step] if 0 <= step < len(sigmas_list) else None,
                        "delta": delta,
                        "step_ms": step_ms,
                        "avg_step_ms": average_step_ms,
                        "fps": self.fps,
                        "previewer": previewer_name,
                        "elapsed_ms": self._elapsed_ms(),
                    })

                    indices, durations, frame_numbers = _frame_selection(
                        video.shape[2],
                        chunk["trim_steps"],
                        self.frame_stride,
                        self.fps,
                        chunk.get("subchunk_start", chunk["output_start"]),
                        chunk.get("temporal_offset", 0),
                    )
                    cpu_frames = self._take_cpu_frames(chunk_index) if decoder is None else None
                    if cpu_frames is not None:
                        frames, durations, frame_numbers = cpu_frames
                        previewer_name = "Tiny VAE (CPU fallback)"
                    elif decoder is not None:
                        try:
                            frames = _tiny_frames(video, decoder, indices, self.max_resolution)
                        except Exception as error:
                            logging.warning(f"HR Endless Sampler tiny VAE preview failed, using Latent2RGB: {error}")
                            # An allocation failure lasts until the next sub-chunk
                            # releases the card again; it is not a verdict on the run.
                            self.decoder = None
                            self.decoder_oom = True
                            decoder = None
                            previewer_name = "Latent2RGB (tiny VAE failed)"
                            frames = _latent_rgb_frames(video, latent_format, indices, self.max_resolution)
                    else:
                        frames = _latent_rgb_frames(video, latent_format, indices, self.max_resolution)
                    # While the card is too full for the device decode, spend one
                    # host-side decode per sub-chunk: on its last step, so the work
                    # has the rest of the phase to finish without blocking anything.
                    if decoder is None and not self.cpu_decoder_failed and step + 1 >= callback_total:
                        cpu_indices, cpu_durations, cpu_numbers = _frame_selection(
                            video.shape[2],
                            chunk["trim_steps"],
                            self.frame_stride * CPU_FALLBACK_FRAME_STRIDE,
                            self.fps,
                            chunk.get("subchunk_start", chunk["output_start"]),
                            chunk.get("temporal_offset", 0),
                        )
                        self._queue_cpu_frames(video, cpu_indices, cpu_durations, cpu_numbers, chunk_index)
                    if frames:
                        payload = {
                            "node_id": self.node_id,
                            "action": "chunk",
                            "subchunk": chunk.get("subchunk"),
                            "execution": execution_id,
                            "chunk": chunk_index,
                            "chunk_count": self.chunk_count,
                            "step": step + 1,
                            "steps": callback_total,
                            "sigmas": sigmas_list,
                            "sampled_start": chunk["sampled_start"],
                            "sampled_end": chunk["sampled_end"],
                            "output_start": chunk.get("subchunk_start", chunk["output_start"]),
                            "output_end": chunk.get("subchunk_end", chunk["output_end"]),
                            "frame_numbers": frame_numbers,
                            "duration_ms": sum(durations),
                            "width": frames[0].width,
                            "height": frames[0].height,
                            "fps": self.fps,
                            "previewer": previewer_name,
                            "elapsed_ms": self._elapsed_ms(),
                        }
                        if "subchunk_start" in chunk:
                            payload["subchunk_start"] = chunk["subchunk_start"]
                        if chunk.get("gemma_detailed_description"):
                            payload["gemma_detailed_description"] = chunk["gemma_detailed_description"]
                        if chunk.get("gemma_retention_analysis"):
                            payload["gemma_retention_analysis"] = chunk["gemma_retention_analysis"]

                        def encode_and_send(frames=frames, durations=durations, payload=payload):
                            encoded, frame_durations = _encode_frame_group(frames, durations, self.quality)
                            if encoded:
                                payload["frames"] = encoded
                                payload["frame_durations_ms"] = frame_durations
                                _send(self.merge_subchunk_preview(payload))

                        encoder.submit(encode_and_send)
            except Exception as error:
                logging.warning(f"HR Endless Sampler preview failed for chunk {chunk_index + 1}: {error}")
            if original_callback is not None:
                original_callback(step, x0, x, callback_total)

        try:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, preview_callback, disable_pbar, seed, latent_shapes=latent_shapes)
        finally:
            encoder.close()
            if standalone_execution is not None:
                self.finish(standalone_execution)


class HREndlessSamplerPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HREndlessSamplerPreview",
            display_name="HR Endless Sampler Preview",
            category="model/sampling/custom",
            description="Accumulates live previews across HR Endless Sampler chunks.",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("max_resolution", default=0, min=0, max=8192, step=8,
                             tooltip="Maximum preview side in pixels. 0 keeps the decoder's native output resolution."),
                io.Int.Input("quality", default=75, min=30, max=100, step=1,
                             tooltip="WebP quality for each preview still. 100 switches to lossless WebP (bit-exact, and usually smaller than lossy 100 on smooth video)."),
                io.Float.Input("fps", default=24.0, min=1.0, step=1.0,
                               tooltip="Preview playback FPS. The browser applies changes immediately while a preview is playing."),
                io.Int.Input("frame_stride", default=1, min=1, max=16, step=1,
                             tooltip="Preview every Nth H3 latent frame while preserving its playback duration."),
                io.Combo.Input("tiny_vae", options=["none"] + folder_paths.get_filename_list("vae_approx"), default="none",
                               tooltip="Optional compatible 24-channel decoder such as taeh3.safetensors. None uses Latent2RGB."),
            ],
            outputs=[io.Model.Output()],
            hidden=[io.Hidden.unique_id],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, max_resolution, quality, fps, frame_stride, tiny_vae="none"):
        patched = model.clone()
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            PREVIEW_WRAPPER_KEY,
            _AccumulatedPreviewWrapper(cls.hidden.unique_id, max_resolution, quality, fps, frame_stride, tiny_vae),
        )
        return io.NodeOutput(patched)


def build_teacher_audio_preview_snapshot(node_id, payload, *, fps):
    """Rebuild a dormant player from the last TaoMate render's stored audio.

    A TaoMate render keeps no video frames by design, so the restored groups carry
    each chunk's prompt, subtitle and decoded audio and no frames. The sequence of
    cached actions mirrors what the live audio-first pass publishes, which is what
    the player already knows how to consume after a reconnect.
    """
    preview = payload.get("preview") if isinstance(payload, dict) else None
    chunks = preview.get("chunks") if isinstance(preview, dict) else None
    observations = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(chunks, list) or not chunks or not isinstance(observations, list):
        return None
    # The plan is longer than the settled prefix, and only the settled chunks have
    # decoded audio to publish.
    settled_count = sum(1 for chunk in chunks if chunk.get("settled") is not False)
    if len(observations) < settled_count:
        return None
    resolved_fps = max(0.001, float(fps))
    ranges = []
    for chunk in chunks:
        start = int(chunk.get("start", 0))
        end = int(chunk.get("end", start))
        range_item = {
            "start": start,
            "end": end,
            "subtitle": str(chunk.get("subtitle") or ""),
            # Each stage's own text, and whether that stage has run: a restored page must show the
            # same two texts the live panel showed, never one of them standing in for the other.
            "h3_prompt": str(chunk.get("h3_prompt") or ""),
            "h3_prompt_planned": bool(chunk.get("h3_prompt_planned")),
            "audio_teacher_prompt": str(chunk.get("audio_teacher_prompt") or chunk.get("prompt") or ""),
            "audio_teacher_prompt_planned": bool(chunk.get("audio_teacher_prompt_planned")),
        }
        # Every prompt this chunk's teacher audio was sampled with, so Ctrl-hover
        # still names the retries after a refresh or a restart.
        attempts = [str(item).strip() for item in (chunk.get("attempts") or ()) if str(item).strip()]
        if attempts:
            range_item["audio_teacher_attempts"] = attempts
        # A payload written before the rename holds the same hearings under the retry name.
        heard = [str(item or "").strip() for item in (chunk.get("attempt_transcripts") or chunk.get("retry_transcripts") or ())]
        if any(heard):
            range_item["audio_teacher_attempt_transcripts"] = heard
        # What each sub-chunk is prompted with where it departs from the chunk's own text, for the
        # Ctrl+Shift view and for a refreshed page that rebuilds these ranges from the snapshot.
        written = chunk.get("subchunk_prompts")
        if isinstance(written, dict) and written:
            range_item["subchunk_prompts"] = {str(key): str(value) for key, value in written.items()}
        # The sub-chunks prompted without the dialogue, for the Ctrl+Shift view.
        silent_numbers = [int(number) for number in (chunk.get("subchunk_silent_numbers") or ())]
        if silent_numbers:
            range_item["subchunk_silent_numbers"] = silent_numbers
            range_item["subchunk_silent_prompt"] = str(chunk.get("subchunk_silent_prompt") or "")
        # What each sub-chunk's slice of the take heard, for the Ctrl+Shift view.
        subchunk_transcripts = [str(item or "").strip() for item in (chunk.get("subchunk_transcripts") or ())]
        if any(subchunk_transcripts):
            range_item["subchunk_transcripts"] = subchunk_transcripts
        ranges.append(range_item)
    total_frames = max((item["end"] for item in ranges), default=-1) + 1
    _cache_payload({
        "node_id": str(node_id),
        "action": "reset",
        "execution": 0,
        "chunk_count": len(ranges),
        "chunk_ranges": ranges,
        "shot_ranges": [],
        "reusing_cached_chunks": settled_count > 0,
        "cached_chunk_count": settled_count,
        "reused_chunk_numbers": list(range(1, settled_count + 1)),
        "total_frames": total_frames,
        "fps": resolved_fps,
        "elapsed_ms": 0.0,
        "phase": "Restored the last TaoMate render audio",
    })
    for index, chunk in enumerate(chunks):
        # A chunk the pass has not reached yet keeps its slot in the timeline but
        # has no audio to publish, exactly as it looks during the live pass.
        if chunk.get("settled") is False:
            continue
        if index >= len(observations):
            continue
        waveform, sample_rate = observations[index]
        if not isinstance(waveform, torch.Tensor) or sample_rate is None:
            continue
        _cache_payload({
            "node_id": str(node_id),
            "action": "chunk_audio_first",
            "execution": 0,
            "chunk": int(index),
            "output_start": ranges[index]["start"],
            "output_end": ranges[index]["end"],
            "fps": resolved_fps,
            "audio": _encode_audio_wav(waveform, int(sample_rate)),
            "audio_mime": "audio/wav",
            "audio_sample_rate": int(sample_rate),
            "elapsed_ms": 0.0,
        })
        _cache_payload({"node_id": str(node_id), "action": "audio_chunk_complete", "execution": 0, "chunk": int(index)})
    _cache_payload({"node_id": str(node_id), "action": "complete", "execution": 0, "elapsed_ms": 0.0})
    return _cached_snapshot(node_id)
