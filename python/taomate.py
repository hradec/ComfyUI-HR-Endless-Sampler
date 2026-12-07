"""Experimental single-device TaoMate-style H3 streaming for ComfyUI.

Implements the public TaoMate-H3 phase geometry, condition-only text attention,
clean media KV commits and first-phase latent-statistics anchoring. Persistent
KV lives on CPU: the memory ceiling is one video sink plus two AV phases for
all layers; a future GPU cache can trade VRAM for reduced transfer overhead.
The caller owns prompt encoding, output decoding and the supplied TaoMate LoRA.
"""

import contextlib
import copy
import math
import logging
import os
import re
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import torch
from tqdm.auto import tqdm
import torch.nn.functional as F

import comfy.ldm.minimax.model as h3
import comfy.model_management
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.samplers
import comfy.sampler_helpers
from comfy.k_diffusion.sampling import sample_euler
from .taomate_upstream.cache import CleanAVKVCache, KVContract, AVKV, VIDEO_TOKEN_TAG, MAIN_LAYER_NAMES, _validate_av_pair
from .taomate_upstream.attention_hook import H3StreamingAttentionHook, HookMode
from .taomate_upstream.geometry import direct_5s_plan, canonical_continuation_plan, video_temporal_position
from .taomate_upstream.denoise_schedule import select_time_shift_sigmas, DISTILLED_STATE_INDICES

# Experiment: False restores upstream condition-only attention.
TOGGLE_TAOMATE_DIVERGENCY_CONDITION_ATTENDS_CURRENT_AV = True
# Experiment: True restores prompt/reference movement at five-second boundaries.
TOGGLE_TAOMATE_DIVERGENCY_MOVE_PROMPT_REFERENCES = True
# Experiment: use near-equal phases while never ending a phase on H3's
# singleton temporal token. False keeps the upstream tail cadence.
TOGGLE_TAOMATE_EQUAL_SUB_CHUNKS = False
# Generate all clean teacher audio before starting the video pass.
TOGGLE_TAOMATE_DIVERGENCY_AUDIO_FIRST = True
# Retry one teacher-audio take when its decoded speech misses the chunk dialogue.
TOGGLE_TAOMATE_DIVERGENCY_AUDIO_TRANSCRIPT_RETRY = True
# How many extra takes the teacher may be asked for per chunk. Each one re-groups the
# dialogue further before it is sampled, and the last take is always accepted.
TAOMATE_AUDIO_TAKE_RETRIES = 2
# Deprecated test compatibility switch; node input selects the runtime codec.
TOGGLE_TAOMATE_DIVERGENCY_COMPRESS_KV = True
# NVIDIA CUDA experiment: transfer compressed bytes, decode and unshuffle on GPU.
TOGGLE_TAOMATE_DIVERGENCY_GPU_DECOMPRESS_KV = True
# Use all allowed CPU cores, respecting process affinity; 1 restores serial work.
TAOMATE_KV_CPU_WORKERS = max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
KV_CACHE_COMPRESSION_MODES = ("none", "zstd lossless", "int8", "turboquant4", "turboquant3", "turboquant2")
TURBOQUANT_BITS_BY_MODE = {"turboquant4": 4, "turboquant3": 3, "turboquant2": 2}
TURBOQUANT_LEGACY_MODE = "turboquant"
TURBOQUANT_GAUSSIAN_CENTROIDS = {
    2: (-1.5104176088, -0.4527800398, 0.4527800398, 1.5104176088),
    3: (-2.1519742685, -1.3439092613, -0.7560052489, -0.2451209529, 0.2451209529, 0.7560052489, 1.3439092613, 2.1519742685),
    4: (-2.7326368225, -2.0690571770, -1.6180378132, -1.2561836443, -0.9423401764, -0.6567588956, -0.3880170670, -0.1284042432, 0.1284042432, 0.3880170670, 0.6567588956, 0.9423401764, 1.2561836443, 1.6180378132, 2.0690571770, 2.7326368225),
}


def _canonical_kv_compression_mode(mode):
    """Map the former menu name to its explicit 4-bit codec name."""
    return "turboquant4" if mode == TURBOQUANT_LEGACY_MODE else mode


def parse_kv_remember(spec):
    """Turn "1,-2,-1" into the sub-chunk blocks a new sub-chunk attends to.

    Each entry names one committed video sub-chunk block: a positive number counts from
    the first block (1 is the very first sub-chunk, which upstream ages into a video-only
    sink), a negative one from the newest (-1 is the block just committed). Upstream's
    policy is "1,-2,-1": the sink plus the last two sub-chunks.
    """
    text = str(spec if spec is not None else "").replace(" ", "")
    entries = []
    for raw in text.split(","):
        if not raw:
            continue
        if not re.fullmatch(r"-?\d+", raw):
            raise ValueError(f"kv_remember entries must be whole numbers such as 1,-2,-1; got {raw!r}")
        index = int(raw)
        if index == 0:
            raise ValueError("kv_remember cannot use 0: 1 is the first sub-chunk, -1 the newest, -2 the one before it")
        entries.append(index)
    if not entries:
        raise ValueError("kv_remember needs at least one sub-chunk block, such as the upstream 1,-2,-1")
    return tuple(entries)


def kv_remember_selection(entries, block_count):
    """Return the upstream row selection [(block, video_only)] for this many blocks.

    The first block keeps its video rows only, exactly as upstream ages it into a sink,
    and every other remembered block keeps its complete AV rows. Entries that name a
    block the render has not reached yet are skipped, which is what makes the default
    usable from the very first sub-chunk.
    """
    selection = []
    seen = set()
    for entry in entries:
        index = entry - 1 if entry > 0 else block_count + entry
        if index < 0 or index >= block_count or index in seen:
            continue
        seen.add(index)
        selection.append((index, index == 0))
    return selection


def _profile_add(profile, name, started):
    """Accumulate wall and whole-process CPU time for an optional phase profile."""
    if profile is not None:
        wall, cpu = profile.get(name, (0.0, 0.0))
        profile[name] = (wall + time.perf_counter() - started[0], cpu + time.process_time() - started[1])


def _turboquant_rotation(device):
    """Return one deterministic 128-wide orthogonal rotation per CUDA device."""
    cache = getattr(_turboquant_rotation, "cache", {})
    key = str(device)
    if key not in cache:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(8675309)
        matrix, upper = torch.linalg.qr(torch.randn(128, 128, generator=generator, dtype=torch.float32))
        signs = torch.sign(torch.diag(upper))
        signs[signs == 0] = 1
        cache[key] = (matrix * signs.unsqueeze(0)).to(device)
        _turboquant_rotation.cache = cache
    return cache[key]


def _turboquant_centroids(device, bits):
    """Build the fixed Gaussian Lloyd-Max codebook for one bit width."""
    return torch.tensor(TURBOQUANT_GAUSSIAN_CENTROIDS[bits], device=device, dtype=torch.float32).div(math.sqrt(128.0))


def _pack_turboquant_indices(indices, bits):
    """Pack 2, 3 or 4-bit indices along H3's 128-value attention head."""
    if indices.shape[-1] != 128 or bits not in (2, 3, 4):
        raise ValueError("TurboQuant packing requires a 128-value vector and 2, 3 or 4 bits")
    values = indices.to(torch.int32)
    if bits == 4:
        return (values[..., 0::2] | (values[..., 1::2] << 4)).to(torch.uint8)
    if bits == 2:
        groups = values.reshape(*values.shape[:-1], 32, 4)
        packed = groups[..., 0] | (groups[..., 1] << 2) | (groups[..., 2] << 4) | (groups[..., 3] << 6)
        return packed.to(torch.uint8)
    groups = values.reshape(*values.shape[:-1], 16, 8)
    c0, c1, c2, c3, c4, c5, c6, c7 = groups.unbind(-1)
    # Each 8-code group fills three bytes; the crossing fields are split explicitly.
    first = c0 | (c1 << 3) | ((c2 & 3) << 6)
    second = (c2 >> 2) | (c3 << 1) | (c4 << 4) | ((c5 & 1) << 7)
    third = (c5 >> 1) | (c6 << 2) | (c7 << 5)
    return torch.stack((first, second, third), dim=-1).reshape(*values.shape[:-1], 48).to(torch.uint8)


def _unpack_turboquant_indices(codes, bits, shape):
    """Restore packed indices for one 128-value attention head."""
    if tuple(shape)[-1] != 128 or bits not in (2, 3, 4):
        raise ValueError("TurboQuant unpacking requires a 128-value vector and 2, 3 or 4 bits")
    prefix = tuple(shape)[:-1]
    values = codes.long()
    if bits == 4:
        indices = torch.empty(shape, dtype=torch.long, device=codes.device)
        indices[..., 0::2] = values & 15
        indices[..., 1::2] = values >> 4
        return indices
    if bits == 2:
        groups = values.reshape(*prefix, 32)
        unpacked = torch.stack((groups & 3, (groups >> 2) & 3, (groups >> 4) & 3, (groups >> 6) & 3), dim=-1)
        return unpacked.reshape(shape)
    groups = values.reshape(*prefix, 16, 3)
    first, second, third = groups.unbind(-1)
    unpacked = torch.stack((first & 7, (first >> 3) & 7, ((first >> 6) & 3) | ((second & 1) << 2), (second >> 1) & 7, (second >> 4) & 7, ((second >> 7) & 1) | ((third & 3) << 1), (third >> 2) & 7, (third >> 5) & 7), dim=-1)
    return unpacked.reshape(shape)


class CompressedKV:
    """Store exact shuffled bytes in bounded Blosc or GPU-compatible Zstd blocks."""

    def __init__(self, pair):
        """Compress one CPU layer; fixed-size blocks bound codec scratch memory."""
        import blosc2
        self.shape = tuple(pair.key.shape)
        self.dtype = pair.key.dtype
        self.raw_zstd = TOGGLE_TAOMATE_DIVERGENCY_GPU_DECOMPRESS_KV
        self.raw_bytes = 2 * pair.key.numel() * pair.key.element_size()
        self.blocks = []
        for tensor in (pair.key, pair.value):
            raw = tensor.detach().contiguous().view(torch.uint8).reshape(-1).numpy()
            if self.raw_zstd:
                def compress_block(start):
                    """Give each worker its own Zstd context and shuffle buffer."""
                    import zstandard
                    part = raw[start:start + 32 * 1024 ** 2]
                    return zstandard.ZstdCompressor(level=1).compress(part.reshape(-1, tensor.element_size()).T.copy())

                # Jobs reference the existing raw tensor; only active jobs allocate
                # shuffle/codec scratch. Results are the eventual compressed cache.
                with ThreadPoolExecutor(max_workers=TAOMATE_KV_CPU_WORKERS) as pool:
                    self.blocks.append(list(pool.map(compress_block, range(0, raw.size, 32 * 1024 ** 2))))
                continue
            blocks = []
            for start in range(0, raw.size, 32 * 1024 ** 2):
                part = raw[start:start + 32 * 1024 ** 2]
                # Standard Zstd frames let nvCOMP decode without parsing Blosc headers.
                blocks.append(blosc2.compress(part, typesize=tensor.element_size(), clevel=1, filter=blosc2.Filter.SHUFFLE, codec=blosc2.Codec.ZSTD))
            self.blocks.append(blocks)
        self.stored_bytes = sum(len(block) for blocks in self.blocks for block in blocks)

    def tensor(self, index, device="cpu"):
        """Restore directly into one writable tensor, preserving every bit."""
        import blosc2
        device = torch.device(device)
        output = torch.empty(self.shape, dtype=self.dtype, device=device)
        destination = output.view(torch.uint8).reshape(-1)
        codec = None
        if device.type == "cuda":
            if not self.raw_zstd:
                raise RuntimeError("GPU KV decoding requires the raw Zstd storage format")
            from nvidia import nvcomp
            codec = nvcomp.Codec(algorithm="Zstd", bitstream_kind=nvcomp.BitstreamKind.RAW, device_id=device.index, cuda_stream=torch.cuda.current_stream(device).cuda_stream)
        elif self.raw_zstd:
            target = destination.numpy()

            def decompress_block(block_index):
                """Restore disjoint byte ranges without queuing decompressed results."""
                import numpy as np
                import zstandard
                start = block_index * 32 * 1024 ** 2
                end = min(start + 32 * 1024 ** 2, target.size)
                raw = zstandard.ZstdDecompressor().decompress(self.blocks[index][block_index])
                if len(raw) != end - start:
                    raise RuntimeError("Compressed KV block length does not match its tensor shape")
                target[start:end].reshape(-1, output.element_size())[:] = np.frombuffer(raw, dtype=np.uint8).reshape(output.element_size(), -1).T

            with ThreadPoolExecutor(max_workers=TAOMATE_KV_CPU_WORKERS) as pool:
                list(pool.map(decompress_block, range(len(self.blocks[index]))))
            return output
        offset = 0
        for block in self.blocks[index]:
            if device.type == "cuda":
                # Decode and byte-unshuffle on the consuming PyTorch CUDA stream.
                decoded = codec.decode(block)
                raw = torch.from_dlpack(decoded).view(torch.uint8)
                length = raw.numel()
                destination[offset:offset + length].reshape(-1, output.element_size()).copy_(raw.reshape(output.element_size(), -1).T)
                # ponytail: synchronize each block to bound nvCOMP buffer lifetimes;
                # event-managed reusable buffers can later overlap these operations.
                torch.cuda.current_stream(device).synchronize()
            else:
                raw = blosc2.decompress(block)
                length = len(raw)
                memoryview(destination.numpy())[offset:offset + length] = raw
            offset += length
        if offset != destination.numel():
            raise RuntimeError("Compressed KV byte count does not match its tensor shape")
        return output

    @property
    def key(self):
        """Restore keys only when an attention layer needs them."""
        return self.tensor(0)

    @property
    def value(self):
        """Restore values only when an attention layer needs them."""
        return self.tensor(1)


class QuantizedKV:
    """GPU-quantized, CPU-resident KV vectors for one H3 attention layer."""

    def __init__(self, pair, mode):
        """Quantize BF16 keys and values before transferring their compact form to CPU."""
        mode = _canonical_kv_compression_mode(mode)
        if mode != "int8" and mode not in TURBOQUANT_BITS_BY_MODE:
            raise ValueError("unknown quantized KV mode %r" % mode)
        if pair.key.shape[-1] != 128:
            raise ValueError("%s KV quantization requires H3's 128-wide attention heads" % mode)
        self.shape = tuple(pair.key.shape)
        self.dtype = pair.key.dtype
        self.mode = mode
        self.raw_bytes = 2 * pair.key.numel() * pair.key.element_size()
        self.key_codes, self.key_scales = self._encode(pair.key)
        self.value_codes, self.value_scales = self._encode(pair.value)
        self.stored_bytes = sum(item.numel() * item.element_size() for item in (self.key_codes, self.key_scales, self.value_codes, self.value_scales))

    def _encode(self, tensor):
        """Encode one [tokens, heads, 128] GPU tensor without a raw CPU copy."""
        values = tensor.detach().float()
        if self.mode == "int8":
            scales = values.abs().amax(dim=-1, keepdim=True).div(127).clamp_min(1e-12)
            codes = torch.round(values.div(scales)).clamp(-127, 127).to(torch.int8)
            return codes.cpu(), scales.to(torch.float16).cpu()
        norms = torch.linalg.vector_norm(values, dim=-1, keepdim=True).clamp_min(1e-12)
        rotated = values.div(norms).matmul(_turboquant_rotation(values.device).T)
        bits = TURBOQUANT_BITS_BY_MODE[self.mode]
        centroids = _turboquant_centroids(values.device, bits)
        boundaries = (centroids[:-1] + centroids[1:]).mul(0.5)
        indices = torch.bucketize(rotated, boundaries).to(torch.uint8)
        return _pack_turboquant_indices(indices, bits).cpu(), norms.cpu()

    @classmethod
    def concat(cls, first, second):
        """Join same-codec token rows without reconstructing their BF16 values."""
        if first.dtype != second.dtype or first.shape[1:] != second.shape[1:]:
            raise ValueError("cannot concatenate incompatible quantized KV entries")
        if first.mode != second.mode:
            # A resumed audio pass can carry an older codec into a newly selected
            # codec; convert only that mixed-mode boundary on CPU, then keep the
            # active selection for future rows.
            key = torch.cat((first.tensor(0, "cpu"), second.tensor(0, "cpu")), dim=0)
            value = torch.cat((first.tensor(1, "cpu"), second.tensor(1, "cpu")), dim=0)
            return cls(AVKV(key, value), second.mode)
        result = object.__new__(cls)
        result.shape = (first.shape[0] + second.shape[0],) + first.shape[1:]
        result.dtype = first.dtype
        result.mode = first.mode
        result.raw_bytes = first.raw_bytes + second.raw_bytes
        result.key_codes = torch.cat((first.key_codes, second.key_codes), dim=0)
        result.key_scales = torch.cat((first.key_scales, second.key_scales), dim=0)
        result.value_codes = torch.cat((first.value_codes, second.value_codes), dim=0)
        result.value_scales = torch.cat((first.value_scales, second.value_scales), dim=0)
        result.stored_bytes = sum(item.numel() * item.element_size() for item in (result.key_codes, result.key_scales, result.value_codes, result.value_scales))
        return result

    def select(self, indices):
        """Retain selected token rows while keeping their compact representation."""
        result = object.__new__(self.__class__)
        result.shape = (indices.numel(),) + self.shape[1:]
        result.dtype = self.dtype
        result.mode = self.mode
        result.raw_bytes = 2 * math.prod(result.shape) * self.dtype.itemsize
        result.key_codes = self.key_codes.index_select(0, indices)
        result.key_scales = self.key_scales.index_select(0, indices)
        result.value_codes = self.value_codes.index_select(0, indices)
        result.value_scales = self.value_scales.index_select(0, indices)
        result.stored_bytes = sum(item.numel() * item.element_size() for item in (result.key_codes, result.key_scales, result.value_codes, result.value_scales))
        return result

    def tensor(self, index, device):
        """Restore one approximate KV tensor directly onto the attention device."""
        codes = (self.key_codes, self.value_codes)[index].to(device, non_blocking=True)
        scales = (self.key_scales, self.value_scales)[index].to(device, non_blocking=True)
        if self.mode == "int8":
            return codes.float().mul(scales.float()).to(self.dtype)
        bits = TURBOQUANT_BITS_BY_MODE[self.mode]
        indices = _unpack_turboquant_indices(codes, bits, self.shape)
        centroids = _turboquant_centroids(device, bits)
        restored = centroids[indices].matmul(_turboquant_rotation(device)).mul(scales.float())
        return restored.to(self.dtype)


TEACHER_KV_RECORD_FORMAT = 1

# Which SDPA kernel the H3 attention calls, and only those. "auto" leaves PyTorch's own
# per-call choice alone (flash / memory-efficient / math, decided from dtype, shape and free
# memory), which is what every render did before this setting existed. Any other value pins
# the kernel for the plugin's attention calls, so the torch modules in the same render
# (Qwen, the VAEs) keep whatever ComfyUI chose for them. Pinning exists because a take can
# only be compared with another take when the same kernel produced both.
TAOMATE_ATTENTION_BACKENDS = {
    "flash attention": "FLASH_ATTENTION",
    "memory-efficient attention": "EFFICIENT_ATTENTION",
    "math": "MATH",
    "cudnn attention": "CUDNN_ATTENTION",
}
TAOMATE_ATTENTION_BACKEND = "auto"


def set_attention_backend(backend):
    """Pin the H3 attention kernel for this render, or leave PyTorch's choice alone."""
    global TAOMATE_ATTENTION_BACKEND
    name = str(backend if backend is not None else "auto").strip().casefold()
    if name in ("auto", "automatic", "default"):
        TAOMATE_ATTENTION_BACKEND = "auto"
        return TAOMATE_ATTENTION_BACKEND
    if name not in TAOMATE_ATTENTION_BACKENDS:
        raise ValueError("unknown attention backend %r; use auto or one of %s" % (backend, ", ".join(TAOMATE_ATTENTION_BACKENDS)))
    TAOMATE_ATTENTION_BACKEND = name
    return TAOMATE_ATTENTION_BACKEND


def attention_backend_report():
    """Name the H3 attention kernel setting and which SDPA kernels this build offers."""
    available = []
    for label, probe_name in (
        ("flash attention", "flash_sdp_enabled"),
        ("memory-efficient attention", "mem_efficient_sdp_enabled"),
        ("math", "math_sdp_enabled"),
        ("cudnn attention", "cudnn_sdp_enabled"),
    ):
        probe = getattr(torch.backends.cuda, probe_name, None)
        if probe is None:
            continue
        try:
            available.append("%s %s" % (label, "enabled" if probe() else "disabled"))
        except (RuntimeError, TypeError):
            continue
    offer = ", ".join(available) if available else "no SDPA probe in this build"
    if TAOMATE_ATTENTION_BACKEND == "auto":
        return "TaoMate H3 attention: auto, PyTorch chooses per call; this build reports %s" % offer
    return "TaoMate H3 attention: pinned to %s for H3 calls only; this build reports %s" % (TAOMATE_ATTENTION_BACKEND, offer)


def _attention_kernel_context():
    """Return the SDPA kernel context for one H3 attention call, or a no-op context."""
    if TAOMATE_ATTENTION_BACKEND == "auto":
        return contextlib.nullcontext()
    member = getattr(torch.nn.attention.SDPBackend, TAOMATE_ATTENTION_BACKENDS[TAOMATE_ATTENTION_BACKEND], None)
    if member is None:
        raise ValueError("this PyTorch build has no SDPBackend.%s, so %s cannot be pinned" % (TAOMATE_ATTENTION_BACKENDS[TAOMATE_ATTENTION_BACKEND], TAOMATE_ATTENTION_BACKEND))
    return torch.nn.attention.sdpa_kernel([member])


def _kv_dtype(name):
    """Return the torch dtype a stored record names."""
    if not str(name).startswith("torch."):
        raise ValueError("unexpected KV dtype name %r" % name)
    dtype = getattr(torch, str(name).split(".", 1)[1], None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError("unknown KV dtype %r" % name)
    return dtype


def serialize_stored_kv(stored):
    """Describe one stored KV layer so it can be written and restored exactly.

    The three storage forms keep different state: quantized rows hold integer
    codes plus scales, compressed rows hold codec frames as bytes, and an
    uncompressed row is the pair itself. Writing the description rather than the
    object keeps the payload inside the ``torch.load(weights_only=True)``
    allowlist, the same discipline the teacher-audio payload follows.
    """
    if isinstance(stored, QuantizedKV):
        return {
            "kind": "quantized",
            "shape": list(stored.shape),
            "dtype": str(stored.dtype),
            "mode": stored.mode,
            "raw_bytes": int(stored.raw_bytes),
            "stored_bytes": int(stored.stored_bytes),
            "key_codes": stored.key_codes,
            "key_scales": stored.key_scales,
            "value_codes": stored.value_codes,
            "value_scales": stored.value_scales,
        }
    if isinstance(stored, CompressedKV):
        return {
            "kind": "compressed",
            "shape": list(stored.shape),
            "dtype": str(stored.dtype),
            "raw_zstd": bool(stored.raw_zstd),
            "raw_bytes": int(stored.raw_bytes),
            "stored_bytes": int(stored.stored_bytes),
            "blocks": [list(frames) for frames in stored.blocks],
        }
    return {"kind": "raw", "key": stored.key.detach().cpu().contiguous(), "value": stored.value.detach().cpu().contiguous()}


def deserialize_stored_kv(payload):
    """Rebuild one stored KV layer from its written description."""
    kind = payload.get("kind")
    if kind == "quantized":
        stored = object.__new__(QuantizedKV)
        stored.shape = tuple(payload["shape"])
        stored.dtype = _kv_dtype(payload["dtype"])
        stored.mode = _canonical_kv_compression_mode(str(payload["mode"]))
        stored.raw_bytes = int(payload["raw_bytes"])
        stored.stored_bytes = int(payload["stored_bytes"])
        stored.key_codes = payload["key_codes"]
        stored.key_scales = payload["key_scales"]
        stored.value_codes = payload["value_codes"]
        stored.value_scales = payload["value_scales"]
        return stored
    if kind == "compressed":
        stored = object.__new__(CompressedKV)
        stored.shape = tuple(payload["shape"])
        stored.dtype = _kv_dtype(payload["dtype"])
        stored.raw_zstd = bool(payload["raw_zstd"])
        stored.raw_bytes = int(payload["raw_bytes"])
        stored.stored_bytes = int(payload["stored_bytes"])
        stored.blocks = [list(frames) for frames in payload["blocks"]]
        return stored
    if kind == "raw":
        return AVKV(payload["key"], payload["value"])
    raise ValueError("unknown stored KV record kind %r" % kind)


def serialize_stored_kv_chunk(pairs):
    """Describe one chunk's stored rows for every layer."""
    return {layer: serialize_stored_kv(pair) for layer, pair in pairs.items()}


def deserialize_stored_kv_chunk(payload):
    """Rebuild one chunk's stored rows for every layer."""
    return {layer: deserialize_stored_kv(entry) for layer, entry in payload.items()}


class TaoMateKVCache(CleanAVKVCache):
    """Reusable H3 KV storage, codecs and transactional retention machinery."""

    def __init__(self, contract, compression_mode=None):
        """Keep one render's selected KV representation; TurboQuant is the base default."""
        super().__init__(contract)
        self.compression_mode = _canonical_kv_compression_mode(compression_mode or "turboquant3")
        if self.compression_mode not in KV_CACHE_COMPRESSION_MODES:
            raise ValueError("unknown KV cache compression mode %r" % self.compression_mode)

    @property
    def history_tokens(self):
        """Read token counts without decompressing any tensors."""
        return sum(self._commit_token_counts)

    def store_pair(self, pair):
        """Use the selected storage format for both staged and retained layers."""
        if self.compression_mode == "zstd lossless":
            return CompressedKV(pair)
        if self.compression_mode == "int8" or self.compression_mode in TURBOQUANT_BITS_BY_MODE:
            return QuantizedKV(pair, self.compression_mode)
        return pair

    def storage_bytes(self):
        """Report retained physical bytes and equivalent uncompressed bytes."""
        stored = raw = 0
        for pair in self._history.values():
            size = pair.raw_bytes if isinstance(pair, (CompressedKV, QuantizedKV)) else sum(t.numel() * t.element_size() for t in (pair.key, pair.value))
            raw += size
            stored += pair.stored_bytes if isinstance(pair, (CompressedKV, QuantizedKV)) else size
        return stored, raw

    def history(self, layer_name):
        """Restore one stored layer, then let the runtime adapter expose it."""
        started = (time.perf_counter(), time.process_time())
        try:
            pair = super().history(layer_name)
            if pair is None:
                return None
            if isinstance(pair, QuantizedKV):
                pair = AVKV(pair.tensor(0, self.active_device), pair.tensor(1, self.active_device))
            elif isinstance(pair, CompressedKV) and TOGGLE_TAOMATE_DIVERGENCY_GPU_DECOMPRESS_KV and torch.device(self.active_device).type == "cuda":
                pair = AVKV(pair.tensor(0, self.active_device), pair.tensor(1, self.active_device))
            else:
                pair = AVKV(pair.key.to(self.active_device), pair.value.to(self.active_device))
            return self.restore_pair(pair)
        finally:
            _profile_add(getattr(self, "profile", None), "KV restore", started)

    def checkpoint(self):
        """Keep references to committed rows so a rejected teacher take can roll back."""
        return (self._history.copy(), self._commit_token_counts[:], self._commit_token_tags[:], self._block_index)

    def restore_checkpoint(self, checkpoint):
        """Discard one rejected clean commit without copying retained KV tensors."""
        self._history, self._commit_token_counts, self._commit_token_tags, self._block_index = checkpoint
        self._clear_staging()

    def stage(self, layer_name, key, value, token_tags, commit_mask):
        """Capture adapter-selected rows and persist them through the selected codec."""
        started = (time.perf_counter(), time.process_time())
        try:
            indices = self.capture_rows(layer_name, key, value, token_tags, commit_mask)
            pair = AVKV(key.index_select(0, indices).detach(), value.index_select(0, indices).detach())
            if self.compression_mode != "int8" and self.compression_mode not in TURBOQUANT_BITS_BY_MODE:
                pair = AVKV(pair.key.cpu(), pair.value.cpu())
                _validate_av_pair(pair, self.contract, layer_name=layer_name)
            # QuantizedKV has copied the compact codes to CPU RAM. Do not keep
            # this layer's temporary full-BF16 device pair until the clean pass ends.
            stored = self.store_pair(pair)
            del pair
            self._staged[layer_name] = stored
        finally:
            _profile_add(getattr(self, "profile", None), "KV stage/compress", started)

    def capture_rows(self, layer_name, key, value, token_tags, commit_mask):
        """Select one layer's cache rows; subclasses define their media contract."""
        raise NotImplementedError("TaoMateKVCache subclasses must implement capture_rows()")

    def restore_pair(self, pair):
        """Adapt one restored raw KV pair for the runtime attention implementation."""
        raise NotImplementedError("TaoMateKVCache subclasses must implement restore_pair()")

    def _capture_indices(self, layer_name, key, value, token_tags, commit_mask, expected_tags):
        """Validate a capture and keep its row selection identical across layers."""
        if not self.clean_commit_active:
            raise RuntimeError("begin_clean_commit() must be called before stage()")
        self._validate_layer_name(layer_name)
        if layer_name in self._staged or key.shape != value.shape or key.ndim != 3:
            raise RuntimeError("%s: invalid duplicate or rank-3 KV staging input" % layer_name)
        if tuple(key.shape[1:]) != (self.contract.local_heads, self.contract.head_dim) or key.dtype != self.contract.dtype:
            raise RuntimeError("%s: KV does not match the H3 cache contract" % layer_name)
        if self._staged_indices is None:
            indices = torch.nonzero(commit_mask.to(torch.bool), as_tuple=False).flatten()
            selected_tags = token_tags.index_select(0, indices)
            tags = tuple(int(tag) for tag in selected_tags.detach().cpu().tolist())
            if not indices.numel() or frozenset(tags) != frozenset(expected_tags):
                raise RuntimeError("clean commit does not match the cache adapter media rows")
            self._staged_indices = indices
            self._staged_tags = tags
        return self._staged_indices

    def commit(self):
        """Evict expired history after the clean pass, before upstream concatenation."""
        started = (time.perf_counter(), time.process_time())
        try:
            self._commit()
        finally:
            _profile_add(getattr(self, "profile", None), "KV commit", started)

    def _commit(self):
        """Perform one clean-pass cache commit; timing belongs to the caller."""
        # Validate completeness before modifying usable history, as upstream does.
        if not self.clean_commit_active:
            raise RuntimeError("no clean KV commit is active")
        missing = [name for name in MAIN_LAYER_NAMES if name not in self._staged]
        if missing:
            raise RuntimeError("clean KV commit is missing %d transformer layers" % len(missing))
        self.prepare_commit()
        self.report_status("KV cache: committing new history")
        if self.compression_mode == "none":
            super().commit()
            return
        # Copied upstream append, with compression at the per-layer storage boundary.
        # Staged KV stays compressed while other layers are being committed.
        for layer_name in MAIN_LAYER_NAMES:
            self.report_status("KV cache: committing/compressing layer %d/%d" % (int(layer_name.split(".")[1]) + 1, len(MAIN_LAYER_NAMES)))
            current = self._staged.pop(layer_name)
            previous = self._history.pop(layer_name, None)
            if previous is None:
                self._history[layer_name] = current
            elif isinstance(previous, QuantizedKV) and isinstance(current, QuantizedKV):
                self._history[layer_name] = QuantizedKV.concat(previous, current)
            else:
                combined = AVKV(torch.cat((previous.key, current.key), dim=0), torch.cat((previous.value, current.value), dim=0))
                _validate_av_pair(combined, self.contract, layer_name=layer_name)
                self._history[layer_name] = self.store_pair(combined)
                del combined
        self._commit_token_counts.append(len(self._staged_tags))
        self._commit_token_tags.append(self._staged_tags)
        self._block_index += 1
        self._clear_staging()

    def staged_snapshot(self):
        """Return this chunk's staged rows before commit consumes them.

        Snapshotting the mapping is enough: commit() pops the entries it keeps,
        so the snapshot holds the same objects alive while the history is built.
        """
        return dict(self._staged), self._staged_block, self._staged_tags

    def prime_staged(self, pairs, block_index, tags):
        """Accept stored rows for one chunk as if they had just been generated."""
        if self.clean_commit_active:
            raise RuntimeError("cannot prime the KV cache during an active clean commit")
        self._staged = dict(pairs)
        self._staged_block = int(block_index)
        self._staged_indices = None
        self._staged_tags = tuple(int(tag) for tag in tags)
        missing = [name for name in MAIN_LAYER_NAMES if name not in self._staged]
        if missing:
            raise RuntimeError("primed KV chunk is missing %d transformer layers" % len(missing))
        self.commit()

    def prepare_commit(self):
        """Evict stale rows before append; subclasses own their retention policy."""
        return None

    def report_status(self, message):
        """Publish optional execution-local progress without changing cache contents."""
        callback = getattr(self, "on_status", None)
        if callback is not None:
            callback(message)

    def _retain_commit_rows(self, selection):
        """Copy upstream retention, releasing each old CPU layer as it is replaced."""
        started = (time.perf_counter(), time.process_time())
        try:
            self._retain_commit_rows_inner(selection)
        finally:
            _profile_add(getattr(self, "profile", None), "KV retention", started)

    def _retain_commit_rows_inner(self, selection):
        """Apply the upstream row selection while the outer method measures it."""
        offsets = [0]
        for count in self._commit_token_counts:
            offsets.append(offsets[-1] + count)

        selected_rows: list[int] = []
        selected_counts: list[int] = []
        selected_tags: list[tuple[int, ...]] = []
        for block_index, video_only in selection:
            tags = self._commit_token_tags[block_index]
            start = offsets[block_index]
            local_rows = [
                i for i, tag in enumerate(tags) if not video_only or tag == VIDEO_TOKEN_TAG
            ]
            if not local_rows:
                continue
            selected_rows.extend(start + row for row in local_rows)
            kept_tags = tuple(tags[row] for row in local_rows)
            selected_counts.append(len(kept_tags))
            selected_tags.append(kept_tags)

        # The normal post-commit retention is now already satisfied. Avoid
        # copying every layer again when its selected rows are unchanged.
        if selected_rows == list(range(offsets[-1])):
            self._commit_token_counts = selected_counts
            self._commit_token_tags = selected_tags
            return

        if not selected_rows:
            self._history.clear()
            self._commit_token_counts.clear()
            self._commit_token_tags.clear()
            return

        # Same upstream row selection; reuse the dictionary to avoid a second
        # complete 50-layer cache during CPU retention. Values change, not keys.
        next_history = self._history
        for layer_name, pair in self._history.items():
            self.report_status("KV cache: retaining history, layer %d/%d" % (int(layer_name.split(".")[1]) + 1, len(MAIN_LAYER_NAMES)))
            indices = torch.tensor(selected_rows, dtype=torch.long, device="cpu")
            if isinstance(pair, QuantizedKV):
                next_history[layer_name] = pair.select(indices)
            else:
                retained = AVKV(
                    key=pair.key.index_select(0, indices),
                    value=pair.value.index_select(0, indices),
                )
                _validate_av_pair(retained, self.contract, layer_name=layer_name)
                next_history[layer_name] = self.store_pair(retained)
                del retained
        self._history = next_history
        self._commit_token_counts = selected_counts
        self._commit_token_tags = selected_tags


class VideoSubchunkKVCache(TaoMateKVCache):
    """Capture complete AV rows for TaoMate's video sub-chunk attention stream."""

    def __init__(self, contract, compression_mode=None, remember=None):
        super().__init__(contract, compression_mode)
        # Which committed sub-chunk blocks the next sub-chunk attends to. The upstream
        # policy is the sink plus the last two blocks.
        self.remember = tuple(remember) if remember else parse_kv_remember("1,-2,-1")

    def capture_rows(self, layer_name, key, value, token_tags, commit_mask):
        """Keep the current clean video and audio rows for every H3 layer."""
        return self._capture_indices(layer_name, key, value, token_tags, commit_mask, (VIDEO_TOKEN_TAG, 2))

    def restore_pair(self, pair):
        """Expose the stored AV pair directly to the H3 streaming attention hook."""
        return pair

    def prepare_commit(self):
        """Age the committed sub-chunk blocks down to the ones kv_remember names.

        Upstream waits until three clean sub-chunks exist before it ages the first block
        into a video-only sink and drops everything the window does not name, which is
        what keeps the very first sub-chunks unaged.
        """
        block_count = len(self._commit_token_counts)
        if block_count <= 2:
            return
        selection = kv_remember_selection(self.remember, block_count)
        if not selection:
            return
        # The block being appended is part of the window too, so anything the remembered
        # blocks do not cover is what this trim drops.
        if len(selection) < block_count + 1:
            self.report_status("KV cache: evicting outgoing history")
        self._retain_commit_rows(selection)


class TeacherAudioKVCache(TaoMateKVCache):
    """Capture only clean audio rows for the independent Base10 teacher stream."""

    def capture_rows(self, layer_name, key, value, token_tags, commit_mask):
        """Keep the full generated audio chunk for the next teacher inference."""
        return self._capture_indices(layer_name, key, value, token_tags, commit_mask, (2,))

    def restore_pair(self, pair):
        """Expose the stored audio pair directly to the teacher attention adapter."""
        return pair

    def prepare_commit(self):
        """Retain every preceding complete teacher-audio chunk without an anchor."""
        # Audio continuity needs the entire spoken history, unlike video where
        # the anchor plus two recent visual phases bounds the streaming state.
        return None


class CPUStreamingCache(VideoSubchunkKVCache):
    """Compatibility name for tests and extensions using the original video cache."""

    def __init__(self, contract, compression_mode=None):
        """Preserve the legacy implicit codec while new adapters default to TurboQuant."""
        super().__init__(contract, compression_mode or ("zstd lossless" if TOGGLE_TAOMATE_DIVERGENCY_COMPRESS_KV else "none"))


class ComfyStreamingHook(H3StreamingAttentionHook):
    """Reuse upstream routing with an optional native-style conditioning experiment."""

    def __init__(self, cache):
        """Initialize the upstream hook without importing a Hopper-only kernel."""
        self.cache = cache
        self._flash_attention = self.sdpa
        self.kernel_calls = self.query_tokens = self.key_tokens = 0
        self.mode = HookMode.IDLE
        self._live_documents = None
        self._live_document_rows = {}

    def __call__(self, **kwargs):
        """Optionally let conditioning queries read current AV, never historical KV."""
        output = super().__call__(**kwargs)
        if not TOGGLE_TAOMATE_DIVERGENCY_CONDITION_ATTENDS_CURRENT_AV:
            return output
        query, key, value = kwargs["query"], kwargs["key"], kwargs["value"]
        mask = kwargs["commit_mask"]
        points = kwargs["cu_seqlens_host"]
        # ponytail: recompute only condition rows to keep vendored routing intact.
        # This adds one attention call per live document; fuse only if profiling warrants it.
        for start, end in zip(points[:-1], points[1:]):
            if not bool(mask[start:end].any()):
                continue
            indices = torch.nonzero(~mask[start:end].bool(), as_tuple=False).flatten() + start
            conditioned = self.sdpa(query.index_select(0, indices).unsqueeze(0), key[start:end].unsqueeze(0), value[start:end].unsqueeze(0), float(kwargs["attention"].softmax_scale))
            output.index_copy_(0, indices, conditioned.squeeze(0))
            self.kernel_calls += 1
            self.query_tokens += indices.numel()
            self.key_tokens += end - start
        return output

    @staticmethod
    def sdpa(query, key, value, softmax_scale, causal=False, num_splits=1):
        """Translate upstream NHD attention arguments to PyTorch SDPA.

        PyTorch picks flash / memory-efficient / math per call unless the render pinned a
        kernel, in which case only these H3 calls see the pinned one.
        """
        with _attention_kernel_context():
            return F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=softmax_scale, is_causal=causal).transpose(1, 2)

    def _validate_qkv(self, layer_name, query, key, value):
        """Validate active QKV on-device while cache storage remains on CPU."""
        contract = self.cache.contract
        self.cache.contract = replace(contract, device_type=query.device.type)
        try:
            super()._validate_qkv(layer_name, query, key, value)
        finally:
            self.cache.contract = contract
        self.cache.active_device = query.device



class TeacherGuidedModel:
    """Expose teacher audio at solver evaluations while forwarding model attributes."""

    def __init__(self, model, state, sigmas, initial):
        """Keep the selected solver's state intact across its complete schedule."""
        self.model = model
        self.state = state
        self.sigmas = sigmas.detach().float().cpu().tolist()
        self.offset = math.prod(state.video_shape)
        self.initial = initial[..., self.offset:].detach().cpu().clone()

    def __getattr__(self, name):
        """Preserve sampler access to the wrapped ComfyUI model interface."""
        return getattr(self.model, name)

    def audio_at(self, index, like):
        """Return a stored audio state on the native carried-sigma clock."""
        if index == 0:
            return self.initial.to(like)
        audio = self.state.teacher_milestones[index - 1][..., self.state.phase_audio_start:self.state.phase_audio_end].to(like)
        carry = self.state.audio_scale + (1.0 - self.state.audio_scale) * self.sigmas[index]
        return audio.reshape(1, 1, -1) * carry

    def __call__(self, x, sigma, **kwargs):
        """Guide internal solver stages by linear interpolation between teacher states."""
        value = float(sigma.flatten()[0])
        index = next((i for i in range(len(self.sigmas) - 1) if value >= self.sigmas[i + 1]), len(self.sigmas) - 2)
        high, low = self.sigmas[index:index + 2]
        start, end = self.audio_at(index, x), self.audio_at(index + 1, x)
        slope = (start - end) / (high - low)
        guided = x.clone()
        # Also permits solver churn above the first sigma through extrapolation.
        guided[..., self.offset:] = start if value == high else end if value == low else start + (value - high) * slope
        prediction = self.model(guided, sigma, **kwargs).clone()
        prediction[..., self.offset:] = x[..., self.offset:] - value * slope
        return prediction


class TaoMateStreaming:
    """One render's isolated attention cache, global clock and clean anchor."""

    @staticmethod
    def frames(tokens):
        """Count frames using H3's global 1,4,4,4,4 temporal phase."""
        return (tokens // 5) * 17 + sum(h3.FRAME_PER_TOKEN[:tokens % 5])

    @classmethod
    def plan(cls, video_t, audio_t, continuation_frames=39):
        """Use a configurable first phase, then its derived continuation phases."""
        if video_t < 2 or (video_t - 2) % 5 or audio_t != round(cls.frames(video_t) * h3.FRAME_RESCALE):
            raise ValueError("TaoMate-H3 needs a valid, synchronized H3 AV latent")
        if isinstance(continuation_frames, bool) or int(continuation_frames) != continuation_frames or continuation_frames < 22 or (continuation_frames - 5) % 17:
            raise ValueError("TaoMate video_continuation must use the H3 grid and be at least 22 frames: 22, 39, 56, ...")
        continuation_frames = int(continuation_frames)
        groups = (continuation_frames - 5) // 17
        first_count = 2 + 5 * groups
        continuation_count = 5 * groups
        plan = []
        start = 0
        while start < video_t:
            index = len(plan)
            if TOGGLE_TAOMATE_EQUAL_SUB_CHUNKS:
                # Every third N-token phase would end on H3's one-frame token.
                # Use N, N, N-1 so every full phase instead ends on a four-frame
                # token while retaining the selected near-equal phase width.
                count = first_count - (1 if index % 3 == 2 else 0)
            else:
                # 39 produces the upstream 39/34/34/17 then 34/34/34/17 cadence.
                count = first_count if index == 0 else 5 if index % 4 == 3 else continuation_count
            end = min(start + count, video_t)
            first_frame, end_frame = cls.frames(start), cls.frames(end)
            audio_start, audio_end = round(first_frame * h3.FRAME_RESCALE), round(end_frame * h3.FRAME_RESCALE)
            prefix = 5 if index else 0
            context_audio = round((end_frame - first_frame + prefix) * h3.FRAME_RESCALE) - (audio_end - audio_start)
            plan.append({"video_start": start, "video_end": end, "audio_start": audio_start, "audio_end": audio_end, "frame_start": first_frame - prefix, "frame_end": end_frame, "context_video_t": 2 if index else 0, "context_audio_t": context_audio, "output_trim_frames": prefix, "synthetic_prefix": bool(index)})
            start = end
        return plan

    @classmethod
    def shot_request_boundaries(cls, video_t, shot_frames, edges):
        """Turn the source prompt's shot starts into request boundaries on H3's token grid.

        The prompt marks where each shot *starts*; a shot ends where the next one starts, and the
        last one ends with the video, so there is never a leftover chunk and no shot is merged —
        a short shot stays the chunk the owner asked for. Every seam is one of the plan's own
        sub-chunk edges, so every chunk holds whole sub-chunks: a seam cut through one would leave
        the KV policy a 1- or 2-token block where the cadence promises 34 frames.

        The seam set is chosen to keep every shot's own share of the video, not each seam nearest to
        its own mark: snapping each mark on its own lets one seam land early and the next land late,
        which is how a shot between two longer ones loses frames at both ends until it is nearly
        gone. The search therefore scores the squared frame error of the whole set, so a frame lost
        from a short shot costs far more than a frame lost from a long one, and the seams settle
        where the source's own cuts are while the longer neighbours absorb what is left over. A
        prompt with no mark returns no boundary, which makes the whole video a single chunk.
        """
        total_frames = cls.frames(video_t)
        marks = sorted({max(0, min(total_frames, int(start))) for start, _end in (shot_frames or ())})
        seams = sorted({edge for edge in edges if 0 < edge < video_t})
        # The video's own first frame is the first chunk's start, never a seam to place.
        starts = [mark for mark in marks if 0 < mark < total_frames]
        if not seams or not starts:
            return []
        # One seam per shot, and the last chunk ends with the video. More marks than seams can only
        # happen on a video with fewer sub-chunks than shots, where the surplus shots share the last
        # chunk because a chunk cannot be shorter than one sub-chunk.
        count = min(len(starts), len(seams))
        wanted = [starts[index] - (starts[index - 1] if index else 0) for index in range(count)]
        wanted.append(total_frames - starts[count - 1])
        # The seam sets ending at each candidate, with the shots whose seams are already placed paid
        # for; the path is kept so the best set can be rebuilt.
        best = [((cls.frames(edge) - wanted[0]) ** 2, (index,)) for index, edge in enumerate(seams)]
        for placed in range(1, count):
            following = []
            for index in range(len(seams)):
                winner = None
                for earlier in range(index):
                    if best[earlier] is None:
                        continue
                    length = cls.frames(seams[index]) - cls.frames(seams[earlier])
                    cost = best[earlier][0] + (length - wanted[placed]) ** 2
                    if winner is None or cost < winner[0]:
                        winner = (cost, best[earlier][1] + (index,))
                following.append(winner)
            best = following
        winner = None
        for index in range(len(seams)):
            if best[index] is None:
                continue
            cost = best[index][0] + (total_frames - cls.frames(seams[index]) - wanted[count]) ** 2
            if winner is None or cost < winner[0]:
                winner = (cost, best[index][1])
        return [] if winner is None else [seams[index] for index in winner[1]]

    @classmethod
    def request_plan(cls, video_t, audio_t, chunk_frames=124, continuation_frames=39, shot_frames=None):
        """Group bounded upstream sub-chunks into user-sized prompt/audio requests.

        ``shot_frames`` switches the request lengths from ``chunk_frames`` to the source prompt's
        own shots, which is what chunk_type "shot size" asks for.
        """
        if isinstance(chunk_frames, bool) or int(chunk_frames) != chunk_frames or chunk_frames < 22:
            raise ValueError("TaoMate chunk_frames must be an integer of at least 22")
        chunk_frames = int(chunk_frames)
        chunk_frames -= (chunk_frames - 5) % 17
        capacity = (chunk_frames - 5) // 17 * 5
        phases = cls.plan(video_t, audio_t, continuation_frames)
        # A shot's seam is one of this plan's own sub-chunk edges, so no chunk ever splits one.
        limits = None if shot_frames is None else cls.shot_request_boundaries(video_t, shot_frames, [phase["video_end"] for phase in phases])
        requests = []
        phase_index = 0
        start = 0
        while start < video_t:
            if limits is None:
                end = min(video_t, start + capacity + (2 if start == 0 else 0))
            else:
                end = limits.pop(0) if limits else video_t
            group = []
            cursor = start
            while cursor < end:
                original = phases[phase_index]
                stop = min(end, original["video_end"])
                phase = dict(original)
                phase.update(video_start=cursor, video_end=stop, audio_start=round(cls.frames(cursor) * h3.FRAME_RESCALE), audio_end=round(cls.frames(stop) * h3.FRAME_RESCALE), frame_end=cls.frames(stop))
                group.append(phase)
                cursor = stop
                if stop == original["video_end"]:
                    phase_index += 1
            request = dict(group[0])
            prefix = 5 if start else 0
            request.update(frame_start=cls.frames(start) - prefix, context_video_t=2 if start else 0, output_trim_frames=prefix, synthetic_prefix=bool(start))
            for key in ("video_end", "audio_end", "frame_end"):
                request[key] = group[-1][key]
            # Only new media enters sampling; the five-frame halo is for previews.
            request["context_audio_t"] = round((request["frame_end"] - request["frame_start"]) * h3.FRAME_RESCALE) - (request["audio_end"] - request["audio_start"])
            request["phases"] = group
            requests.append(request)
            start = end
        return requests

    def __init__(self, kv_cache_compression=None, kv_remember=None, audio_teacher=True):
        """Start with no retained model or render state."""
        self.cache = None
        self.caches = {}
        # Validated once, so a typo stops the render instead of quietly narrowing the
        # attention window.
        self.kv_remember = parse_kv_remember(kv_remember if kv_remember is not None else "1,-2,-1")
        self.branch = ()
        self.hook = None
        self.anchor = None
        self.origin = None
        self.layout = None
        self.video_start = 0
        self.request_video_start = None
        self.audio_start = 0
        self.clean = False
        self.commits = 0
        self.layer_count = 0
        self.video_shape = None
        self.enable_audio_teacher = bool(audio_teacher)
        self.audio_teacher = None
        self.teacher_milestones = None
        self.audio_first_milestones = {}
        self.audio_first_audio_latent = None
        self.audio_first_ready = False
        self.phase_audio_start = 0
        self.phase_audio_end = 0
        self.audio_scale = 1.0
        self.request_count = 0
        self.prepared_model = None
        self.reuse_preparation = False
        self.phase_profile = None
        self.debug_kv_table = False
        self.kv_cache_seconds = {}
        self.kv_cache_peak_stored_bytes = 0
        self.kv_cache_peak_raw_bytes = 0
        self.kv_cache_memory_history = []
        self.audio_kv_memory_history = []
        self.current_phase_number = 0
        self.current_phase_total = 0
        self.current_chunk_number = 0
        self.current_chunk_total = 0
        self.kv_cache_compression = _canonical_kv_compression_mode(kv_cache_compression or ("zstd lossless" if TOGGLE_TAOMATE_DIVERGENCY_COMPRESS_KV else "none"))
        if self.kv_cache_compression not in KV_CACHE_COMPRESSION_MODES:
            raise ValueError("unknown KV cache compression mode %r" % self.kv_cache_compression)

    @staticmethod
    def validate(guider):
        """Check the model interface used by the native H3 adapter."""
        model = guider.model_patcher.get_model_object("diffusion_model")
        if not isinstance(model, h3.MiniMaxH3Model):
            raise ValueError("TaoMate-H3 requires ComfyUI's native MiniMax H3 model")

    def patch_guider(self, guider):
        """Clone the patcher and install attention without editing ComfyUI files."""
        self.validate(guider)
        logging.info("TaoMate TOGGLE_TAOMATE_DIVERGENCY_CONDITION_ATTENDS_CURRENT_AV=%s", TOGGLE_TAOMATE_DIVERGENCY_CONDITION_ATTENDS_CURRENT_AV)
        logging.info("TaoMate TOGGLE_TAOMATE_DIVERGENCY_MOVE_PROMPT_REFERENCES=%s", TOGGLE_TAOMATE_DIVERGENCY_MOVE_PROMPT_REFERENCES)
        logging.info("TaoMate KV cache compression=%s", self.kv_cache_compression)
        logging.info("TaoMate TOGGLE_TAOMATE_DIVERGENCY_GPU_DECOMPRESS_KV=%s; CPU codec workers=%d", TOGGLE_TAOMATE_DIVERGENCY_GPU_DECOMPRESS_KV, TAOMATE_KV_CPU_WORKERS)
        logging.info("TaoMate audio teacher=%s", self.enable_audio_teacher)
        if self.enable_audio_teacher:
            from .taomate_audio_teacher import Base10AudioTeacher
            self.audio_teacher = Base10AudioTeacher(guider.model_patcher, lambda heads, head_dim, dtype: TeacherAudioKVCache(KVContract(local_heads=heads, head_dim=head_dim, dtype=dtype, device_type="cpu"), self.kv_cache_compression), ComfyStreamingHook)
        else:
            self.audio_teacher = None
        # Leave other preparation wrappers in control of their own lifecycle.
        self.reuse_preparation = not guider.model_patcher.get_all_wrappers(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING)
        result = copy.copy(guider)
        result.model_patcher = guider.model_patcher.clone()
        result.model_options = result.model_patcher.model_options
        model = result.model_patcher.get_model_object("diffusion_model")
        self.layer_count = len(model.blocks)
        for index, block in enumerate(model.blocks):
            result.model_patcher.add_object_patch("diffusion_model.blocks.%d.attn.forward" % index, self.attention_forward(block.attn, index))
        result.model_patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "hr_taomate_streaming", self.forward)
        result.model_patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "hr_taomate_preparation", self.prepare_sampling)
        return result

    def _record_kv_profile(self):
        """Add this phase's cache-only wall times to the render summary."""
        for name, values in (self.phase_profile or {}).items():
            if name.startswith("KV "):
                self.kv_cache_seconds[name] = self.kv_cache_seconds.get(name, 0.0) + values[0]

    def _all_kv_caches(self):
        """Return the independent video and teacher-audio stores owned by this render."""
        caches = [cache for cache, hook in self.caches.values()]
        teacher_cache = getattr(self.audio_teacher, "cache", None) if self.audio_teacher is not None else None
        if teacher_cache is not None:
            caches.append(teacher_cache)
        return caches

    def kv_cache_report(self):
        """Return retained cache bytes and accumulated cache operation time."""
        sizes = [cache.storage_bytes() for cache in self._all_kv_caches()]
        stored = sum(size[0] for size in sizes)
        raw = sum(size[1] for size in sizes)
        return {
            "compression": self.kv_cache_compression,
            "seconds": dict(self.kv_cache_seconds),
            "stored_bytes": stored,
            "raw_bytes": raw,
            "peak_stored_bytes": self.kv_cache_peak_stored_bytes,
            "peak_raw_bytes": self.kv_cache_peak_raw_bytes,
        }

    def kv_cache_memory_table(self):
        """Format every completed sub-chunk's retained-KV RAM measurement."""
        lines = [
            "TaoMate KV cache memory by completed sub-chunk:",
            "  chunk       codec                 retained CPU RAM    raw BF16 RAM      saved",
            "  ----------  --------------------  ------------------  ----------------  ------",
        ]
        for entry in self.kv_cache_memory_history:
            saved = 100.0 * (1.0 - entry["stored"] / entry["raw"]) if entry["raw"] else 0.0
            lines.append(
                "  C%d.%d/%d.%d     %-20s  %8.3f GiB        %8.3f GiB   %5.1f%%"
                % (entry["chunk"], entry["phase"], entry["chunk_total"], entry["phase_total"], self.kv_cache_compression, entry["stored"] / 1024 ** 3, entry["raw"] / 1024 ** 3, saved)
            )
        return "\n".join(lines)

    def audio_kv_cache_memory_table(self):
        """Format the teacher's complete audio-history KV memory table."""
        lines = [
            "TaoMate teacher audio KV cache by completed chunk:",
            "  chunk       codec                 retained CPU RAM    raw BF16 RAM      saved   groups  audio ticks",
            "  ----------  --------------------  ------------------  ----------------  ------  ------  -----------",
        ]
        for entry in self.audio_kv_memory_history:
            saved = 100.0 * (1.0 - entry["stored"] / entry["raw"]) if entry["raw"] else 0.0
            total = str(entry["chunk_total"]) if entry["chunk_total"] else "?"
            lines.append("  C%d/%-7s %-20s  %8.3f GiB        %8.3f GiB   %5.1f%%  %6d  %11d" % (entry["chunk"], total, self.kv_cache_compression, entry["stored"] / 1024 ** 3, entry["raw"] / 1024 ** 3, saved, entry["groups"], entry["ticks"]))
        return "\n".join(lines)

    def record_audio_kv_memory(self):
        """Record the teacher cache immediately after its clean commit finishes."""
        cache = getattr(self.audio_teacher, "cache", None) if self.audio_teacher is not None else None
        if cache is None:
            return
        stored, raw = cache.storage_bytes()
        self.audio_kv_memory_history.append({"chunk": self.current_chunk_number or self.request_count + 1, "chunk_total": self.current_chunk_total, "stored": stored, "raw": raw, "groups": len(cache._commit_token_counts), "ticks": cache.history_tokens // 2})

    def prepare_sampling(self, executor, model, noise_shape, conds, model_options=None, force_full_load=False, force_offload=False):
        """Reuse resident weights between phases without repeating native loading."""
        # ponytail: only plain single-device H3; controls/hooks retain native setup.
        simple = self.reuse_preparation and not force_full_load and not force_offload
        simple = simple and not (model_options or {}).get("multigpu_clones")
        simple = simple and not any(cond.get("control") is not None or cond.get("hooks") is not None for values in conds.values() for cond in values)
        required = comfy.sampler_helpers.estimate_memory(model, noise_shape, conds) if simple else None
        resident = any(loaded.model is model for loaded in comfy.model_management.current_loaded_models)
        cached = self.prepared_model
        if simple and resident and cached is not None and cached[0] is model and all(now <= before for now, before in zip(required, cached[1])):
            # The current phase must keep its own conditioning and latent shapes.
            return model.model, conds, []
        result = executor(model, noise_shape, conds, model_options=model_options, force_full_load=force_full_load, force_offload=force_offload)
        self.prepared_model = (model, required) if simple and not result[2] else None
        return result

    def forward(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        """Replace local RoPE positions with a single global media timeline."""
        video, audio = x[:2]
        if video.shape[0] != 1:
            raise ValueError("TaoMate-H3 supports one AV sample per render")
        payload = dict(minimax_payload or {})
        self.branch = tuple(transformer_options.get("cond_or_uncond", ()))
        text_t = context.shape[1]
        height, width = ((video.shape[-2] + 1) // 2 * 2, (video.shape[-1] + 1) // 2 * 2)
        signature = (text_t, video.shape[2], height, width, audio.shape[-1])
        # Rebuild from native conditioning; equal target shapes can have different references.
        self.layout = h3.PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        positions = self.layout.position_ids
        target_begin = next(begin for begin, end, kind in self.layout.segments if kind == "audio")
        local_origin = float(positions[target_begin, 0])
        if self.origin is None:
            self.origin = local_origin
        # Text and reference positions stay fixed throughout a request.
        prompt_start = self.video_start if self.request_video_start is None else self.request_video_start
        positions[:, 0] += self.origin + float(video_temporal_position(prompt_start)) - local_origin
        for begin, end, kind in self.layout.segments:
            # Remove only the group offset from references/text; timed keyframes keep it.
            if not TOGGLE_TAOMATE_DIVERGENCY_MOVE_PROMPT_REFERENCES and kind in ("text", "ref_img", "ref_audio"):
                positions[begin:end, 0] -= float(video_temporal_position(prompt_start))
            if kind == "video":
                times = torch.tensor([float(video_temporal_position(self.video_start + index)) + self.origin for index in range(video.shape[2])], dtype=positions.dtype)
                positions[begin:end, 0] = times.repeat_interleave(height * width // 4)
            elif kind == "audio":
                positions[begin:end, 0] = (torch.arange(audio.shape[-1], dtype=positions.dtype) + self.audio_start + self.origin).repeat(2)
        payload["layout"] = self.layout
        self.video_shape = tuple(video.shape)
        diagnostic = getattr(self, "diagnostic", None)
        if diagnostic is not None:
            diagnostic.capture(x, timestep, context, transformer_options, payload)
        return executor(x, timestep, context, transformer_options, minimax_payload=payload, **kwargs)

    def attention_forward(self, attention, layer):
        """Build an execution-local H3 attention replacement for one layer."""
        def forward(x, rope_freqs=None, transformer_options=None):
            """Conditions attend conditions; targets also attend retained AV history."""
            if not torch.is_tensor(x):
                raise ValueError("TaoMate-H3 cannot consume a competing low-memory attention patch")
            count = x.shape[0]
            q, k, v = attention.qkv_proj(x).split(attention.heads * attention.head_dim, dim=-1)
            v = v.reshape(count, attention.heads, attention.head_dim)
            if rope_freqs is not None:
                q = q.reshape(1, count, attention.heads, attention.head_dim)
                k = k.reshape(1, count, attention.heads, attention.head_dim)
                qw = comfy.model_management.cast_to(attention.q_norm.weight, device=x.device)
                kw = comfy.model_management.cast_to(attention.k_norm.weight, device=x.device)
                q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attention.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
                q, k = q[0], k[0]
            else:
                q = attention.q_norm(q.reshape(count, attention.heads, attention.head_dim))
                k = attention.k_norm(k.reshape(count, attention.heads, attention.head_dim))
            # CFG branches need independent history and clean commits.
            if self.branch not in self.caches:
                cache = VideoSubchunkKVCache(KVContract(local_heads=attention.heads, head_dim=attention.head_dim, dtype=k.dtype, device_type="cpu"), self.kv_cache_compression, self.kv_remember)
                self.caches[self.branch] = (cache, ComfyStreamingHook(cache))
            self.cache, self.hook = self.caches[self.branch]
            self.cache.on_status = self.report_status
            self.cache.profile = self.phase_profile
            if self.clean:
                label = "uncompressed" if self.kv_cache_compression == "none" else self.kv_cache_compression
                self.report_status("H3 clean pass / staging %s KV: layer %d/%d" % (label, layer + 1, len(MAIN_LAYER_NAMES)))
            if self.clean and not self.cache.clean_commit_active:
                self.cache.begin_clean_commit(self.cache.committed_blocks)
            tags = torch.empty(count, dtype=torch.long, device=x.device)
            commit_mask = torch.zeros(count, dtype=torch.bool, device=x.device)
            for begin, end, kind in self.layout.segments:
                tags[begin:end] = {"video": 0, "audio": 2}.get(kind, 1)
                commit_mask[begin:end] = kind in ("video", "audio")
            diagnostic = getattr(self, "diagnostic", None)
            if diagnostic is not None and layer == 0:
                diagnostic.routing(self.branch, tags, commit_mask, self.cache.history_tokens, TOGGLE_TAOMATE_DIVERGENCY_CONDITION_ATTENDS_CURRENT_AV)
            self.hook.activate(HookMode.CLEAN_COMMIT if self.clean else HookMode.NOISY)
            try:
                output = self.hook(attention=type("AttentionScale", (), {"softmax_scale": attention.head_dim ** -0.5})(), layer_name="blocks.%d.attn" % layer, query=q, key=k, value=v, token_tags=tags, commit_mask=commit_mask, cu_seqlens_host=(0, count))
            finally:
                self.hook.deactivate()
            return attention.out_proj(output.reshape(count, -1))
        return forward

    def renormalize(self, packed):
        """Match patch-feature statistics to the first clean video phase."""
        shape = self.video_shape
        count = math.prod(shape)
        video = packed[..., :count].reshape(shape)
        # Match native H3's spatial padding and crop after restoring patch rows.
        padded = comfy.ldm.common_dit.pad_to_patch_size(video.float(), (1, 2, 2))
        rows = h3.patchify_video(padded)
        rows = self._renorm_clean_video_rows(rows)
        result = packed.clone()
        restored = h3.unpatchify_video(rows, shape[2], padded.shape[3] // 2, padded.shape[4] // 2)
        result[..., :count] = restored[..., :shape[3], :shape[4]].reshape(1, -1)
        return result

    def _renorm_clean_video_rows(self, rows):
        """Match generated blocks to persistent block-zero statistics."""

        current = rows.detach().float()
        mean = current.mean(dim=0, keepdim=True)
        std = current.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        if self.anchor is None:
            self.anchor = (mean, std)
            return rows
        anchor_mean, anchor_std = self.anchor
        normalized = (current - mean).div(std).mul(anchor_std).add(anchor_mean)
        return normalized.to(dtype=rows.dtype)

    def sample(self, model, x, sigmas, extra_args=None, callback=None, disable=None, sampler_function=sample_euler, **sampler_options):
        """Follow supplied sigmas, renormalize, then capture clean attention history."""
        guided = model if self.teacher_milestones is None else TeacherGuidedModel(model, self, sigmas, x)
        # Invoke the selected solver once: splitting intervals would reset multistep history.
        started = (time.perf_counter(), time.process_time())
        result = sampler_function(guided, x, sigmas, extra_args=extra_args, callback=callback, disable=disable, **sampler_options)
        _profile_add(self.phase_profile, "denoise solver", started)
        if self.teacher_milestones is not None:
            result = result.clone()
            result[..., math.prod(self.video_shape):] = guided.audio_at(len(sigmas) - 1, result)
        self.report_status("TaoMate: matching clean video statistics")
        started = (time.perf_counter(), time.process_time())
        result = self.renormalize(result)
        _profile_add(self.phase_profile, "video renormalization", started)
        self.clean = True
        try:
            self.report_status("H3 clean pass: preparing KV cache")
            started = (time.perf_counter(), time.process_time())
            model(result, result.new_zeros([result.shape[0]]), **(extra_args or {}))
            _profile_add(self.phase_profile, "clean H3 pass", started)
            for cache, hook in self.caches.values():
                if cache.clean_commit_active:
                    cache.commit()
                    self.report_status("KV cache: checking anchor and recent history retention")
                    cache.retain_sink_and_recent_commits()
            sizes = [cache.storage_bytes() for cache in self._all_kv_caches()]
            stored, raw = sum(size[0] for size in sizes), sum(size[1] for size in sizes)
            self.kv_cache_peak_stored_bytes = max(self.kv_cache_peak_stored_bytes, stored)
            self.kv_cache_peak_raw_bytes = max(self.kv_cache_peak_raw_bytes, raw)
            self.kv_cache_memory_history.append({"chunk": self.current_chunk_number, "chunk_total": self.current_chunk_total, "phase": self.current_phase_number, "phase_total": self.current_phase_total, "stored": stored, "raw": raw})
            logging.info("TaoMate retained CPU KV: %.3f GiB stored / %.3f GiB raw, %.1f%% saved across %d branches. Staging and model weights are additional.", stored / 1024 ** 3, raw / 1024 ** 3, 100 * (1 - stored / raw) if raw else 0, len(self.caches))
            if self.debug_kv_table:
                logging.info("\n%s", self.kv_cache_memory_table())
            self.report_status("KV cache ready: %.2f GiB stored / %.2f GiB raw" % (stored / 1024 ** 3, raw / 1024 ** 3))
        finally:
            self.clean = False
            for cache, hook in self.caches.values():
                if cache.clean_commit_active:
                    cache.rollback()
        return result

    def begin_chunk(self, chunk):
        """Start the next phase at its actual global AV position."""
        self.video_start = chunk["video_start"]
        self.audio_start = chunk["audio_start"]
        self.layout = None

    @staticmethod
    def decode_video_timeline(decode, segments, expected_frames):
        """Decode assembled new-media latents once, without group transport halos."""
        frames = decode(torch.cat(segments, dim=2)).detach().to(device="cpu", dtype=torch.float32)
        if int(frames.shape[0]) != int(expected_frames):
            raise ValueError("TaoMate continuous video decode returned %d frames; expected %d" % (frames.shape[0], expected_frames))
        return frames

    @staticmethod
    def decode_audio_timeline(audio_vae, segments):
        """Mirror upstream publication: join clean latents, then decode once."""
        # No per-group waveform normalization or trimming: both create new seams.
        latent = torch.cat(segments, dim=-1)
        latent = latent.to(device=getattr(getattr(audio_vae, "patcher", None), "load_device", latent.device))
        waveform = audio_vae.decode(latent).movedim(-1, 1)
        sample_rate = int(getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 32000)))
        return waveform.detach().to(device="cpu", dtype=torch.float32), sample_rate

    @staticmethod
    def decode_audio_preview_segment(audio_vae, current_latent, previous_latent=None, context_ticks=0, latent_fps=40):
        """Decode a segment with prior latent context, then discard that audio prefix."""
        context_ticks = max(0, int(context_ticks))
        if context_ticks and (previous_latent is None or previous_latent.shape[-1] < context_ticks):
            raise ValueError("Audio preview is missing the preceding latent context")
        context = previous_latent[..., -context_ticks:] if context_ticks else None
        waveform, sample_rate = TaoMateStreaming.decode_audio_timeline(
            audio_vae,
            [context, current_latent] if context is not None else [current_latent],
        )
        trim_samples = round(context_ticks * sample_rate / float(latent_fps))
        if trim_samples >= waveform.shape[-1] and trim_samples:
            raise ValueError("Audio preview context consumes the decoded segment")
        return waveform[..., trim_samples:], sample_rate

    def prepare_audio_first(self, conditionings, noise, video, chunks, sigmas, video_shift, audio_shift, on_status=None, on_progress=None, on_chunk_complete=None, on_audio_candidate=None, start_index=0, prefix_segments=None, prefix_origin=None, prime_records=None, on_kv_commit=None, generate_count=None):
        """Generate each request's audio from its own prompt on the global clock.

        ``start_index`` resumes a pass whose earlier chunks are already settled:
        their clean rows arrive as ``prefix_segments``, their attention state as
        ``prime_records``, and ``prefix_origin`` restores the rope origin the
        original pass used so the continuation lands on the same coordinates.
        """
        if self.audio_teacher is None:
            return None
        start_index = int(start_index)
        if start_index < 0 or start_index > len(chunks):
            raise ValueError("TaoMate audio teacher resume point is out of range")
        if not callable(conditionings) and len(conditionings) != len(chunks):
            raise ValueError("TaoMate audio teacher needs one conditioning per chunk")
        clean_segments = list(prefix_segments or [])
        if len(clean_segments) != start_index:
            raise ValueError("a resumed TaoMate teacher pass needs one clean segment per skipped chunk")
        if prefix_origin is not None:
            self.audio_teacher.audio_time_origin = int(prefix_origin)
        if prime_records:
            self.audio_teacher.pending_prime = list(prime_records)
        if on_kv_commit is not None:
            self.audio_teacher.on_kv_commit = on_kv_commit
        # A resumed pass starts from the caller's restored prefix states: the video
        # pass pops one per chunk, including the chunks this pass is not sampling.
        # The caller may also leave states for the chunks after the ones generated
        # here, which is how an edit before them keeps their approved audio.
        generated_end = len(chunks) if generate_count is None else min(len(chunks), start_index + max(0, int(generate_count)))
        self.audio_first_milestones = {
            index: milestones for index, milestones in self.audio_first_milestones.items()
            if index < start_index or index >= generated_end
        }
        total_chunks = len(chunks)
        steps = max(0, len(self.audio_teacher.guidance_schedule(sigmas, video_shift, audio_shift)[0]) - 1)
        with tqdm(total=(generated_end - start_index) * steps, desc="TaoMate: audio teacher", unit="step", leave=True, disable=not comfy.utils.PROGRESS_BAR_ENABLED) as progress:
            for index, chunk in enumerate(chunks):
                if index < start_index or index >= generated_end:
                    continue
                self.current_chunk_number = index + 1
                self.current_chunk_total = total_chunks
                progress.set_postfix_str("chunk %d/%d" % (index + 1, total_chunks), refresh=False)
                if on_status is not None:
                    on_status("TaoMate: audio teacher %d/%d" % (index + 1, total_chunks))
                if index and index % 12 == 0 and self.audio_teacher.cache is not None:
                    self.audio_teacher.cache.drop_audio_history()
                start = int(chunk["audio_start"])
                end = int(chunk["audio_end"])
                context = int(chunk["context_audio_t"])
                if end <= start or start != (int(chunks[index - 1]["audio_end"]) if index else 0) or end > noise.shape[-1]:
                    raise ValueError("TaoMate audio teacher chunks must cover contiguous global audio ticks")

                def step_progress(completed, step_total):
                    progress.update(1)
                    if on_progress is not None:
                        on_progress(index + 1, total_chunks, completed, step_total)

                # Global noise has no synthetic prefix; context is used only
                # when decoding this segment with its preceding latent tail.
                conditioning = conditionings(index) if callable(conditionings) else conditionings[index]
                previous_audio = torch.cat(clean_segments, dim=-1) if clean_segments and context else None
                cache = self.audio_teacher.cache if on_audio_candidate is not None else None
                checkpoint = cache.checkpoint() if cache is not None else None
                anchor = self.audio_teacher.audio_anchor if on_audio_candidate is not None else None
                time_origin = self.audio_teacher.audio_time_origin if on_audio_candidate is not None else None
                milestones = self.audio_teacher.generate(conditioning, noise[..., start:end], video.shape[-2], video.shape[-1], sigmas, video_shift, audio_shift, start, progress_callback=step_progress)
                for _retry in range(TAOMATE_AUDIO_TAKE_RETRIES):
                    if on_audio_candidate is None:
                        break
                    retry_conditioning = on_audio_candidate(index, milestones[-1], previous_audio, context)
                    if retry_conditioning is None:
                        break
                    # ponytail: a couple of bounded retakes, because the caller decides
                    # whether the take matched; accepting the last one keeps inference
                    # finite even when Whisper stays uncertain.
                    progress.total += steps
                    progress.refresh()
                    if checkpoint is None:
                        self.audio_teacher.close()
                    else:
                        self.audio_teacher.cache.restore_checkpoint(checkpoint)
                    self.audio_teacher.audio_anchor = anchor
                    self.audio_teacher.audio_time_origin = time_origin
                    # Keep the original realization: the caller's regrouping is the
                    # correction, while a different sample can turn an almost-correct
                    # take into a different performance.
                    milestones = self.audio_teacher.generate(retry_conditioning, noise[..., start:end], video.shape[-2], video.shape[-1], sigmas, video_shift, audio_shift, start, progress_callback=step_progress)
                self.audio_first_milestones[index] = milestones
                current_audio = milestones[-1]
                if current_audio.shape[-1] != end - start:
                    raise ValueError("TaoMate audio teacher changed the segment's tick count")
                if on_chunk_complete is not None:
                    on_chunk_complete(index, current_audio, previous_audio, context)
                clean_segments.append(current_audio)
                self.record_audio_kv_memory()
        self.audio_first_audio_latent = torch.cat(clean_segments, dim=-1) if clean_segments else None
        self.audio_first_ready = True
        # Only the captured states are needed by video sampling after this pass.
        self.audio_teacher.close()
        return self.audio_first_audio_latent

    def execute_chunk(self, execute_sampler, noise_factory, seed, noise, guider, sigmas, latent, chunk, on_subchunk=None, sampler=None, on_subchunk_start=None, on_status=None, debug_timing=False, on_audio_teacher=None, on_audio_progress=None, audio_conditioning=None, on_audio_candidate=None, phase_conditionings=None):
        """Sample only new media; prepend historical tokens for VAE decoding only."""
        self.on_status = on_status
        self.debug_kv_table = bool(debug_timing)
        video, audio = latent["samples"].unbind()
        vn, an = noise.unbind()
        vt, at = chunk["context_video_t"], chunk["context_audio_t"]
        self.request_video_start = chunk["video_start"]
        if not self.audio_first_ready and self.request_count and self.request_count % 12 == 0:
            for cache, hook in self.caches.values():
                cache.drop_audio_history()
        if self.audio_first_ready:
            self.teacher_milestones = self.audio_first_milestones.pop(self.current_chunk_number - 1)
            sampling = guider.model_patcher.get_model_object("model_sampling")
            self.audio_scale = float(sampling.audio_scale)
        elif self.audio_teacher is not None:
            self.report_status("TaoMate: generating teacher audio for this chunk")
            positive = audio_conditioning if audio_conditioning is not None else guider.original_conds["positive"][0]
            sampling = guider.model_patcher.get_model_object("model_sampling")
            video_shift = float(sampling.shift)
            audio_shift = float(sampling.audio_shift if sampling.audio_shift is not None else 3.0)
            teacher_steps = max(0, len(self.audio_teacher.guidance_schedule(sigmas, video_shift, audio_shift)[0]) - 1)
            with tqdm(total=teacher_steps, desc="TaoMate: audio teacher %d/%d" % (self.current_chunk_number, self.current_chunk_total), unit="step", leave=True, disable=not comfy.utils.PROGRESS_BAR_ENABLED) as progress:
                def teacher_step_progress(completed, step_total):
                    progress.update(1)
                    if on_audio_progress is not None:
                        on_audio_progress(completed, step_total)

                cache = self.audio_teacher.cache if on_audio_candidate is not None else None
                checkpoint = cache.checkpoint() if cache is not None else None
                anchor = self.audio_teacher.audio_anchor if on_audio_candidate is not None else None
                time_origin = self.audio_teacher.audio_time_origin if on_audio_candidate is not None else None
                self.teacher_milestones = self.audio_teacher.generate(positive, an[..., at:], video.shape[-2], video.shape[-1], sigmas, video_shift, audio_shift, chunk["audio_start"], progress_callback=teacher_step_progress)
                for _retry in range(TAOMATE_AUDIO_TAKE_RETRIES):
                    if on_audio_candidate is None:
                        break
                    retry_conditioning = on_audio_candidate(self.current_chunk_number - 1, self.teacher_milestones[-1])
                    if retry_conditioning is None:
                        break
                    progress.total += teacher_steps
                    progress.refresh()
                    if checkpoint is None:
                        self.audio_teacher.close()
                    else:
                        self.audio_teacher.cache.restore_checkpoint(checkpoint)
                    self.audio_teacher.audio_anchor = anchor
                    self.audio_teacher.audio_time_origin = time_origin
                    self.teacher_milestones = self.audio_teacher.generate(retry_conditioning, an[..., at:], video.shape[-2], video.shape[-1], sigmas, video_shift, audio_shift, chunk["audio_start"], progress_callback=teacher_step_progress)
            self.audio_scale = float(sampling.audio_scale)
            self.record_audio_kv_memory()
            if self.debug_kv_table:
                logging.info("\n%s", self.audio_kv_cache_memory_table())
            if on_audio_teacher is not None:
                on_audio_teacher(self.current_chunk_number - 1, self.teacher_milestones[-1])
        self.prepared_model = None
        output_video, output_audio = [], []
        # All phases share the same guider conditioning, encoded once per request,
        # unless the caller gave a sub-chunk its own: a sub-chunk whose audio is silent
        # has no business being told the chunk's dialogue, and one that speaks keeps it.
        phases = chunk.get("phases", (chunk,))
        phase_conditionings = phase_conditionings or {}
        chunk_conds = getattr(guider, "original_conds", None)
        with tqdm(total=len(phases), desc="TaoMate group %d: video sub-chunks" % (self.request_count + 1), unit="sub-chunk", leave=True, disable=not comfy.utils.PROGRESS_BAR_ENABLED) as progress:
            for phase_number, phase in enumerate(phases, 1):
                logging.info("TaoMate group %d: video sub-chunk %d/%d", self.request_count + 1, phase_number, len(phases))
                self.current_phase_number = phase_number
                self.current_phase_total = len(phases)
                phase_started = (time.perf_counter(), time.process_time())
                # Always retain cache timings for the final render report; debug
                # only controls the per-phase console detail.
                self.phase_profile = {}
                self.begin_chunk(phase)
                if on_subchunk_start is not None:
                    on_subchunk_start(phase)
                v0 = vt + phase["video_start"] - chunk["video_start"]
                v1 = vt + phase["video_end"] - chunk["video_start"]
                a0 = at + phase["audio_start"] - chunk["audio_start"]
                a1 = at + phase["audio_end"] - chunk["audio_start"]
                self.phase_audio_start = a0 - at
                self.phase_audio_end = a1 - at
                target = dict(latent)
                target["samples"] = comfy.nested_tensor.NestedTensor((video[:, :, v0:v1], audio[..., a0:a1]))
                # Guidance splits packed AV before the first model forward; set each phase's shape now.
                self.video_shape = tuple(video[:, :, v0:v1].shape)
                target_noise = comfy.nested_tensor.NestedTensor((vn[:, :, v0:v1], an[..., a0:a1]))
                # A silent sub-chunk's own text, or the chunk's conditioning again for
                # every other sub-chunk, so one silent phase never leaks into the next.
                if phase_conditionings:
                    guider.original_conds = phase_conditionings.get(phase_number, chunk_conds)
                selected = self.wrap_sampler(sampler) if sampler is not None else comfy.samplers.KSAMPLER(self.sample)
                sampler_started = (time.perf_counter(), time.process_time())
                result, _ = execute_sampler(noise_factory(seed, target_noise), guider, selected, sigmas, target)
                _profile_add(self.phase_profile, "Comfy sampler total", sampler_started)
                generated_video, generated_audio = result["samples"].unbind()
                if self.teacher_milestones is not None:
                    expected = self.teacher_milestones[-1][..., self.phase_audio_start:self.phase_audio_end].to(generated_audio)
                    # Remove only the known roundoff from native audio carry/un-carry.
                    roundtrip = (expected * self.audio_scale) * (1.0 / self.audio_scale)
                    if not torch.equal(generated_audio, expected) and not torch.equal(generated_audio, roundtrip):
                        raise RuntimeError("Published TaoMate audio differs from the teacher clean audio latent")
                    generated_audio = expected.clone()
                output_video.append(generated_video)
                output_audio.append(generated_audio)
                progress.update(1)
                if on_subchunk is not None:
                    callback_started = (time.perf_counter(), time.process_time())
                    on_subchunk(phase["frame_end"] - self.frames(chunk["video_start"]))
                    _profile_add(self.phase_profile, "preview publication", callback_started)
                self._record_kv_profile()
                if debug_timing:
                    total_wall = time.perf_counter() - phase_started[0]
                    total_cpu = time.process_time() - phase_started[1]
                    detail = "; ".join("%s %.3fs wall / %.3fs CPU" % (name, wall, cpu) for name, (wall, cpu) in self.phase_profile.items())
                    logging.info("TaoMate profile group %d sub-chunk %d/%d: total %.3fs wall / %.3fs CPU; %s", self.request_count + 1, phase_number, len(phases), total_wall, total_cpu, detail or "no measured operations")
        self.report_status("TaoMate: assembling sub-chunk video/audio latents")
        generated_video = torch.cat(output_video, dim=2)
        generated_audio = torch.cat(output_audio, dim=-1)
        if self.teacher_milestones is not None:
            expected = self.teacher_milestones[-1].to(generated_audio)
            if not torch.equal(generated_audio, expected):
                raise RuntimeError("Published TaoMate audio differs from the teacher clean audio latent")
            self.audio_teacher.receipt["published_clean_audio_exact_match"] = True
            logging.info("TaoMate teacher clean audio exact match: True")
            self.teacher_milestones = None
        result["samples"] = comfy.nested_tensor.NestedTensor((torch.cat((video[:, :, :vt].to(generated_video), generated_video), dim=2), torch.cat((audio[..., :at].to(generated_audio), generated_audio), dim=-1)))
        self.request_count += 1
        self.prepared_model = None
        return result, dict(result)

    def report_status(self, message):
        """Forward backend stages to the current preview execution."""
        callback = getattr(self, "on_status", None)
        if callback is not None:
            callback(message)

    def wrap_sampler(self, sampler):
        """Retain the input sampler and options, adding guidance and clean KV capture."""
        if not hasattr(sampler, "sampler_function"):
            raise TypeError("TaoMate requires a ComfyUI sampler exposing sampler_function; the supplied custom sampler cannot be wrapped.")
        selected = copy.copy(sampler)
        original = sampler.sampler_function

        def sample(*args, **kwargs):
            """Delegate the full schedule to the original solver without restarting it."""
            return self.sample(*args, sampler_function=original, **kwargs)

        selected.sampler_function = sample
        return selected

    def close(self):
        """Release potentially large CPU attention histories after any render exit."""
        for cache, hook in self.caches.values():
            cache.clear()
        self.caches.clear()
        self.prepared_model = None
        self.teacher_milestones = None
        self.audio_first_milestones.clear()
        self.audio_first_audio_latent = None
        self.audio_first_ready = False
        if self.audio_teacher is not None:
            self.audio_teacher.close()
        self.anchor = None
        self.layout = None
