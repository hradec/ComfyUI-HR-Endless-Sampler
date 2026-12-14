"""HR Endless OpenH3 Patch — LMS Sharp 50-block AdaLN curve branches for MiniMax H3.

Implements NVlabs Open-H3-Regenerate-2K's `CurveLinear` AdaLN curve branches
(`sharp_curve_branches.safetensors` + `[1025, 8]` `adaln_t_table`) for native ComfyUI
MiniMax H3 models (both curve-form checkpoints like Comfy-Org/PRISM and non-curve
checkpoints like Singularity/base MiniMax-H3, and both stock forward and
HREndlessChunkPerLayerPatch in any node wiring order).

Zero-config by default: automatically finds or downloads `sharp_curve_branches.safetensors`
into `models/model_patches/` and automatically finds or byte-range-fetches the 32.8 KB
`adaln_t_table.bin` into the exact same folder as the `.safetensors` file.

Works as a ComfyUI MODEL patch node, an importable Python module, and a standalone CLI tool.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import struct
import sys
import urllib.request

import torch
import torch.nn.functional as F

try:
    import comfy.model_management
    import comfy.patcher_extension
    import comfy.utils
    import folder_paths
except ImportError:
    comfy = None
    folder_paths = None


AUTO_CURVE_CHOICE = "auto (Open-H3 sharp_curve_branches)"
_CURVE_FILENAME = "sharp_curve_branches.safetensors"
_TABLE_FILENAME = "adaln_t_table.bin"
_CURVE_DOWNLOAD_URL = "https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K/resolve/main/lora/sharp_curve_branches.safetensors"
_CURVE_EXPECTED_SHA256 = "26ff1c4ea50fc5b0cea252912b67ec308a65d534cef026ef56f415ae92102e4e"
_TABLE_SOURCE_URL = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
_EXPECTED_TABLE_ROWS = 1025
_EXPECTED_TABLE_DIM = 8
_EXPECTED_TABLE_BYTES = _EXPECTED_TABLE_ROWS * _EXPECTED_TABLE_DIM * 4
_EXPECTED_TABLE_SHA256 = "c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7"
_WRAPPER_PREFIX = "hr_sharp_curve_"
_BLOCK_KEY_RE = re.compile(r"^(?:transformer\.transformer_blocks|diffusion_model\.blocks|model\.diffusion_model\.blocks|blocks)\.(\d+)\.adaln_proj\.linear\.(curve_[AB])(?:\.weight)?$")


def _hf_auth_token():
    """Return an optional Hugging Face token from the process environment."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _load_safetensors_raw(path):
    """Load tensors from a safetensors file via ComfyUI utils or safetensors.torch."""
    if comfy is not None:
        return comfy.utils.load_torch_file(path, safe_load=True)
    from safetensors.torch import load_file
    return load_file(path, device="cpu")


def _http_read_range(url, start, length, token=None):
    """Fetch an exact byte range from an HTTP(S) resource without downloading the whole file."""
    headers = {"Range": "bytes={0}-{1}".format(start, start + length - 1), "Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer {0}".format(token)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        if response.status != 206:
            raise RuntimeError("Server ignored HTTP Range request (status {0}); refusing full download.".format(response.status))
        data = response.read(length + 1)
    if len(data) != length:
        raise RuntimeError("Truncated HTTP Range response: expected {0} bytes, got {1}.".format(length, len(data)))
    return data


def download_adaln_table(dest_path, url=_TABLE_SOURCE_URL, expected_sha256=_EXPECTED_TABLE_SHA256, token=None):
    """Download only the 32.8 KB [1025, 8] float32 adaln_t_table tensor via HTTP Range and verify SHA256."""
    tok = token if token is not None else _hf_auth_token()
    header_len = struct.unpack("<Q", _http_read_range(url, 0, 8, tok))[0]
    header = json.loads(_http_read_range(url, 8, header_len, tok).decode("utf-8"))
    meta = header.get("adaln_t_table")
    if not meta or meta.get("dtype") != "F32" or meta.get("shape") != [_EXPECTED_TABLE_ROWS, _EXPECTED_TABLE_DIM]:
        raise ValueError("Unexpected remote adaln_t_table format: {0}".format(meta))
    start, end = meta["data_offsets"]
    raw = _http_read_range(url, 8 + header_len + start, end - start, tok)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != _EXPECTED_TABLE_BYTES or (expected_sha256 and digest != expected_sha256):
        raise ValueError("Downloaded adaln_t_table failed integrity check (bytes={0}, sha256={1}).".format(len(raw), digest))
    dest_dir = os.path.dirname(os.path.abspath(dest_path))
    if dest_dir and not os.path.isdir(dest_dir):
        os.makedirs(dest_dir)
    part_path = "{0}.part.{1}".format(dest_path, os.getpid())
    with open(part_path, "wb") as stream:
        stream.write(raw)
    os.replace(part_path, dest_path)
    logging.info("[HR Endless OpenH3 Patch] Downloaded verified %s (%d bytes) to %s", _TABLE_FILENAME, len(raw), dest_path)
    return dest_path


def download_curve_branches(dest_path, url=_CURVE_DOWNLOAD_URL, expected_sha256=_CURVE_EXPECTED_SHA256, token=None):
    """Download sharp_curve_branches.safetensors atomically and verify its SHA256 digest."""
    tok = token if token is not None else _hf_auth_token()
    headers = {}
    if tok:
        headers["Authorization"] = "Bearer {0}".format(tok)
    dest_dir = os.path.dirname(os.path.abspath(dest_path))
    if dest_dir and not os.path.isdir(dest_dir):
        os.makedirs(dest_dir)
    part_path = "{0}.part.{1}".format(dest_path, os.getpid())
    hasher = hashlib.sha256()
    req = urllib.request.Request(url, headers=headers)
    logging.info("[HR Endless OpenH3 Patch] Downloading %s to %s ...", _CURVE_FILENAME, dest_path)
    with urllib.request.urlopen(req, timeout=600) as response:
        with open(part_path, "wb") as out_stream:
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                out_stream.write(chunk)
    digest = hasher.hexdigest()
    if expected_sha256 and digest != expected_sha256:
        if os.path.exists(part_path):
            os.remove(part_path)
        raise ValueError("Downloaded {0} SHA256 mismatch: expected {1}, got {2}".format(_CURVE_FILENAME, expected_sha256, digest))
    os.replace(part_path, dest_path)
    logging.info("[HR Endless OpenH3 Patch] Verified %s (sha256=%s)", dest_path, digest[:12])
    return dest_path


def extract_adaln_table_from_checkpoint(checkpoint_path, out_bin_path):
    """Extract the raw float32 [1025, 8] adaln_t_table buffer from an H3 safetensors checkpoint."""
    with open(checkpoint_path, "rb") as stream:
        header_len = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_len).decode("utf-8"))
        table_key = None
        for candidate in ("adaln_t_table", "diffusion_model.adaln_t_table", "model.diffusion_model.adaln_t_table"):
            if candidate in header:
                table_key = candidate
                break
        if table_key is None:
            raise ValueError("Checkpoint has no adaln_t_table tensor: {0}".format(checkpoint_path))
        meta = header[table_key]
        if meta.get("dtype") != "F32" or meta.get("shape") != [_EXPECTED_TABLE_ROWS, _EXPECTED_TABLE_DIM]:
            raise ValueError("Unexpected adaln_t_table format in {0}: {1}".format(checkpoint_path, meta))
        start, end = meta["data_offsets"]
        stream.seek(8 + header_len + start)
        raw = stream.read(end - start)
    if len(raw) != _EXPECTED_TABLE_BYTES:
        raise ValueError("Unexpected adaln_t_table byte size: {0}".format(len(raw)))
    out_dir = os.path.dirname(os.path.abspath(out_bin_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_bin_path, "wb") as out_stream:
        out_stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


class SharpCurveTable:
    """Loads and interpolates the [1025, 8] float32 AdaLN curve table identically to NVlabs & ComfyUI."""

    def __init__(self, table_tensor):
        """Store a contiguous CPU float32 [N, 8] curve table tensor."""
        if table_tensor.ndim != 2 or table_tensor.shape[1] != _EXPECTED_TABLE_DIM:
            raise ValueError("Expected adaln_t_table shape [N, 8], got {0}".format(tuple(table_tensor.shape)))
        self.table = table_tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()

    @classmethod
    def from_file(cls, path):
        """Load a curve table from a raw float32 .bin file or a .safetensors file."""
        if path.endswith(".safetensors"):
            tensors = _load_safetensors_raw(path)
            for key in ("adaln_t_table", "diffusion_model.adaln_t_table", "model.diffusion_model.adaln_t_table"):
                if key in tensors:
                    return cls(tensors[key])
            raise ValueError("No adaln_t_table tensor found in {0}".format(path))
        with open(path, "rb") as stream:
            raw = bytearray(stream.read())
        if len(raw) % (_EXPECTED_TABLE_DIM * 4) != 0 or len(raw) == 0:
            raise ValueError("Invalid adaln_t_table binary size ({0} bytes) in {1}".format(len(raw), path))
        rows = len(raw) // (_EXPECTED_TABLE_DIM * 4)
        tensor = torch.frombuffer(raw, dtype=torch.float32).reshape(rows, _EXPECTED_TABLE_DIM).clone()
        return cls(tensor)

    def interpolate(self, unique_t, device):
        """Interpolate curve coordinates [M, 8] for timestep values t in [0, 1] (matching MiniMaxH3Model)."""
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        table = self.table.to(device=device, dtype=torch.float32)
        pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        frac = (pos - i0).unsqueeze(1)
        return torch.lerp(table[i0], table[i0 + 1], frac)


class SharpCurveBranches:
    """Stores per-block (curve_A [rank, 8], curve_B [out_features, rank]) pairs on CPU."""

    def __init__(self, pairs, source_path=""):
        """Store validated {block_index: (curve_a_fp32, curve_b_fp32)} mapping."""
        self.pairs = pairs
        self.source_path = source_path

    @classmethod
    def from_file(cls, path):
        """Parse sharp_curve_branches.safetensors in Diffusers or ComfyUI naming."""
        raw = _load_safetensors_raw(path)
        grouped = {}
        for key, tensor in raw.items():
            match = _BLOCK_KEY_RE.match(key)
            if match is None:
                continue
            block_idx = int(match.group(1))
            role = match.group(2)
            if block_idx not in grouped:
                grouped[block_idx] = {}
            grouped[block_idx][role] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        pairs = {}
        for block_idx in sorted(grouped.keys()):
            entry = grouped[block_idx]
            if "curve_A" not in entry or "curve_B" not in entry:
                raise ValueError("Incomplete curve_A/curve_B pair for block {0} in {1}".format(block_idx, path))
            curve_a = entry["curve_A"]
            curve_b = entry["curve_B"]
            if curve_a.ndim != 2 or curve_b.ndim != 2 or curve_a.shape[1] != _EXPECTED_TABLE_DIM or curve_b.shape[1] != curve_a.shape[0]:
                raise ValueError("Invalid curve shapes for block {0}: A={1}, B={2}".format(block_idx, tuple(curve_a.shape), tuple(curve_b.shape)))
            pairs[block_idx] = (curve_a, curve_b)
        if not pairs:
            raise ValueError("No LMS Sharp curve_A/curve_B AdaLN tensors found in {0}".format(path))
        return cls(pairs, source_path=path)

    def delta_for_block(self, block_idx, coords, strength, out_dtype):
        """Compute strength * B(A(coords)) on coords.device and cast to out_dtype."""
        curve_a, curve_b = self.pairs[block_idx]
        dev = coords.device
        # Keep only one block's low-rank factor on GPU at a time (~24 MB fp32) for ~0 MB persistent VRAM.
        hidden = F.linear(coords.to(dtype=torch.float32), curve_a.to(device=dev, dtype=torch.float32))
        delta = F.linear(hidden, curve_b.to(device=dev, dtype=torch.float32))
        if strength != 1.0:
            delta = delta * float(strength)
        return delta.to(dtype=out_dtype)


def _default_curve_dir():
    """Return the preferred directory for storing sharp_curve_branches.safetensors and adaln_t_table.bin."""
    if folder_paths is not None:
        for folder_name in ("model_patches", "loras"):
            if folder_name in folder_paths.folder_names_and_paths:
                dirs = folder_paths.get_folder_paths(folder_name)
                if dirs:
                    return dirs[0]
    plugin_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(plugin_root, "assets")


def _discover_curve_files():
    """Return available curve safetensors choices, always putting auto download first."""
    choices = [AUTO_CURVE_CHOICE]
    if folder_paths is None:
        return choices
    found = []
    seen = set()
    for folder_name in ("model_patches", "loras"):
        if folder_name not in folder_paths.folder_names_and_paths:
            continue
        for rel in folder_paths.get_filename_list(folder_name):
            if not rel.lower().endswith(".safetensors"):
                continue
            label = "{0}/{1}".format(folder_name, rel)
            if label not in seen:
                seen.add(label)
                found.append(label)
    # Bubble files containing 'curve' or 'sharp' to the top below 'auto'.
    found.sort(key=lambda item: (0 if ("curve" in item.lower() or "sharp" in item.lower()) else 1, item.lower()))
    choices.extend(found)
    return choices


def _find_existing_default_curve():
    """Search ComfyUI model_patches and loras folders for an already-installed sharp_curve_branches.safetensors."""
    if folder_paths is not None:
        for folder_name in ("model_patches", "loras"):
            if folder_name not in folder_paths.folder_names_and_paths:
                continue
            direct = folder_paths.get_full_path(folder_name, _CURVE_FILENAME)
            if direct is not None and os.path.isfile(direct):
                return direct
            for rel in folder_paths.get_filename_list(folder_name):
                if os.path.basename(rel) == _CURVE_FILENAME:
                    full = folder_paths.get_full_path(folder_name, rel)
                    if full is not None and os.path.isfile(full):
                        return full
    fallback = os.path.join(_default_curve_dir(), _CURVE_FILENAME)
    if os.path.isfile(fallback):
        return fallback
    return None


def _resolve_curve_file(curve_file, auto_download=True):
    """Resolve curve_file ('auto', folder-prefixed choice, or path), auto-downloading default when absent."""
    if not curve_file or curve_file == AUTO_CURVE_CHOICE:
        existing = _find_existing_default_curve()
        if existing is not None:
            return existing
        dest = os.path.join(_default_curve_dir(), _CURVE_FILENAME)
        if not auto_download:
            raise FileNotFoundError("Sharp curve file not found: {0}".format(dest))
        return download_curve_branches(dest)
    if os.path.isfile(curve_file):
        return curve_file
    if folder_paths is not None:
        for folder_name in ("model_patches", "loras"):
            prefix = folder_name + "/"
            if curve_file.startswith(prefix):
                rel = curve_file[len(prefix):]
                full = folder_paths.get_full_path(folder_name, rel)
                if full is not None and os.path.isfile(full):
                    return full
        for folder_name in ("model_patches", "loras"):
            if folder_name in folder_paths.folder_names_and_paths:
                full = folder_paths.get_full_path(folder_name, curve_file)
                if full is not None and os.path.isfile(full):
                    return full
    raise FileNotFoundError("Sharp curve file not found: {0}".format(curve_file))


def _resolve_adaln_table(diffusion_model, curve_file_path, auto_download=True):
    """Find the [1025, 8] adaln_t_table from the model buffer or same folder as curve_file, auto-downloading if missing."""
    # Curve-form ComfyUI checkpoints (Comfy-Org / PRISM) already hold the exact [1025, 8] table.
    model_table = getattr(diffusion_model, "adaln_t_table", None)
    if getattr(diffusion_model, "use_adaln_curves", False) and model_table is not None and tuple(model_table.shape) == (_EXPECTED_TABLE_ROWS, _EXPECTED_TABLE_DIM):
        return SharpCurveTable(model_table)
    # Check beside the curve safetensors file first (both symlink folder and resolved target folder).
    candidates = []
    same_dir_target = None
    if curve_file_path:
        abs_dir = os.path.dirname(os.path.abspath(curve_file_path))
        same_dir_target = os.path.join(abs_dir, _TABLE_FILENAME)
        candidates.append(same_dir_target)
        real_dir = os.path.dirname(os.path.realpath(curve_file_path))
        if real_dir != abs_dir:
            candidates.append(os.path.join(real_dir, _TABLE_FILENAME))
    if folder_paths is not None:
        for folder_name in ("model_patches", "loras"):
            if folder_name in folder_paths.folder_names_and_paths:
                for base_dir in folder_paths.get_folder_paths(folder_name):
                    candidates.append(os.path.join(base_dir, _TABLE_FILENAME))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return SharpCurveTable.from_file(candidate)
    # Auto-download the 32.8 KB adaln_t_table.bin directly into the same folder as the safetensors file.
    dest_path = same_dir_target if same_dir_target else os.path.join(_default_curve_dir(), _TABLE_FILENAME)
    if not auto_download:
        raise FileNotFoundError("Missing {0} next to {1}".format(_TABLE_FILENAME, curve_file_path))
    download_adaln_table(dest_path)
    return SharpCurveTable.from_file(dest_path)


class SharpCurveH3Wrapper:
    """APPLY_MODEL wrapper that injects LMS Sharp AdaLN curve deltas into MiniMax H3 blocks."""

    def __init__(self, branches, strength=1.0, start_sigma=1.0, end_sigma=0.0):
        """Store parsed curve branches, strength, and sigma window verbatim."""
        self.branches = branches
        self.strength = float(strength)
        self.start_sigma = float(start_sigma)
        self.end_sigma = float(end_sigma)
        self._cached_table = None
        self._cached_model_id = None

    def _is_active_sigma(self, sigma_val):
        """Return True when strength is non-zero and sigma_val falls inside [end_sigma, start_sigma]."""
        if self.strength == 0.0:
            return False
        return (sigma_val <= self.start_sigma + 1e-6) and (sigma_val >= self.end_sigma - 1e-6)

    def _get_table(self, diffusion_model):
        """Resolve and cache the [1025, 8] SharpCurveTable for the current diffusion_model."""
        model_id = id(diffusion_model)
        if self._cached_table is not None and self._cached_model_id == model_id:
            return self._cached_table
        self._cached_table = _resolve_adaln_table(diffusion_model, self.branches.source_path)
        self._cached_model_id = model_id
        return self._cached_table

    def __call__(self, executor, *args, **kwargs):
        """Wrap one apply_model step: capture unique_t via _time_embedding and add block curve deltas."""
        base_model = getattr(executor, "class_obj", None)
        diffusion_model = getattr(base_model, "diffusion_model", None)
        if diffusion_model is None or not hasattr(diffusion_model, "blocks") or not hasattr(diffusion_model, "_time_embedding"):
            return executor(*args, **kwargs)
        sigma_tensor = args[1] if len(args) > 1 else kwargs.get("t")
        if sigma_tensor is None:
            return executor(*args, **kwargs)
        sigma_val = float(sigma_tensor.flatten()[0].item())
        if not self._is_active_sigma(sigma_val):
            return executor(*args, **kwargs)

        curve_table = self._get_table(diffusion_model)
        step_state = {"coords": None}
        orig_time_embedding = diffusion_model._time_embedding

        def _captured_time_embedding(unique_t, device, dtype):
            # Capture the exact per-segment unique_t order ComfyUI and LayerMajorH3 pass to AdalnProj.
            step_state["coords"] = curve_table.interpolate(unique_t, device)
            return orig_time_embedding(unique_t, device, dtype)

        handles = []
        blocks = diffusion_model.blocks
        strength = self.strength
        branches = self.branches

        def _make_hook(block_idx):
            def _hook(_module, _inputs, output):
                coords = step_state["coords"]
                if coords is None:
                    return output
                return output + branches.delta_for_block(block_idx, coords, strength, output.dtype)
            return _hook

        diffusion_model._time_embedding = _captured_time_embedding
        for block_idx in branches.pairs:
            if block_idx < len(blocks) and hasattr(blocks[block_idx], "adaln_proj") and hasattr(blocks[block_idx].adaln_proj, "linear"):
                handles.append(blocks[block_idx].adaln_proj.linear.register_forward_hook(_make_hook(block_idx)))

        # Restore _time_embedding and remove all per-step hooks unconditionally before returning.
        try:
            return executor(*args, **kwargs)
        finally:
            diffusion_model._time_embedding = orig_time_embedding
            for handle in handles:
                handle.remove()


class HREndlessSharpCurvePatch:
    """ComfyUI MODEL patch node applying NVlabs / LMS Sharp 50-block AdaLN curve branches to MiniMax H3."""

    @classmethod
    def INPUT_TYPES(cls):
        """Expose zero-config auto curve file selector, strength, and sigma window."""
        return {
            "required": {
                "model": ("MODEL",),
                "curve_file": (_discover_curve_files(), {"default": AUTO_CURVE_CHOICE, "tooltip": "Leave on 'auto' to automatically find or download sharp_curve_branches.safetensors (into models/model_patches/) and its 33 KB adaln_t_table.bin (in the same folder). Or pick a specific installed safetensors file."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05, "tooltip": "Strength of the 50 AdaLN Sharp curve branches. 1.0 matches NVlabs Open-H3-Regenerate-2K verbatim; 0.0 disables the curve branches cleanly."}),
                "start_sigma": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Highest noise sigma where the Sharp AdaLN curve branches are active. 1.0 enables across all steps (matching NVlabs)."}),
                "end_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Lowest noise sigma where the Sharp AdaLN curve branches stay active. 0.0 keeps them active through the final step."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/unet"
    DESCRIPTION = "Applies the 50 LMS Sharp AdaLN curve branches (sharp_curve_branches.safetensors) required by NVlabs Open-H3-Regenerate-2K. Auto-downloads both sharp_curve_branches.safetensors and its 33 KB adaln_t_table.bin into the same folder when missing. Works on curve-form and non-curve MiniMax H3 checkpoints and in any wiring order with HR Endless Chunk per Layer Patch."

    def patch(self, model, curve_file=AUTO_CURVE_CHOICE, strength=1.0, start_sigma=1.0, end_sigma=0.0):
        """Clone the incoming MODEL, auto-fetch curve + table if needed, and register SharpCurveH3Wrapper."""
        if float(strength) == 0.0:
            return (model,)
        resolved_path = _resolve_curve_file(curve_file, auto_download=True)
        branches = SharpCurveBranches.from_file(resolved_path)
        # Ensure adaln_t_table.bin is ready alongside the safetensors file for non-curve checkpoints up front.
        diffusion_model = getattr(getattr(model, "model", None), "diffusion_model", None)
        if diffusion_model is not None:
            _resolve_adaln_table(diffusion_model, resolved_path, auto_download=True)
        patched = model.clone()
        wrapper = SharpCurveH3Wrapper(branches, strength=strength, start_sigma=start_sigma, end_sigma=end_sigma)
        key = "{0}{1}".format(_WRAPPER_PREFIX, id(wrapper))
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, key, wrapper)
        logging.info("[HR Endless OpenH3 Patch] Patched %d blocks from %s (strength=%.3f, sigma=[%.3f, %.3f])", len(branches.pairs), os.path.basename(resolved_path), float(strength), float(end_sigma), float(start_sigma))
        return (patched,)


def main(argv=None):
    """CLI entry point to inspect curve safetensors, download files, or extract adaln_t_table.bin."""
    parser = argparse.ArgumentParser(description="Inspect/download sharp_curve_branches.safetensors and adaln_t_table.bin.")
    parser.add_argument("--inspect", default="", help="Path to sharp_curve_branches.safetensors to validate.")
    parser.add_argument("--extract-table", nargs=2, metavar=("CHECKPOINT", "OUT_BIN"), help="Extract [1025, 8] float32 adaln_t_table.bin from an H3 safetensors checkpoint.")
    parser.add_argument("--download-dir", default="", help="Download both sharp_curve_branches.safetensors and adaln_t_table.bin into this folder.")
    args = parser.parse_args(argv)
    if args.inspect:
        branches = SharpCurveBranches.from_file(args.inspect)
        first_idx = min(branches.pairs.keys())
        a0, b0 = branches.pairs[first_idx]
        print(json.dumps({"path": args.inspect, "blocks": len(branches.pairs), "block_min": first_idx, "block_max": max(branches.pairs.keys()), "curve_A_shape": list(a0.shape), "curve_B_shape": list(b0.shape)}, indent=2))
        return 0
    if args.extract_table:
        digest = extract_adaln_table_from_checkpoint(args.extract_table[0], args.extract_table[1])
        print(json.dumps({"out": args.extract_table[1], "sha256": digest, "matches_nvlabs": digest == _EXPECTED_TABLE_SHA256}, indent=2))
        return 0
    if args.download_dir:
        curve_dst = os.path.join(args.download_dir, _CURVE_FILENAME)
        table_dst = os.path.join(args.download_dir, _TABLE_FILENAME)
        if not os.path.isfile(curve_dst):
            download_curve_branches(curve_dst)
        if not os.path.isfile(table_dst):
            download_adaln_table(table_dst)
        print(json.dumps({"curve_file": curve_dst, "adaln_table": table_dst}, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
