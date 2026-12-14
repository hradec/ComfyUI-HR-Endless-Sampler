"""Unit tests for HR Endless Sharp Curve Patch (NVlabs LMS Sharp 50-block AdaLN curve branches)."""

import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, PLUGIN_ROOT)

import python.sharp_curve as sharp_curve_mod
from python.sharp_curve import SharpCurveBranches, SharpCurveH3Wrapper


class _DummyAdalnProj(nn.Module):
    """Minimal stand-in matching ComfyUI MiniMaxH3Model AdalnProj.linear."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, t_emb):
        return self.linear(t_emb)


class _DummyBlock(nn.Module):
    """Minimal stand-in matching ComfyUI MiniMaxH3Model DiTBlock."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.adaln_proj = _DummyAdalnProj(in_dim, out_dim)

    def forward(self, t_emb):
        return self.adaln_proj(t_emb)


class _DummyH3DiffusionModel(nn.Module):
    """Minimal stand-in supporting both curve-form (use_adaln_curves=True) and non-curve checkpoints."""

    def __init__(self, num_blocks, out_dim, use_adaln_curves=True, table=None):
        super().__init__()
        self.use_adaln_curves = use_adaln_curves
        in_dim = 8 if use_adaln_curves else 32
        if use_adaln_curves:
            self.register_buffer("adaln_t_table", table.clone())
        else:
            self.time_embedder = nn.Linear(1, in_dim)
        self.blocks = nn.ModuleList([_DummyBlock(in_dim, out_dim) for _ in range(num_blocks)])

    def _time_embedding(self, unique_t, device, dtype):
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            pos = t_vals.clamp(0.0, 1.0) * (self.adaln_t_table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=self.adaln_t_table.shape[0] - 2)
            return torch.lerp(self.adaln_t_table[i0], self.adaln_t_table[i0 + 1], (pos - i0).unsqueeze(1))
        return self.time_embedder(t_vals.unsqueeze(-1)).to(dtype)

    def run_step(self, unique_t, fail_inside=False):
        t_emb = self._time_embedding(unique_t, torch.device("cpu"), torch.float32)
        if fail_inside:
            raise RuntimeError("intentional inner failure")
        return [blk(t_emb) for blk in self.blocks]


class _DummyExecutor:
    """Minimal stand-in for ComfyUI WrapperExecutor on WrappersMP.APPLY_MODEL."""

    def __init__(self, diffusion_model, unique_t, fail_inside=False):
        self.class_obj = type("_Base", (), {"diffusion_model": diffusion_model})()
        self.unique_t = unique_t
        self.fail_inside = fail_inside

    def __call__(self, *args, **kwargs):
        return self.class_obj.diffusion_model.run_step(self.unique_t, fail_inside=self.fail_inside)


def _reference_curve_coords(table, unique_t):
    """NVlabs open_h3/adapters.py CurveContext.pre interpolation formula."""
    t = torch.tensor(unique_t, dtype=torch.float32)
    pos = t * (len(table) - 1)
    lo = pos.floor().long().clamp(max=len(table) - 2)
    return torch.lerp(table[lo], table[lo + 1], (pos - lo).unsqueeze(-1))


class TestSharpCurvePatch(unittest.TestCase):
    """Verify exact NVlabs CurveLinear math parity, same-folder table auto-load/download, gating, and cleanup."""

    def setUp(self):
        torch.manual_seed(7)
        self.table = torch.randn(1025, 8, dtype=torch.float32)
        self.num_blocks = 4
        self.out_dim = 48
        self.rank = 6
        self.pairs = {}
        for i in range(self.num_blocks):
            self.pairs[i] = (torch.randn(self.rank, 8, dtype=torch.float32), torch.randn(self.out_dim, self.rank, dtype=torch.float32))
        self.branches = SharpCurveBranches(self.pairs)

    def test_curve_form_model_exact_parity_with_nvlabs(self):
        """Curve-form checkpoint uses model.adaln_t_table and matches NVlabs CurveLinear to 1e-5."""
        model = _DummyH3DiffusionModel(self.num_blocks, self.out_dim, use_adaln_curves=True, table=self.table)
        unique_t = [0.091, 0.333, 0.999]
        base_outs = model.run_step(unique_t)
        strength = 0.75
        wrapper = SharpCurveH3Wrapper(self.branches, strength=strength, start_sigma=1.0, end_sigma=0.0)
        patched_outs = wrapper(_DummyExecutor(model, unique_t), None, torch.tensor([0.909]))
        ref_coords = _reference_curve_coords(self.table, unique_t)
        for i in range(self.num_blocks):
            a, b = self.pairs[i]
            expected = base_outs[i] + F.linear(F.linear(ref_coords, a), b) * strength
            self.assertTrue(torch.allclose(patched_outs[i], expected, atol=1e-5))
        after_outs = model.run_step(unique_t)
        for i in range(self.num_blocks):
            self.assertTrue(torch.equal(after_outs[i], base_outs[i]))

    def test_non_curve_model_auto_finds_bin_in_same_folder_as_safetensors(self):
        """Non-curve checkpoint finds adaln_t_table.bin automatically in the same folder as the curve file."""
        model = _DummyH3DiffusionModel(self.num_blocks, self.out_dim, use_adaln_curves=False)
        unique_t = [0.143, 0.999]
        base_outs = model.run_step(unique_t)
        tmp_dir = tempfile.mkdtemp()
        try:
            fake_curve_path = os.path.join(tmp_dir, "sharp_curve_branches.safetensors")
            bin_path = os.path.join(tmp_dir, "adaln_t_table.bin")
            with open(bin_path, "wb") as stream:
                stream.write(self.table.numpy().tobytes())
            branches = SharpCurveBranches(self.pairs, source_path=fake_curve_path)
            wrapper = SharpCurveH3Wrapper(branches, strength=1.0, start_sigma=1.0, end_sigma=0.0)
            patched_outs = wrapper(_DummyExecutor(model, unique_t), None, torch.tensor([0.857]))
        finally:
            shutil.rmtree(tmp_dir)
        ref_coords = _reference_curve_coords(self.table, unique_t)
        for i in range(self.num_blocks):
            a, b = self.pairs[i]
            expected = base_outs[i] + F.linear(F.linear(ref_coords, a), b)
            self.assertTrue(torch.allclose(patched_outs[i], expected, atol=1e-5))

    def test_non_curve_model_auto_downloads_bin_into_same_folder(self):
        """When adaln_t_table.bin is absent next to the curve file, auto-download places it in that exact folder."""
        model = _DummyH3DiffusionModel(self.num_blocks, self.out_dim, use_adaln_curves=False)
        tmp_dir = tempfile.mkdtemp()
        table_bytes = self.table.numpy().tobytes()
        expected_dest = os.path.join(tmp_dir, "adaln_t_table.bin")
        fake_curve_path = os.path.join(tmp_dir, "sharp_curve_branches.safetensors")
        downloaded = []

        def _fake_download(dest_path, **_kwargs):
            downloaded.append(dest_path)
            with open(dest_path, "wb") as stream:
                stream.write(table_bytes)
            return dest_path

        try:
            with mock.patch.object(sharp_curve_mod, "folder_paths", None):
                with mock.patch.object(sharp_curve_mod, "download_adaln_table", side_effect=_fake_download):
                    resolved = sharp_curve_mod._resolve_adaln_table(model, fake_curve_path, auto_download=True)
            self.assertEqual(downloaded, [expected_dest])
            self.assertTrue(os.path.isfile(expected_dest))
            self.assertEqual(tuple(resolved.table.shape), (1025, 8))
        finally:
            shutil.rmtree(tmp_dir)

    def test_auto_curve_choice_triggers_download_when_missing(self):
        """Selecting auto downloads sharp_curve_branches.safetensors into the default folder when absent."""
        tmp_dir = tempfile.mkdtemp()
        expected_dest = os.path.join(tmp_dir, "sharp_curve_branches.safetensors")
        called = []

        def _fake_curve_dl(dest_path, **_kwargs):
            called.append(dest_path)
            with open(dest_path, "wb") as stream:
                stream.write(b"fake")
            return dest_path

        try:
            with mock.patch.object(sharp_curve_mod, "_find_existing_default_curve", return_value=None):
                with mock.patch.object(sharp_curve_mod, "_default_curve_dir", return_value=tmp_dir):
                    with mock.patch.object(sharp_curve_mod, "download_curve_branches", side_effect=_fake_curve_dl):
                        got = sharp_curve_mod._resolve_curve_file(sharp_curve_mod.AUTO_CURVE_CHOICE, auto_download=True)
            self.assertEqual(got, expected_dest)
            self.assertEqual(called, [expected_dest])
        finally:
            shutil.rmtree(tmp_dir)

    def test_sigma_gating_and_zero_strength_passthrough(self):
        """Out-of-window sigmas and strength=0.0 must be strict no-ops."""
        model = _DummyH3DiffusionModel(self.num_blocks, self.out_dim, use_adaln_curves=True, table=self.table)
        unique_t = [0.091, 0.999]
        base_outs = model.run_step(unique_t)
        w_gated = SharpCurveH3Wrapper(self.branches, strength=1.0, start_sigma=0.70, end_sigma=0.0)
        outs_high = w_gated(_DummyExecutor(model, unique_t), None, torch.tensor([0.909]))
        w_zero = SharpCurveH3Wrapper(self.branches, strength=0.0, start_sigma=1.0, end_sigma=0.0)
        outs_zero = w_zero(_DummyExecutor(model, unique_t), None, torch.tensor([0.5]))
        for i in range(self.num_blocks):
            self.assertTrue(torch.equal(outs_high[i], base_outs[i]))
            self.assertTrue(torch.equal(outs_zero[i], base_outs[i]))

    def test_cleanup_after_inner_exception(self):
        """An exception inside the model forward must still remove every hook and restore _time_embedding."""
        model = _DummyH3DiffusionModel(self.num_blocks, self.out_dim, use_adaln_curves=True, table=self.table)
        unique_t = [0.333]
        base_outs = model.run_step(unique_t)
        wrapper = SharpCurveH3Wrapper(self.branches, strength=1.0)
        with self.assertRaises(RuntimeError):
            wrapper(_DummyExecutor(model, unique_t, fail_inside=True), None, torch.tensor([0.667]))
        for blk in model.blocks:
            self.assertEqual(len(blk.adaln_proj.linear._forward_hooks), 0)
        after_outs = model.run_step(unique_t)
        for i in range(self.num_blocks):
            self.assertTrue(torch.equal(after_outs[i], base_outs[i]))

    def test_parse_real_sharp_curve_safetensors_when_present(self):
        """When sharp_curve_branches.safetensors is installed, verify all 50 blocks parse cleanly."""
        real_path = "/NVME/comfyui/ComfyUI/models/model_patches/sharp_curve_branches.safetensors"
        if not os.path.isfile(real_path):
            self.skipTest("sharp_curve_branches.safetensors not present on this host")
        branches = SharpCurveBranches.from_file(real_path)
        self.assertEqual(len(branches.pairs), 50)
        self.assertEqual(sorted(branches.pairs.keys()), list(range(50)))
        a0, b0 = branches.pairs[0]
        self.assertEqual(tuple(a0.shape), (64, 8))
        self.assertEqual(tuple(b0.shape), (96768, 64))


if __name__ == "__main__":
    unittest.main()
