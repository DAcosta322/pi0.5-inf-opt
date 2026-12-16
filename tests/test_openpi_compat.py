"""Our dependency-free ports vs the openpi originals (run in the openpi env; skipped elsewhere).

  JAX_PLATFORMS=cpu .venv-openpi/bin/python -m pytest -q tests/test_openpi_compat.py
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

openpi = pytest.importorskip("openpi")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SPM = ROOT / "checkpoints/pi05_droid_vllm/paligemma_tokenizer.model"


@pytest.mark.skipif(not SPM.exists(), reason="converted checkpoint missing")
def test_pi05_tokens_match_paligemma_tokenizer():
    import sentencepiece

    from openpi.models import tokenizer as _tokenizer
    from pi05_vllm.openpi_compat import pi05_prompt_token_ids

    tok = _tokenizer.PaligemmaTokenizer.__new__(_tokenizer.PaligemmaTokenizer)  # skip the GCS download
    tok._max_len = 200
    tok._tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(SPM))
    rng = np.random.default_rng(0)
    prompts = ["pick up the red cup", "move_the pot\nleft", " wipe   the table ", "go " * 120]
    for p in prompts:
        for _ in range(5):
            state = rng.uniform(-1.3, 1.3, 8)  # includes out-of-range values (openpi does not clip)
            ref_tokens, ref_mask = tok.tokenize(p, state)
            ours = pi05_prompt_token_ids(lambda t, bos: tok._tokenizer.encode(t, add_bos=bos), p, state)
            assert ours == ref_tokens[ref_mask].tolist()


def test_resize_with_pad_matches_openpi_client():
    from openpi_client import image_tools

    from pi05_vllm.openpi_compat import resize_with_pad

    rng = np.random.default_rng(1)
    for h, w in [(180, 320), (224, 224), (480, 640), (300, 200), (17, 403)]:
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        np.testing.assert_array_equal(resize_with_pad(img, 224, 224), image_tools.resize_with_pad(img, 224, 224))


def test_posemb_and_timesteps_match_jax():
    import jax.numpy as jnp
    import torch

    from openpi.models import pi0
    from pi05_vllm.flow import flow_timesteps, posemb_sincos

    times = np.asarray(flow_timesteps(10), np.float32)
    ref = np.asarray(pi0.posemb_sincos(jnp.asarray(times), 1024, min_period=4e-3, max_period=4.0))
    ours = posemb_sincos(torch.from_numpy(times), 1024).numpy()
    # sin/cos arguments reach ~1600 rad (period 4e-3), where one fp32 ulp of the argument is ~1e-4: XLA's and
    # libm's pow/sin differ at that level. The embedding feeds an fp32 MLP whose output is rounded to bf16.
    np.testing.assert_allclose(ours, ref, atol=2e-4, rtol=0)
    bf16 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16)  # noqa: E731
    assert (bf16(ours) == bf16(ref)).float().mean() > 0.995


def test_quantile_normalization_matches_openpi():
    from openpi import transforms
    from openpi.shared import normalize as _normalize

    from pi05_vllm.openpi_compat import QuantileStats

    rng = np.random.default_rng(2)
    q01, q99 = rng.uniform(-2, 0, 8), rng.uniform(0.5, 2, 8)
    stats = {"state": _normalize.NormStats(mean=np.zeros(8), std=np.ones(8), q01=q01, q99=q99)}
    x = rng.uniform(-3, 3, 8)
    ref = transforms.Normalize(stats, use_quantiles=True)({"state": x})["state"]
    np.testing.assert_allclose(QuantileStats(q01=q01, q99=q99).normalize(x), ref, rtol=1e-12, atol=1e-12)
    a = rng.uniform(-1, 1, (15, 8))
    ref_a = transforms.Unnormalize({"actions": stats["state"]}, use_quantiles=True)({"actions": a})["actions"]
    np.testing.assert_allclose(QuantileStats(q01=q01, q99=q99).unnormalize(a), ref_a, rtol=1e-12, atol=1e-12)
