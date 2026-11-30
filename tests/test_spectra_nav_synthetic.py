from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spectra_nav import SyntheticSignalConfig, SyntheticSignalGenerator


def make_config(
    *,
    source_id: int = 3,
    frame_index: int = 0,
    sample_count: int = 64,
    noise_std: float = 0.05,
) -> SyntheticSignalConfig:
    return SyntheticSignalConfig(
        source_id=source_id,
        frame_index=frame_index,
        timestamp_s=1.25,
        sample_rate_hz=8_000.0,
        sample_count=sample_count,
        signal_frequency_hz=1_000.0,
        amplitude=0.8,
        noise_std=noise_std,
        center_frequency_hz=0.0,
    )


def test_generator_is_repeatable_for_same_seed_and_frame_key():
    config = make_config()
    first = SyntheticSignalGenerator(seed=42).generate(config)
    second = SyntheticSignalGenerator(seed=42).generate(config)

    assert first == second
    assert first.data_origin == "synthetic"
    assert len(first.samples) == config.sample_count


def test_frame_streams_are_independent_of_call_order():
    config_a = make_config(source_id=1, frame_index=4)
    config_b = make_config(source_id=2, frame_index=7)

    generator_forward = SyntheticSignalGenerator(seed=17)
    forward_a = generator_forward.generate(config_a)
    forward_b = generator_forward.generate(config_b)

    generator_reverse = SyntheticSignalGenerator(seed=17)
    reverse_b = generator_reverse.generate(config_b)
    reverse_a = generator_reverse.generate(config_a)

    assert forward_a == reverse_a
    assert forward_b == reverse_b


def test_distinct_frame_keys_and_root_seeds_produce_distinct_samples():
    config = make_config()
    baseline = SyntheticSignalGenerator(seed=42).generate(config)
    other_frame = SyntheticSignalGenerator(seed=42).generate(
        make_config(frame_index=1)
    )
    other_seed = SyntheticSignalGenerator(seed=43).generate(config)

    assert baseline.samples != other_frame.samples
    assert baseline.samples != other_seed.samples


def test_generator_emits_bounded_sinusoid_without_noise():
    config = make_config(sample_count=32, noise_std=0.0)
    frame = SyntheticSignalGenerator(seed=5).generate(config)

    assert len(frame.samples) == 32
    assert max(abs(value) for value in frame.samples) <= config.amplitude + 1e-12
    assert all(np.isfinite(value) for value in frame.samples)
    assert frame.timestamp_s == config.timestamp_s
    assert frame.sample_rate_hz == config.sample_rate_hz


def test_config_is_frozen_and_validates_sampling_constraints():
    config = make_config()
    with pytest.raises(FrozenInstanceError):
        config.sample_count = 128

    with pytest.raises(ValueError, match="Nyquist"):
        SyntheticSignalConfig(1, 0.0, 100.0, 8, 60.0)

    with pytest.raises(ValueError, match="sample_rate_hz"):
        SyntheticSignalConfig(1, 0.0, 0.0, 8, 10.0)

    with pytest.raises(ValueError, match="sample_count"):
        SyntheticSignalConfig(1, 0.0, 100.0, 0, 10.0)


def test_config_rejects_non_finite_and_negative_parameters():
    with pytest.raises(ValueError, match="finite"):
        SyntheticSignalConfig(1, 0.0, 100.0, 8, float("nan"))

    with pytest.raises(ValueError, match="non-negative"):
        SyntheticSignalConfig(1, 0.0, 100.0, 8, 10.0, noise_std=-0.1)

    with pytest.raises(ValueError, match="source_id"):
        SyntheticSignalConfig(True, 0.0, 100.0, 8, 10.0)


def test_generator_requires_non_negative_integer_seed_and_config():
    with pytest.raises(ValueError, match="seed"):
        SyntheticSignalGenerator(seed=True)

    generator = SyntheticSignalGenerator(seed=1)
    with pytest.raises(TypeError, match="SyntheticSignalConfig"):
        generator.generate(object())  # type: ignore[arg-type]


def test_generator_does_not_depend_on_numpy_global_random_state():
    config = make_config()
    np.random.seed(123)
    expected = SyntheticSignalGenerator(seed=99).generate(config)
    np.random.seed(999)
    actual = SyntheticSignalGenerator(seed=99).generate(config)

    assert actual == expected
