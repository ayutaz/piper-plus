"""
SpeakerBalancedBatchSampler unit tests

Tests for the speaker-balanced batch sampling feature that ensures
each batch contains multiple samples from the same speaker.
This is critical for stable Duration Predictor training in multi-speaker models.

Test guarantees:
1. Each batch contains exactly batch_size samples
2. Each batch contains samples_per_speaker samples from each speaker (core)
3. Each batch contains batch_size // samples_per_speaker speakers
4. No duplicate samples within an epoch
5. All speakers are sampled across batches
6. Different sampling order between epochs
7. __len__ returns accurate batch count

Note: These tests require torch. They are skipped in CI environments
where torch is not installed.
"""

from collections import Counter
from dataclasses import dataclass

import pytest


# Skip entire module if torch is not available (required by piper_train.vits.dataset)
torch = pytest.importorskip(
    "torch", reason="torch is required for SpeakerBalancedBatchSampler tests"
)

from piper_train.vits.dataset import SpeakerBalancedBatchSampler  # noqa: E402


@dataclass
class MockUtterance:
    """Mock utterance for testing"""

    speaker_id: int
    language_id: int | None = None


class MockDataset:
    """Mock dataset for testing"""

    def __init__(self, num_speakers: int, samples_per_speaker: int):
        """
        Args:
            num_speakers: Number of speakers
            samples_per_speaker: Number of samples per speaker
        """
        self.utterances = []
        for speaker_id in range(num_speakers):
            for _ in range(samples_per_speaker):
                self.utterances.append(MockUtterance(speaker_id=speaker_id))


class MockBilingualDataset:
    """Mock bilingual dataset with language_id support for testing"""

    def __init__(
        self,
        ja_speakers: int,
        en_speakers: int,
        samples_per_speaker: int,
    ):
        self.utterances = []
        # JA speakers: speaker_id 0..ja_speakers-1, language_id=0
        for speaker_id in range(ja_speakers):
            for _ in range(samples_per_speaker):
                self.utterances.append(
                    MockUtterance(speaker_id=speaker_id, language_id=0)
                )
        # EN speakers: speaker_id ja_speakers..ja_speakers+en_speakers-1, language_id=1
        for speaker_id in range(ja_speakers, ja_speakers + en_speakers):
            for _ in range(samples_per_speaker):
                self.utterances.append(
                    MockUtterance(speaker_id=speaker_id, language_id=1)
                )


def count_speakers_in_batch(batch: list[int], dataset: MockDataset) -> Counter:
    """Count samples per speaker in a batch"""
    speaker_ids = [dataset.utterances[idx].speaker_id for idx in batch]
    return Counter(speaker_ids)


@pytest.mark.training
class TestSpeakerBalancedBatchSampler:
    """Tests for SpeakerBalancedBatchSampler"""

    @pytest.fixture
    def mock_dataset_20speakers(self):
        """20 speakers, 100 samples each"""
        return MockDataset(num_speakers=20, samples_per_speaker=100)

    @pytest.fixture
    def mock_dataset_5speakers(self):
        """5 speakers, 50 samples each"""
        return MockDataset(num_speakers=5, samples_per_speaker=50)

    @pytest.mark.unit
    def test_batch_size_correct(self, mock_dataset_20speakers):
        """Verify each batch contains exactly batch_size samples"""
        batch_size = 32
        samples_per_speaker = 4

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        batch_count = 0
        for batch in sampler:
            assert len(batch) == batch_size, (
                f"Batch size is not {batch_size}: {len(batch)}"
            )
            batch_count += 1

        assert batch_count > 0, "No batches were generated"

    @pytest.mark.unit
    def test_samples_per_speaker_in_batch(self, mock_dataset_20speakers):
        """Verify each batch contains samples_per_speaker samples from each speaker

        This is the most important test - core for Duration Predictor training stability.
        """
        batch_size = 32
        samples_per_speaker = 4

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        for batch in sampler:
            speaker_counts = count_speakers_in_batch(batch, mock_dataset_20speakers)
            for speaker, count in speaker_counts.items():
                assert count == samples_per_speaker, (
                    f"Speaker {speaker} has {count} samples, expected {samples_per_speaker}"
                )

    @pytest.mark.unit
    def test_speakers_per_batch(self, mock_dataset_20speakers):
        """Verify each batch contains batch_size // samples_per_speaker speakers"""
        batch_size = 32
        samples_per_speaker = 4
        expected_speakers_per_batch = batch_size // samples_per_speaker  # 8

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        for batch in sampler:
            speakers = {
                mock_dataset_20speakers.utterances[idx].speaker_id for idx in batch
            }
            assert len(speakers) == expected_speakers_per_batch, (
                f"Batch has {len(speakers)} speakers, expected {expected_speakers_per_batch}"
            )

    @pytest.mark.unit
    def test_no_duplicate_within_epoch(self, mock_dataset_20speakers):
        """Verify no duplicate samples within an epoch"""
        batch_size = 32
        samples_per_speaker = 4

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        all_indices = []
        for batch in sampler:
            all_indices.extend(batch)

        assert len(all_indices) == len(set(all_indices)), (
            f"Duplicate indices found: {len(all_indices)} != {len(set(all_indices))}"
        )

    @pytest.mark.unit
    def test_all_speakers_sampled(self, mock_dataset_20speakers):
        """Verify all speakers are sampled across batches"""
        batch_size = 32
        samples_per_speaker = 4
        num_speakers = 20

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        all_indices = []
        for batch in sampler:
            all_indices.extend(batch)

        sampled_speakers = {
            mock_dataset_20speakers.utterances[idx].speaker_id for idx in all_indices
        }
        expected_speakers = set(range(num_speakers))

        assert sampled_speakers == expected_speakers, (
            f"Not all speakers sampled: {sampled_speakers} != {expected_speakers}"
        )

    @pytest.mark.unit
    def test_shuffle_between_epochs(self, mock_dataset_20speakers):
        """Verify different sampling order between epochs"""
        batch_size = 32
        samples_per_speaker = 4

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        sampler.set_epoch(0)
        batches_epoch1 = [batch.copy() for batch in sampler]
        sampler.set_epoch(1)
        batches_epoch2 = [batch.copy() for batch in sampler]

        # At least some batches should be different
        # (probability of being identical is extremely low)
        assert batches_epoch1 != batches_epoch2, (
            "Two epochs have identical batches (not shuffled)"
        )

    @pytest.mark.unit
    def test_len_returns_reasonable_count(self, mock_dataset_20speakers):
        """Verify __len__ returns a reasonable batch count"""
        batch_size = 32
        samples_per_speaker = 4

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_20speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        expected_len = len(sampler)
        actual_len = sum(1 for _ in sampler)

        # Allow 80%-110% range due to random selection variance
        # DataLoader progress bar can tolerate minor inaccuracies
        assert expected_len >= actual_len * 0.8, (
            f"__len__ too small: {expected_len} < {actual_len * 0.8}"
        )
        assert expected_len <= actual_len * 1.1, (
            f"__len__ too large: {expected_len} > {actual_len * 1.1}"
        )

    @pytest.mark.unit
    def test_different_batch_sizes(self, mock_dataset_20speakers):
        """Verify sampler works with different batch_size and samples_per_speaker combinations"""
        test_cases = [
            (20, 4),  # 5 speakers x 4 samples
            (16, 2),  # 8 speakers x 2 samples
            (40, 8),  # 5 speakers x 8 samples
        ]

        for batch_size, samples_per_speaker in test_cases:
            sampler = SpeakerBalancedBatchSampler(
                mock_dataset_20speakers,
                batch_size=batch_size,
                samples_per_speaker=samples_per_speaker,
            )

            for batch in sampler:
                assert len(batch) == batch_size
                speaker_counts = count_speakers_in_batch(batch, mock_dataset_20speakers)
                for count in speaker_counts.values():
                    assert count == samples_per_speaker

    @pytest.mark.unit
    def test_5speakers_dataset(self, mock_dataset_5speakers):
        """Verify sampler works correctly with 5 speakers"""
        batch_size = 20
        samples_per_speaker = 4
        expected_speakers_per_batch = 5  # 20 // 4 = 5

        sampler = SpeakerBalancedBatchSampler(
            mock_dataset_5speakers,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )

        batch_count = 0
        for batch in sampler:
            assert len(batch) == batch_size
            speakers = {
                mock_dataset_5speakers.utterances[idx].speaker_id for idx in batch
            }
            assert len(speakers) == expected_speakers_per_batch
            batch_count += 1

        assert batch_count > 0

    @pytest.mark.unit
    def test_auto_enable_language_balance_when_imbalanced(self):
        """Auto-enable when speaker ratio >= 3:1 and language_group_balance=None"""
        # 20 JA + 310 EN → ratio 15.5:1 → auto-enable
        dataset = MockBilingualDataset(
            ja_speakers=20, en_speakers=310, samples_per_speaker=50
        )
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=20,
            samples_per_speaker=2,
            language_group_balance=None,
        )
        assert sampler.language_group_balance is True

    @pytest.mark.unit
    def test_no_auto_enable_when_balanced(self):
        """No auto-enable when speaker ratio < 3:1 and language_group_balance=None"""
        # 20 JA + 20 EN → ratio 1:1 → no auto-enable
        dataset = MockBilingualDataset(
            ja_speakers=20, en_speakers=20, samples_per_speaker=50
        )
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=20,
            samples_per_speaker=2,
            language_group_balance=None,
        )
        assert sampler.language_group_balance is False

    @pytest.mark.unit
    def test_explicit_true_overrides_auto(self):
        """Explicit True skips auto-detection"""
        # Even with balanced speakers, explicit True forces it on
        dataset = MockBilingualDataset(
            ja_speakers=20, en_speakers=20, samples_per_speaker=50
        )
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=20,
            samples_per_speaker=2,
            language_group_balance=True,
        )
        assert sampler.language_group_balance is True

    @pytest.mark.unit
    def test_single_language_no_auto_enable(self):
        """No auto-enable with single language and language_group_balance=None"""
        # All speakers same language → no auto-enable
        dataset = MockDataset(num_speakers=20, samples_per_speaker=50)
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=20,
            samples_per_speaker=2,
            language_group_balance=None,
        )
        assert sampler.language_group_balance is False


# ---------------------------------------------------------------------------
# Edge case: DDP rank-disjoint batches (audit gap #6)
# ---------------------------------------------------------------------------


@pytest.mark.training
class TestSpeakerBalancedSamplerDDP:
    """Verify DDP rank partitioning is disjoint and consistent across world_size.

    The sampler's ``__iter__`` yields ``all_batches[idx]`` only when
    ``idx % world_size == rank`` (dataset.py L580).  Each rank therefore
    sees a disjoint subset.  We simulate DDP by directly setting the
    ``rank`` / ``world_size`` attributes on already-constructed sampler
    instances — no real ``torch.distributed`` init required.

    Sample indices form natural identity within an epoch (no duplicates
    inside a single iter), so cross-rank disjointness is asserted via
    set intersection over per-rank-collected indices.
    """

    @pytest.fixture
    def big_dataset(self):
        """Large enough dataset to produce many batches across ranks."""
        # 32 speakers * 100 samples each; batch_size=16, samples_per_speaker=4
        # → 4 speakers/batch, ~lots of batches before exhaustion.
        return MockDataset(num_speakers=32, samples_per_speaker=100)

    def _make_rank_sampler(self, dataset, batch_size, samples_per_speaker, world_size, rank):
        """Build a sampler then patch (rank, world_size) post-init.

        The sampler reads ``torch.distributed.is_initialized()`` only
        during ``__init__``. Overwriting the cached attributes afterward
        gives identical behaviour to a real DDP environment.
        """
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=batch_size,
            samples_per_speaker=samples_per_speaker,
        )
        sampler.rank = rank
        sampler.world_size = world_size
        return sampler

    @pytest.mark.unit
    def test_rank_disjoint_world_size_2(self, big_dataset):
        """world_size=2: rank=0 and rank=1 produce disjoint batch sets.

        Each rank yields ``len(all_batches) // 2`` batches; together they
        cover every usable batch exactly once.
        """
        batch_size = 16
        samples_per_speaker = 4

        sampler_r0 = self._make_rank_sampler(
            big_dataset, batch_size, samples_per_speaker, world_size=2, rank=0
        )
        sampler_r1 = self._make_rank_sampler(
            big_dataset, batch_size, samples_per_speaker, world_size=2, rank=1
        )
        # Same epoch -> same RNG seed -> same all_batches order.
        sampler_r0.set_epoch(0)
        sampler_r1.set_epoch(0)

        batches_r0 = [tuple(b) for b in sampler_r0]
        batches_r1 = [tuple(b) for b in sampler_r1]

        # Both ranks must produce at least one batch
        assert len(batches_r0) > 0, "rank=0 produced no batches"
        assert len(batches_r1) > 0, "rank=1 produced no batches"

        # Disjoint: no batch tuple appears in both ranks
        set_r0 = set(batches_r0)
        set_r1 = set(batches_r1)
        intersection = set_r0 & set_r1
        assert intersection == set(), (
            f"rank=0 and rank=1 batches overlap: {len(intersection)} shared batches"
        )

        # Stronger: per-sample disjointness within an epoch
        idx_r0 = {idx for batch in batches_r0 for idx in batch}
        idx_r1 = {idx for batch in batches_r1 for idx in batch}
        assert idx_r0 & idx_r1 == set(), (
            f"Sample indices overlap across ranks: "
            f"{len(idx_r0 & idx_r1)} shared indices"
        )

    @pytest.mark.unit
    def test_rank_disjoint_world_size_4(self, big_dataset):
        """world_size=4: all four ranks produce mutually disjoint batches."""
        batch_size = 16
        samples_per_speaker = 4
        world_size = 4

        samplers = [
            self._make_rank_sampler(
                big_dataset, batch_size, samples_per_speaker,
                world_size=world_size, rank=r,
            )
            for r in range(world_size)
        ]
        # Identical epoch on every rank
        for s in samplers:
            s.set_epoch(0)

        per_rank_batches = [[tuple(b) for b in s] for s in samplers]
        # Every rank yields at least one batch
        for r, b in enumerate(per_rank_batches):
            assert len(b) > 0, f"rank={r} produced no batches"

        # Pairwise disjoint check
        for i in range(world_size):
            for j in range(i + 1, world_size):
                shared = set(per_rank_batches[i]) & set(per_rank_batches[j])
                assert shared == set(), (
                    f"rank={i} and rank={j} share {len(shared)} batches"
                )

        # All-rank sample-index disjointness
        all_indices = []
        for r in range(world_size):
            ranked = {idx for batch in per_rank_batches[r] for idx in batch}
            for prior in all_indices:
                assert ranked & prior == set(), (
                    f"rank={r} indices overlap with a prior rank"
                )
            all_indices.append(ranked)

    @pytest.mark.unit
    def test_rank_consistent_count_world_size_2(self, big_dataset):
        """world_size=2: each rank receives the same number of batches.

        The sampler trims ``all_batches`` to a multiple of ``world_size``
        (line 578) so both ranks get exactly ``len(all_batches) // 2``.
        """
        batch_size = 16
        samples_per_speaker = 4

        sampler_r0 = self._make_rank_sampler(
            big_dataset, batch_size, samples_per_speaker, world_size=2, rank=0
        )
        sampler_r1 = self._make_rank_sampler(
            big_dataset, batch_size, samples_per_speaker, world_size=2, rank=1
        )
        sampler_r0.set_epoch(0)
        sampler_r1.set_epoch(0)

        n_r0 = sum(1 for _ in sampler_r0)
        n_r1 = sum(1 for _ in sampler_r1)
        assert n_r0 == n_r1, (
            f"rank=0 yielded {n_r0} batches but rank=1 yielded {n_r1}; "
            "world_size truncation should equalize them"
        )

        # Also verify against single-rank baseline (world_size=1).
        sampler_full = self._make_rank_sampler(
            big_dataset, batch_size, samples_per_speaker, world_size=1, rank=0
        )
        sampler_full.set_epoch(0)
        n_full = sum(1 for _ in sampler_full)
        # Per-rank count is ~ (n_full - n_full % 2) / 2
        expected_per_rank = (n_full // 2) * 2 // 2
        assert n_r0 == expected_per_rank, (
            f"rank=0 batches ({n_r0}) != expected ({expected_per_rank}) "
            f"derived from world_size=1 baseline ({n_full})"
        )


# ---------------------------------------------------------------------------
# Epoch length with uneven per-speaker utterance counts
# ---------------------------------------------------------------------------


class MockCountsDataset:
    """Mock dataset whose speakers have the given utterance counts."""

    def __init__(self, counts: list[int], languages: list[int] | None = None):
        self.utterances = []
        for speaker_id, count in enumerate(counts):
            language_id = languages[speaker_id] if languages is not None else 0
            for _ in range(count):
                self.utterances.append(
                    MockUtterance(speaker_id=speaker_id, language_id=language_id)
                )

    def __len__(self) -> int:
        return len(self.utterances)


def _uneven_counts(num_speakers: int, low: int, high: int, seed: int) -> list[int]:
    import random

    rng = random.Random(seed)
    return [rng.randint(low, high) for _ in range(num_speakers)]


def _check_batches(sampler, batches, speaker_of):
    """Every batch: speakers_per_batch distinct speakers x samples_per_speaker."""
    for batch in batches:
        counts = Counter(speaker_of(idx) for idx in batch)
        assert len(counts) == sampler.speakers_per_batch
        assert set(counts.values()) == {sampler.samples_per_speaker}
    used = [idx for batch in batches for idx in batch]
    assert len(used) == len(set(used)), "an utterance was used twice in one epoch"


@pytest.mark.training
class TestSpeakerBalancedEpochLength:
    """One small speaker must not cut the epoch short, and ``__len__`` must
    equal the number of batches ``__iter__`` yields.

    PyTorch Lightning ends a training epoch after ``len(dataloader)``
    batches, which is ``len(batch_sampler)``. ``__len__`` used to size the
    epoch from the smallest speaker (speakers x (min_utts // samples_per_speaker)
    // speakers_per_batch): with 94 speakers, one of them with 2 utterances
    and batch_size 16 / samples_per_speaker 2, that is 11 batches although
    ``__iter__`` could yield several hundred.
    """

    @pytest.mark.unit
    def test_one_small_speaker_does_not_shorten_epoch(self):
        counts = [2] + [100] * 93
        dataset = MockCountsDataset(counts)
        sampler = SpeakerBalancedBatchSampler(
            dataset, batch_size=16, samples_per_speaker=2
        )
        # 2 // 2 + 93 * (100 // 2) = 4651 speaker slots, 8 per batch
        assert len(sampler) == 4651 // 8
        for epoch in range(3):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(sampler)
            _check_batches(
                sampler, batches, lambda i: dataset.utterances[i].speaker_id
            )

    @pytest.mark.unit
    @pytest.mark.parametrize("seed", range(6))
    def test_len_matches_iter_for_uneven_speakers(self, seed):
        counts = _uneven_counts(40, 1, 180, seed)
        dataset = MockCountsDataset(counts)
        sampler = SpeakerBalancedBatchSampler(
            dataset, batch_size=16, samples_per_speaker=2
        )
        usable = sum(c // 2 for c in counts)
        # Close to "every usable utterance once per epoch"
        assert len(sampler) >= usable // 8 - max(counts) // 2
        for epoch in range(2):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(sampler)
            _check_batches(
                sampler, batches, lambda i: dataset.utterances[i].speaker_id
            )

    @pytest.mark.unit
    def test_equal_counts_keep_epoch_length(self):
        """Equal per-speaker counts: the epoch length stays
        speakers x (count // samples_per_speaker) // speakers_per_batch."""
        dataset = MockDataset(num_speakers=20, samples_per_speaker=100)
        sampler = SpeakerBalancedBatchSampler(
            dataset, batch_size=32, samples_per_speaker=4
        )
        assert len(sampler) == 20 * (100 // 4) // 8
        batches = list(sampler)
        assert len(batches) == len(sampler)
        _check_batches(sampler, batches, lambda i: dataset.utterances[i].speaker_id)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("counts", "languages", "expected_len"),
        [
            # lang 0: one 2-utt speaker, three 300-utt speakers, sixteen 50-utt
            # speakers; lang 1: 310 x 50. 5 slots per language. Lang 0 can fill
            # at most 170 batches with 5 distinct speakers each.
            ([2] + [300] * 3 + [50] * 326, [0] * 20 + [1] * 310, 170),
            # lang 0 has one big speaker and seven 4-utt speakers: only 3
            # batches can hold 5 distinct lang-0 speakers.
            ([400] + [4] * 7 + [50] * 40, [0] * 8 + [1] * 40, 3),
        ],
    )
    def test_language_balanced_len_matches_iter(self, counts, languages, expected_len):
        dataset = MockCountsDataset(counts, languages)
        sampler = SpeakerBalancedBatchSampler(
            dataset,
            batch_size=20,
            samples_per_speaker=2,
            language_group_balance=True,
        )
        assert len(sampler) == expected_len
        for epoch in range(2):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(sampler)
            _check_batches(
                sampler, batches, lambda i: dataset.utterances[i].speaker_id
            )
            for batch in batches:
                langs = Counter(
                    dataset.utterances[i].language_id for i in batch[::2]
                )
                assert langs == Counter(sampler.lang_slots)

    @pytest.mark.unit
    @pytest.mark.parametrize("world_size", [2, 3])
    def test_ddp_len_matches_iter_for_uneven_speakers(self, world_size):
        counts = [2] + _uneven_counts(60, 8, 179, 7)
        dataset = MockCountsDataset(counts)
        seen = set()
        for rank in range(world_size):
            sampler = SpeakerBalancedBatchSampler(
                dataset, batch_size=16, samples_per_speaker=2
            )
            sampler.rank = rank
            sampler.world_size = world_size
            sampler.set_epoch(4)
            batches = [tuple(b) for b in sampler]
            assert len(batches) == len(sampler)
            idx = {i for b in batches for i in b}
            assert not idx & seen
            seen |= idx

    @pytest.mark.unit
    def test_train_dataloader_epoch_length_with_uneven_speakers(self):
        """Through ``VitsModel.train_dataloader()`` with the random_split
        Subset that training uses: ``len(loader)`` (what Lightning runs per
        epoch) equals the batches the sampler yields and covers the data."""
        pytest.importorskip("pytorch_lightning")
        from torch.utils.data import random_split

        try:
            from piper_train.vits.lightning import VitsModel
        except ImportError as e:
            pytest.skip(f"Training dependencies not available: {e}")

        counts = _uneven_counts(94, 8, 179, 3)
        full = MockCountsDataset(counts)
        valid = int(len(full.utterances) * 0.1)
        train_set, _ = random_split(
            full,
            [len(full.utterances) - valid, valid],
            generator=torch.Generator().manual_seed(1234),
        )

        model = VitsModel(
            num_symbols=97,
            num_speakers=94,
            num_languages=1,
            dataset=None,
            batch_size=16,
            learning_rate=2e-4,
            use_wavlm_discriminator=False,
        )
        model._train_dataset = train_set
        model.hparams["samples_per_speaker"] = 2
        model.hparams["num_workers"] = 0

        loader = model.train_dataloader()
        sampler = loader.batch_sampler
        assert isinstance(sampler, SpeakerBalancedBatchSampler)

        train_counts = Counter(
            full.utterances[i].speaker_id for i in train_set.indices
        )
        usable = sum(c // 2 for c in train_counts.values())
        assert len(loader) >= usable // 8 - max(train_counts.values()) // 2
        for epoch in range(2):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(loader)
            _check_batches(
                sampler,
                batches,
                lambda i: full.utterances[train_set.indices[i]].speaker_id,
            )


# ---------------------------------------------------------------------------
# Language-balanced sampling gives every language slots
# ---------------------------------------------------------------------------

# Speakers per language of the public zs-v1 (v7) training data:
# ja=0, en=1, zh=2, es=3, fr=4, pt=5
V7_SPEAKERS = [20, 310, 142, 63, 28, 8]


def _language_counts(speakers_per_lang, low, high, seed):
    counts, languages = [], []
    for lang, n in enumerate(speakers_per_lang):
        counts += _uneven_counts(n, low, high, seed * 10 + lang)
        languages += [lang] * n
    return counts, languages


def _language_appearances(sampler, batches, utterance_of):
    """Speakers each language contributed over one epoch (one per
    samples_per_speaker utterances)."""
    per_lang = Counter(utterance_of(i).language_id for b in batches for i in b)
    return {
        lang: n // sampler.samples_per_speaker for lang, n in sorted(per_lang.items())
    }


@pytest.mark.training
class TestLanguageBalancedSlots:
    """With language-group balance on, every language whose speakers have
    samples_per_speaker utterances gets into the epoch, with the same weight.

    The slots used to be ``speakers_per_batch // n_lang_groups`` per language
    with the remainder given to the lowest language IDs. The zs-v1 (v7)
    training ran batch_size 20 / samples_per_speaker 4 (5 speakers per batch)
    over 6 languages: slots {ja:1, en:1, zh:1, es:1, fr:1, pt:0}, so no pt
    utterance ever reached a batch.
    """

    def _run(self, counts, languages, batch_size, sps, epochs=(0, 1, 2)):
        dataset = MockCountsDataset(counts, languages)
        sampler = SpeakerBalancedBatchSampler(
            dataset, batch_size=batch_size, samples_per_speaker=sps
        )
        assert sampler.language_group_balance is True
        assert len(sampler) > 0
        results = []
        for epoch in epochs:
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(sampler)
            _check_batches(
                sampler, batches, lambda i: dataset.utterances[i].speaker_id
            )
            results.append(
                _language_appearances(sampler, batches, dataset.utterances.__getitem__)
            )
        return sampler, results

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("batch_size", "sps"),
        [
            (20, 4),  # zs-v1 (v7): 5 speakers per batch, 6 languages
            (20, 2),  # Template A: 10 speakers per batch
            (6, 2),  # 3 speakers per batch, fewer than the 6 languages
        ],
    )
    def test_every_language_gets_equal_slots(self, batch_size, sps):
        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=1)
        sampler, results = self._run(counts, languages, batch_size, sps)
        for appearances in results:
            assert sorted(appearances) == list(range(6)), appearances
            # Every language contributes the same number of speakers, give
            # or take the one extra slot a batch hands out
            assert max(appearances.values()) - min(appearances.values()) <= 1, (
                appearances
            )
            assert sum(appearances.values()) == len(sampler) * sampler.speakers_per_batch

    @pytest.mark.unit
    def test_remainder_rotates_between_epochs(self):
        """Which languages get the extra slot is shuffled per epoch, not
        fixed to the lowest language IDs."""
        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=2)
        sampler, results = self._run(
            counts, languages, 20, 4, epochs=range(12)
        )
        assert (len(sampler) * sampler.speakers_per_batch) % 6 != 0
        favoured = set()
        for appearances in results:
            top = max(appearances.values())
            favoured |= {lang for lang, n in appearances.items() if n == top}
        assert favoured == set(range(6))

    @pytest.mark.unit
    def test_same_epoch_same_batches(self):
        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=3)
        dataset = MockCountsDataset(counts, languages)
        a = SpeakerBalancedBatchSampler(dataset, batch_size=20, samples_per_speaker=4)
        b = SpeakerBalancedBatchSampler(dataset, batch_size=20, samples_per_speaker=4)
        a.set_epoch(5)
        b.set_epoch(5)
        assert list(a) == list(b)
        b.set_epoch(6)
        assert list(a) != list(b)

    @pytest.mark.unit
    def test_divisible_slots_keep_epoch_length(self):
        """speakers_per_batch divisible by the language count: one slot per
        language, the epoch length is the largest number of batches every
        language can fill with distinct speakers (unchanged)."""
        speakers = [20, 310, 142, 63, 28, 8]
        counts, languages = _language_counts(speakers, 8, 60, seed=4)
        dataset = MockCountsDataset(counts, languages)
        sampler = SpeakerBalancedBatchSampler(
            dataset, batch_size=24, samples_per_speaker=4
        )
        expected = min(
            sum(c // 4 for c, lang in zip(counts, languages) if lang == target)
            for target in range(6)
        )
        assert len(sampler) == expected
        batches = list(sampler)
        assert len(batches) == expected
        appearances = _language_appearances(
            sampler, batches, dataset.utterances.__getitem__
        )
        assert set(appearances.values()) == {expected}

    @pytest.mark.unit
    def test_language_with_fewer_speakers_than_its_share(self, caplog):
        """A language with fewer usable speakers than its equal share puts all
        of them in every batch instead of leaving the epoch empty."""
        # 1 ja speaker, 300 en speakers, 8 speakers per batch
        counts = [400] + [40] * 300
        languages = [0] + [1] * 300
        dataset = MockCountsDataset(counts, languages)
        with caplog.at_level("WARNING"):
            sampler = SpeakerBalancedBatchSampler(
                dataset, batch_size=32, samples_per_speaker=4
            )
        assert sampler.language_group_balance is True
        assert len(sampler) == 100  # the ja speaker has 400 // 4 chunks
        batches = list(sampler)
        assert len(batches) == len(sampler)
        _check_batches(sampler, batches, lambda i: dataset.utterances[i].speaker_id)
        for batch in batches:
            langs = Counter(dataset.utterances[i].language_id for i in batch[::4])
            assert langs == {0: 1, 1: 7}
        assert "language 0" in caplog.text

    @pytest.mark.unit
    def test_language_without_usable_speakers_warns(self, caplog):
        """Languages whose speakers all have fewer than samples_per_speaker
        utterances get no slots and are reported; the rest still train."""
        counts = [3] * 4 + [40] * 30 + [40] * 30
        languages = [0] * 4 + [1] * 30 + [2] * 30
        dataset = MockCountsDataset(counts, languages)
        with caplog.at_level("WARNING"):
            sampler = SpeakerBalancedBatchSampler(
                dataset,
                batch_size=16,
                samples_per_speaker=4,
                language_group_balance=True,
            )
        assert len(sampler) > 0
        assert "language 0" in caplog.text
        batches = list(sampler)
        appearances = _language_appearances(
            sampler, batches, dataset.utterances.__getitem__
        )
        assert sorted(appearances) == [1, 2]
        assert appearances[1] == appearances[2]

    @pytest.mark.unit
    @pytest.mark.parametrize("world_size", [2, 3])
    def test_ddp_ranks_cover_every_language(self, world_size):
        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=5)
        dataset = MockCountsDataset(counts, languages)
        seen = set()
        langs = set()
        for rank in range(world_size):
            sampler = SpeakerBalancedBatchSampler(
                dataset, batch_size=20, samples_per_speaker=4
            )
            sampler.rank = rank
            sampler.world_size = world_size
            sampler.set_epoch(3)
            batches = [tuple(b) for b in sampler]
            assert len(batches) == len(sampler)
            idx = {i for b in batches for i in b}
            assert not idx & seen
            seen |= idx
            langs |= {dataset.utterances[i].language_id for i in idx}
        assert langs == set(range(6))

    @pytest.mark.unit
    def test_logs_per_language_epoch_slots(self, caplog):
        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=6)
        dataset = MockCountsDataset(counts, languages)
        with caplog.at_level("INFO"):
            SpeakerBalancedBatchSampler(dataset, batch_size=20, samples_per_speaker=4)
        assert "speakers per epoch" in caplog.text

    @pytest.mark.unit
    def test_train_dataloader_feeds_every_language(self):
        """Through ``VitsModel.train_dataloader()`` with the zs-v1 (v7)
        settings: 6 languages, batch_size 20, samples_per_speaker 4. Every
        language, pt included, reaches the batches of an epoch."""
        pytest.importorskip("pytorch_lightning")
        from torch.utils.data import random_split

        try:
            from piper_train.vits.lightning import VitsModel
        except ImportError as e:
            pytest.skip(f"Training dependencies not available: {e}")

        counts, languages = _language_counts(V7_SPEAKERS, 8, 60, seed=7)
        full = MockCountsDataset(counts, languages)
        valid = int(len(full.utterances) * 0.1)
        train_set, _ = random_split(
            full,
            [len(full.utterances) - valid, valid],
            generator=torch.Generator().manual_seed(1234),
        )

        model = VitsModel(
            num_symbols=97,
            num_speakers=len(counts),
            num_languages=6,
            dataset=None,
            batch_size=20,
            learning_rate=2e-4,
            use_wavlm_discriminator=False,
        )
        model._train_dataset = train_set
        model.hparams["samples_per_speaker"] = 4
        model.hparams["num_workers"] = 0

        loader = model.train_dataloader()
        sampler = loader.batch_sampler
        assert isinstance(sampler, SpeakerBalancedBatchSampler)
        assert sampler.language_group_balance is True

        def utterance_of(i):
            return full.utterances[train_set.indices[i]]

        for epoch in range(2):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            assert len(batches) == len(loader)
            _check_batches(sampler, batches, lambda i: utterance_of(i).speaker_id)
            appearances = _language_appearances(sampler, batches, utterance_of)
            assert sorted(appearances) == list(range(6)), appearances
            assert max(appearances.values()) - min(appearances.values()) <= 1
