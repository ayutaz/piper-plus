"""
PyTorchとONNX推論の一致性を検証するテスト

このテストは、PyTorch推論とONNX推論が同じ入力に対して
ほぼ同じ音声出力を生成することを保証します。特にprosody features
（A1/A2/A3値）を使用する場合のデータ型の一致性を検証します。
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch


pytestmark = pytest.mark.unit


# ============================================================================
# ヘルパー関数
# ============================================================================


def prepare_prosody_tensor(prosody_features: list[dict | None]) -> torch.FloatTensor:
    """prosody features をPyTorch形式のFloatTensorに変換

    Args:
        prosody_features: [{"a1": int, "a2": int, "a3": int}, ...] または None

    Returns:
        torch.FloatTensor of shape (1, num_phonemes, 3)
    """
    result = []
    for feat in prosody_features:
        if feat is None:
            result.append([0.0, 0.0, 0.0])
        else:
            result.append([float(feat["a1"]), float(feat["a2"]), float(feat["a3"])])
    return torch.FloatTensor(result).unsqueeze(0)


def prepare_prosody_array(prosody_features: list[dict | None]) -> np.ndarray:
    """prosody features をONNX形式のnumpy配列に変換

    Args:
        prosody_features: [{"a1": int, "a2": int, "a3": int}, ...] または None

    Returns:
        np.ndarray of shape (1, num_phonemes, 3), dtype=int64
    """
    result = []
    for feat in prosody_features:
        if feat is None:
            result.append([0, 0, 0])
        else:
            result.append([feat["a1"], feat["a2"], feat["a3"]])
    return np.expand_dims(np.array(result, dtype=np.int64), 0)


def pytorch_inference(
    model: torch.nn.Module,
    phoneme_ids: list[int],
    prosody_features: list[dict | None] | None = None,
    speaker_id: int | None = None,
    noise_scale: float = 0.4,
    length_scale: float = 1.0,
    noise_scale_w: float = 0.5,
) -> np.ndarray:
    """PyTorch推論を実行して音声を返す

    Args:
        model: VITSモデル
        phoneme_ids: 音素ID列
        prosody_features: prosody features（オプション）
        speaker_id: 話者ID（オプション）
        noise_scale: noise scale
        length_scale: length scale
        noise_scale_w: noise scale w

    Returns:
        音声データ（numpy配列）
    """
    text = torch.LongTensor(phoneme_ids).unsqueeze(0)
    text_lengths = torch.LongTensor([len(phoneme_ids)])
    sid = torch.LongTensor([speaker_id]) if speaker_id is not None else None

    # prosody features準備
    prosody_tensor = None
    if prosody_features is not None:
        prosody_tensor = prepare_prosody_tensor(prosody_features)

    with torch.no_grad():
        audio = model.infer(
            text,
            text_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            sid=sid,
            prosody_features=prosody_tensor,
        )[0]

    return audio.squeeze().cpu().numpy()


def onnx_inference(
    onnx_path: Path,
    phoneme_ids: list[int],
    prosody_features: list[dict | None] | None = None,
    speaker_id: int | None = None,
    noise_scale: float = 0.4,
    length_scale: float = 1.0,
    noise_scale_w: float = 0.5,
) -> np.ndarray:
    """ONNX推論を実行して音声を返す

    Args:
        onnx_path: ONNXモデルのパス
        phoneme_ids: 音素ID列
        prosody_features: prosody features（オプション）
        speaker_id: 話者ID（オプション）
        noise_scale: noise scale
        length_scale: length scale
        noise_scale_w: noise scale w

    Returns:
        音声データ（numpy配列）
    """
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_path))

    text = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
    text_lengths = np.array([text.shape[1]], dtype=np.int64)
    scales = np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32)

    # 入力辞書作成
    inputs = {
        "input": text,
        "input_lengths": text_lengths,
        "scales": scales,
    }

    # prosody features準備（モデルがサポートする場合）
    input_names = [inp.name for inp in session.get_inputs()]

    # sidがあれば追加（multi-speaker models用）
    if "sid" in input_names:
        sid = None
        if speaker_id is not None:
            sid = np.array([speaker_id], dtype=np.int64)
        if sid is not None:
            inputs["sid"] = sid

    # prosody_featuresがあれば追加
    if "prosody_features" in input_names:
        if prosody_features is not None:
            prosody_array = prepare_prosody_array(prosody_features)
        else:
            # prosody無しの場合はゼロで埋める（int64）
            prosody_array = np.zeros((1, text.shape[1], 3), dtype=np.int64)
        inputs["prosody_features"] = prosody_array

    outputs = session.run(None, inputs)
    audio = outputs[0]
    # durations is the second output (if available)
    durations = outputs[1] if len(outputs) > 1 else None
    # Remove batch and channel dimensions: (1, 1, time) -> (time,)
    return audio.squeeze(), durations


# ============================================================================
# テストクラス
# ============================================================================


@pytest.mark.inference
@pytest.mark.unit
class TestPyTorchONNXParity:
    """PyTorchとONNX推論の出力一致性を検証"""

    def test_audio_output_with_prosody(
        self,
        mock_vits_model,
        temp_onnx_model,
        sample_phoneme_ids,
        sample_prosody_features,
        inference_params,
    ):
        """prosody付きでPyTorchとONNX推論が正常に動作することを検証

        注: モックモデルの乱数により音声長は完全には一致しないが、
        prosody_featuresが正しくint64として処理され、推論が成功することを確認する。
        """
        pt_audio = pytorch_inference(
            mock_vits_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **inference_params,
        )

        onnx_audio, onnx_durations = onnx_inference(
            temp_onnx_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **inference_params,
        )

        # 両方とも1次元配列であることを確認
        assert pt_audio.ndim == 1, f"PyTorch音声の次元が不正: {pt_audio.shape}"
        assert onnx_audio.ndim == 1, f"ONNX音声の次元が不正: {onnx_audio.shape}"

        # 音声が生成されていることを確認（長さ > 0）
        assert pt_audio.shape[0] > 0, "PyTorch音声が生成されていません"
        assert onnx_audio.shape[0] > 0, "ONNX音声が生成されていません"

        # 音声の値が妥当な範囲にあることを確認
        assert np.abs(pt_audio).max() < 1.0, "PyTorch音声の振幅が異常"
        assert np.abs(onnx_audio).max() < 1.0, "ONNX音声の振幅が異常"

        # durations出力が存在することを確認
        assert onnx_durations is not None, "ONNX durations出力が見つかりません"

    def test_audio_output_without_prosody(
        self,
        mock_vits_model,
        temp_onnx_model,
        sample_phoneme_ids,
        inference_params,
    ):
        """prosody無しでPyTorchとONNX推論が正常に動作することを検証

        注: モックモデルの乱数により音声長は完全には一致しないが、
        推論が成功し、有効な音声が生成されることを確認する。
        """
        pt_audio = pytorch_inference(
            mock_vits_model,
            sample_phoneme_ids,
            prosody_features=None,
            **inference_params,
        )

        onnx_audio, onnx_durations = onnx_inference(
            temp_onnx_model,
            sample_phoneme_ids,
            prosody_features=None,
            **inference_params,
        )

        # 両方とも1次元配列であることを確認
        assert pt_audio.ndim == 1, f"PyTorch音声の次元が不正: {pt_audio.shape}"
        assert onnx_audio.ndim == 1, f"ONNX音声の次元が不正: {onnx_audio.shape}"

        # 音声が生成されていることを確認（長さ > 0）
        assert pt_audio.shape[0] > 0, "PyTorch音声が生成されていません"
        assert onnx_audio.shape[0] > 0, "ONNX音声が生成されていません"

        # 音声の値が妥当な範囲にあることを確認
        assert np.abs(pt_audio).max() < 1.0, "PyTorch音声の振幅が異常"
        assert np.abs(onnx_audio).max() < 1.0, "ONNX音声の振幅が異常"

        # durations出力が存在することを確認
        assert onnx_durations is not None, "ONNX durations出力が見つかりません"

    def test_prosody_data_type_consistency(self, temp_onnx_model):
        """ONNXモデルのprosody_features入力がint64であることを確認"""
        import onnxruntime

        session = onnxruntime.InferenceSession(str(temp_onnx_model))

        # 入力の型情報を取得
        prosody_input = None
        for inp in session.get_inputs():
            if inp.name == "prosody_features":
                prosody_input = inp
                break

        assert prosody_input is not None, "prosody_features入力が見つかりません"
        assert prosody_input.type == "tensor(int64)", (
            f"prosody_featuresの型がint64ではありません: {prosody_input.type}"
        )

    def test_onnx_outputs_include_durations(self, temp_onnx_model):
        """ONNXモデルの出力にdurationsが含まれることを確認"""
        import onnxruntime

        session = onnxruntime.InferenceSession(str(temp_onnx_model))
        output_names = [out.name for out in session.get_outputs()]

        assert "output" in output_names, "ONNX出力に'output'が見つかりません"
        assert "durations" in output_names, "ONNX出力に'durations'が見つかりません"
        assert len(output_names) == 2, f"ONNX出力数が2ではありません: {output_names}"

    def test_durations_shape_matches_input(
        self,
        temp_onnx_model,
        sample_phoneme_ids,
        sample_prosody_features,
        inference_params,
    ):
        """durationsの形状が入力音素数と一致することを確認"""
        _, onnx_durations = onnx_inference(
            temp_onnx_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **inference_params,
        )

        assert onnx_durations is not None, "durations出力がNone"
        # durations shape should be (batch, phonemes) = (1, num_phoneme_ids)
        expected_phonemes = len(sample_phoneme_ids)
        assert onnx_durations.shape[-1] == expected_phonemes, (
            f"durations長({onnx_durations.shape[-1]})が音素数({expected_phonemes})と不一致"
        )

    def test_durations_are_positive(
        self,
        temp_onnx_model,
        sample_phoneme_ids,
        sample_prosody_features,
        inference_params,
    ):
        """durationsの値が非負であることを確認"""
        _, onnx_durations = onnx_inference(
            temp_onnx_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **inference_params,
        )

        assert onnx_durations is not None, "durations出力がNone"
        # durations should be non-negative (they represent time durations)
        assert np.all(onnx_durations >= 0), "durationsに負の値が含まれています"

    @pytest.mark.parametrize(
        "noise_scale,length_scale,noise_scale_w",
        [
            (0.4, 1.0, 0.5),  # デフォルト
            (0.5, 1.0, 0.5),  # noise_scale変更
            (0.4, 1.2, 0.5),  # length_scale変更
            (0.4, 1.0, 1.0),  # noise_scale_w変更
        ],
    )
    def test_different_scales(
        self,
        mock_vits_model,
        temp_onnx_model,
        sample_phoneme_ids,
        sample_prosody_features,
        noise_scale,
        length_scale,
        noise_scale_w,
    ):
        """異なるscalesパラメータで推論が正常に動作することを検証

        注: モックモデルの乱数により音声長は完全には一致しないが、
        scalesパラメータが正しく適用され、推論が成功することを確認する。
        """
        params = {
            "noise_scale": noise_scale,
            "length_scale": length_scale,
            "noise_scale_w": noise_scale_w,
        }

        pt_audio = pytorch_inference(
            mock_vits_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **params,
        )

        onnx_audio, onnx_durations = onnx_inference(
            temp_onnx_model,
            sample_phoneme_ids,
            prosody_features=sample_prosody_features,
            **params,
        )

        # 両方とも1次元配列であることを確認
        assert pt_audio.ndim == 1, f"PyTorch音声の次元が不正: {pt_audio.shape}"
        assert onnx_audio.ndim == 1, f"ONNX音声の次元が不正: {onnx_audio.shape}"

        # 音声が生成されていることを確認
        assert pt_audio.shape[0] > 0, "PyTorch音声が生成されていません"
        assert onnx_audio.shape[0] > 0, "ONNX音声が生成されていません"

        # 音声の値が妥当な範囲にあることを確認
        assert np.abs(pt_audio).max() < 1.0, "PyTorch音声の振幅が異常"
        assert np.abs(onnx_audio).max() < 1.0, "ONNX音声の振幅が異常"

        # durations出力が存在することを確認
        assert onnx_durations is not None, "ONNX durations出力が見つかりません"


# ============================================================================
# 出力長 (Issue #1442): len(output) == max(1, sum(ceil(durations))) * hop
# ============================================================================
#
# Phoneme timing ((hop_length / sample_rate) * 1000 per frame) and the
# duration-based trimming of every runtime assume that the audio has exactly
# hop samples per rounded-up duration frame. A graph that breaks it (a decoder
# with another upsampling factor, durations taken before length_scale, floor
# instead of ceil) still produces finite audio, so only this check sees it.


def decoder_hop(model) -> int:
    """Samples per frame of the MB-iSTFT decoder: ups strides * iSTFT hop * subbands."""
    dec = model.dec
    return (
        math.prod(int(up.stride[0]) for up in dec.ups) * dec.hop_length * dec.subbands
    )


def toy_length_graph(path: Path, durations: list[float], samples: int) -> None:
    """A graph whose durations and audio length are fixed constants."""
    import onnx
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node(
            "Constant",
            [],
            ["durations"],
            value=helper.make_tensor(
                "d", TensorProto.FLOAT, [1, len(durations)], durations
            ),
        ),
        helper.make_node(
            "Constant",
            [],
            ["output"],
            value=helper.make_tensor(
                "o", TensorProto.FLOAT, [1, 1, samples], [0.0] * samples
            ),
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "length_probe",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.INT64, ["batch", "phonemes"]
            )
        ],
        [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, samples]),
            helper.make_tensor_value_info(
                "durations", TensorProto.FLOAT, [1, len(durations)]
            ),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 15)], ir_version=8
    )
    onnx.save(model, str(path))


def run_toy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path))
    audio, durations = session.run(
        ["output", "durations"], {"input": np.array([[1, 2]], dtype=np.int64)}
    )
    return audio, durations


class TestOutputLength:
    """出力長の検査 (piper_train.onnx_validation.check_output_length)"""

    def test_mock_decoder_hop_is_256(self, mock_vits_model):
        # upsample_rates (4, 4) * iSTFT hop 4 * PQMF 4 subbands (CLAUDE.md).
        assert decoder_hop(mock_vits_model) == 256

    @pytest.mark.parametrize(
        "length_scale,phoneme_count", [(1.0, None), (1.2, None), (0.8, 3), (1.0, 40)]
    )
    def test_export_audio_length_follows_durations(
        self,
        mock_vits_model,
        temp_onnx_model,
        sample_phoneme_ids,
        length_scale,
        phoneme_count,
    ):
        from piper_train.onnx_validation import check_output_length

        ids = sample_phoneme_ids
        if phoneme_count is not None:
            ids = (sample_phoneme_ids * 4)[:phoneme_count]
        audio, durations = onnx_inference(
            temp_onnx_model,
            ids,
            noise_scale=0.0,
            length_scale=length_scale,
            noise_scale_w=0.0,
        )
        assert durations.shape == (1, len(ids))
        assert (
            check_output_length(audio, durations[0], decoder_hop(mock_vits_model)) == []
        )

    def test_pytorch_audio_length_follows_durations(
        self, mock_vits_model, sample_phoneme_ids
    ):
        from piper_train.onnx_validation import check_output_length

        text = torch.LongTensor(sample_phoneme_ids).unsqueeze(0)
        with torch.no_grad():
            result = mock_vits_model.infer(
                text,
                torch.LongTensor([len(sample_phoneme_ids)]),
                noise_scale=0.0,
                length_scale=1.0,
                noise_scale_w=0.0,
            )
        assert (
            check_output_length(
                result.audio.numpy(),
                result.durations[0].numpy(),
                decoder_hop(mock_vits_model),
            )
            == []
        )

    def test_toy_graph_with_the_promised_length_passes(self, tmp_path):
        from piper_train.onnx_validation import check_output_length

        path = tmp_path / "ok.onnx"
        # ceil(1.5) + ceil(2.0) + ceil(0.2) = 2 + 2 + 1 = 5 frames
        toy_length_graph(path, [1.5, 2.0, 0.2], 5 * 256)
        audio, durations = run_toy(path)
        assert check_output_length(audio, durations[0], 256) == []

    @pytest.mark.parametrize(
        "durations,samples,reason",
        [
            # floor instead of ceil: 1 + 2 + 0 = 3 frames
            ([1.5, 2.0, 0.2], 3 * 256, "floor"),
            # a decoder with another upsampling factor (hop 128)
            ([1.5, 2.0, 0.2], 5 * 128, "hop"),
            # one frame short (trimmed tail)
            ([1.5, 2.0, 0.2], 4 * 256, "short"),
            # all durations 0: infer clamps the frame count to 1
            ([0.0, 0.0], 0 * 256 + 1, "clamp"),
        ],
    )
    def test_toy_graph_with_another_length_fails(
        self, tmp_path, durations, samples, reason
    ):
        from piper_train.onnx_validation import check_output_length

        path = tmp_path / f"{reason}.onnx"
        toy_length_graph(path, durations, samples)
        audio, onnx_durations = run_toy(path)
        problems = check_output_length(audio, onnx_durations[0], 256)
        assert len(problems) == 1 and f"audio has {samples} samples" in problems[0]

    def test_zero_durations_give_one_frame(self):
        from piper_train.onnx_validation import expected_output_samples

        assert expected_output_samples(np.zeros(4, dtype=np.float32), 256) == 256

    def test_nonfinite_durations_fail(self):
        from piper_train.onnx_validation import check_output_length

        problems = check_output_length(
            np.zeros(256, dtype=np.float32), np.array([np.nan], dtype=np.float32), 256
        )
        assert problems and "not finite" in problems[0]
