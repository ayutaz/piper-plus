#[cfg(feature = "onnx")]
use std::path::Path;

use crate::error::PiperError;

/// float32 音声データを int16 に変換 (ピーク正規化)。
///
/// 正本 `src/python/piper_train/vits/utils.py:audio_float_to_int16` とビット
/// 単位で同じ (#1084): peak = max|x| (f32)、scale = 32767 / max(0.01, peak)
/// を f32 で割り、x * scale を f32 で掛け、[-32767, 32767] に clip して 0 方向に
/// 切り捨てる。`tests/fixtures/int16_conversion/cases.json` で照合する
/// (`docs/spec/audio-parity-contract.toml` `[int16_conversion]`)。
pub fn audio_float_to_int16(audio: &[f32]) -> Vec<i16> {
    if audio.is_empty() {
        return Vec::new();
    }

    // ピーク値を検出 (最小値 0.01 でゼロ除算防止)
    let max_val = audio.iter().map(|x| x.abs()).fold(0.01f32, f32::max);

    let scale = 32767.0 / max_val;

    let mut result = Vec::with_capacity(audio.len());
    for &x in audio {
        result.push((x * scale).clamp(-32767.0, 32767.0) as i16);
    }
    result
}

/// 16-bit mono PCM の WAV (44 バイトのヘッダ + データ) を `writer` に先頭から
/// 順に書く。データ長はヘッダより先に計算するので、書いた後に戻ってヘッダを
/// 直す seek はしない (パイプ・FIFO・`>>` で開いたファイルにもそのまま書ける。
/// `docs/spec/output-file-contract.toml` `[regular_path]` seek = false)。
///
/// データが RIFF の 32 bit の長さに収まらないときは書かずに `WavWrite` を返す。
pub fn write_wav_to(
    writer: &mut impl std::io::Write,
    sample_rate: u32,
    audio: &[i16],
) -> Result<(), PiperError> {
    writer.write_all(&wav_bytes(sample_rate, audio)?)?;
    writer.flush()?;
    Ok(())
}

/// [`write_wav_to`] が書くバイト列 (ヘッダ + データ) を返す。
pub fn wav_bytes(sample_rate: u32, audio: &[i16]) -> Result<Vec<u8>, PiperError> {
    let data_size = audio
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| n.checked_add(36).is_some())
        .ok_or_else(|| {
            PiperError::WavWrite(format!(
                "{} samples do not fit in a WAV file (RIFF sizes are 32 bit)",
                audio.len()
            ))
        })?;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    // RIFF header
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(data_size + 36).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    // fmt chunk
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&sample_rate.wrapping_mul(2).to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    // data chunk
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    for &sample in audio {
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(buf)
}

/// WAV ファイルを `path` に書き出す。
///
/// `docs/spec/output-file-contract.toml` `[library]` / `[regular_path]`:
/// パスそのものを書き込みで開き (無ければ作り、あれば切り詰める)、ヘッダから
/// 順に書いて閉じる。一時ファイルと rename は使わず、seek もしない。
/// symlink は辿って先に書き、既存ファイルの mode と hard link は保つ。
/// 新しいファイルの mode は 0666 & ~umask。親ディレクトリは作らない。
/// std デバイス名 (`-` など) を特別扱いしない (ライブラリでは呼び手が選んだ
/// パスを開く)。
#[cfg(feature = "onnx")]
pub fn write_wav(path: &Path, sample_rate: u32, audio: &[i16]) -> Result<(), PiperError> {
    // 開く前にバイト列を作る: 収まらない長さで既存ファイルを切り詰めない。
    let bytes = wav_bytes(sample_rate, audio)?;
    let wav_err = |e: std::io::Error| PiperError::WavWrite(format!("{}: {e}", path.display()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(wav_err)?;
    use std::io::Write;
    file.write_all(&bytes).map_err(wav_err)?;
    file.flush().map_err(wav_err)?;
    Ok(())
}

/// WAV データを stdout にバイナリで書き出す (パイプ用)。
/// ヘッダから順に書き、seek しない ([`write_wav_to`])。
#[cfg(feature = "onnx")]
pub fn write_wav_to_stdout(sample_rate: u32, audio: &[i16]) -> Result<(), PiperError> {
    let mut stdout = std::io::stdout().lock();
    write_wav_to(&mut stdout, sample_rate, audio)
}

/// Write raw PCM int16 samples to any writer (little-endian).
///
/// This is the testable core of `write_raw_to_stdout`.
pub fn write_raw_pcm(writer: &mut impl std::io::Write, samples: &[i16]) -> Result<(), PiperError> {
    let mut buf = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    writer.write_all(&buf)?;
    writer.flush()?;
    Ok(())
}

/// raw PCM int16 データを stdout にバイナリで書き出す (WAV ヘッダなし)
#[cfg(feature = "onnx")]
pub fn write_raw_to_stdout(audio: &[i16]) -> Result<(), PiperError> {
    let mut stdout = std::io::stdout().lock();
    write_raw_pcm(&mut stdout, audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_float_to_int16_silence() {
        let audio = vec![0.0f32; 100];
        let result = audio_float_to_int16(&audio);
        assert_eq!(result.len(), 100);
        assert!(result.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_audio_float_to_int16_peak_normalization() {
        let audio = vec![0.5f32, -0.5, 1.0, -1.0];
        let result = audio_float_to_int16(&audio);
        assert_eq!(result.len(), 4);
        // 最大値 1.0 → 32767 にスケール
        assert_eq!(result[2], 32767);
        assert_eq!(result[3], -32767);
    }

    #[test]
    fn test_audio_float_to_int16_empty() {
        let result = audio_float_to_int16(&[]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_audio_float_to_int16_clipping() {
        let audio = vec![2.0f32, -2.0]; // 範囲外の値
        let result = audio_float_to_int16(&audio);
        // ピーク正規化で 2.0 → 32767, -2.0 → -32767
        assert_eq!(result[0], 32767);
        assert_eq!(result[1], -32767);
    }

    #[test]
    fn test_write_raw_pcm_little_endian() {
        let samples = vec![0x0100i16, -1i16, 0i16];
        let mut buf = Vec::new();
        write_raw_pcm(&mut buf, &samples).unwrap();
        // 0x0100 in LE = [0x00, 0x01]
        // -1 in LE = [0xFF, 0xFF]
        // 0 in LE = [0x00, 0x00]
        assert_eq!(buf, vec![0x00, 0x01, 0xFF, 0xFF, 0x00, 0x00]);
    }

    #[test]
    fn test_write_raw_pcm_empty() {
        let mut buf = Vec::new();
        write_raw_pcm(&mut buf, &[]).unwrap();
        assert!(buf.is_empty());
    }

    #[test]
    fn test_wav_bytes_header_lengths_written_first() {
        let bytes = wav_bytes(22050, &[1, -2, 3]).unwrap();
        assert_eq!(bytes.len(), 44 + 6);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 36 + 6);
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 6);
        assert_eq!(&bytes[44..], &[1, 0, 0xfe, 0xff, 3, 0]);
    }

    /// `write_wav_to` takes any writer (no `Seek` bound): a pipe gets the
    /// whole WAV in order.
    #[test]
    fn test_write_wav_to_plain_writer() {
        let mut out = Vec::new();
        write_wav_to(&mut out, 16000, &[7, 8]).unwrap();
        assert_eq!(out, wav_bytes(16000, &[7, 8]).unwrap());
    }

    /// `[regular_path]` of the output file contract: a FIFO cannot seek, so
    /// a writer that patched the header afterwards failed with ESPIPE.
    #[cfg(all(unix, feature = "onnx"))]
    #[test]
    fn test_write_wav_fifo_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("out.wav");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let reader = {
            let fifo = fifo.clone();
            std::thread::spawn(move || std::fs::read(fifo).unwrap())
        };
        write_wav(&fifo, 22050, &[5, 6, 7]).unwrap();
        assert_eq!(
            reader.join().unwrap(),
            wav_bytes(22050, &[5, 6, 7]).unwrap()
        );
    }

    /// A symlink is followed (it stays a link, its target gets the bytes),
    /// and an existing file keeps its mode and hard links (no rename).
    #[cfg(all(unix, feature = "onnx"))]
    #[test]
    fn test_write_wav_follows_symlink_keeps_mode_and_hard_link() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.wav");
        let link = dir.path().join("link.wav");
        let alias = dir.path().join("alias.wav");
        std::fs::write(&target, vec![b'x'; 4096]).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::hard_link(&target, &alias).unwrap();
        std::os::unix::fs::symlink("target.wav", &link).unwrap();

        write_wav(&link, 22050, &[1, 2]).unwrap();

        let expected = wav_bytes(22050, &[1, 2]).unwrap();
        assert_eq!(std::fs::read_link(&link).unwrap(), Path::new("target.wav"));
        assert_eq!(std::fs::read(&target).unwrap(), expected);
        let meta = std::fs::metadata(&target).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(meta.ino(), std::fs::metadata(&alias).unwrap().ino());
    }

    /// The parent directory is not created.
    #[cfg(feature = "onnx")]
    #[test]
    fn test_write_wav_does_not_create_parent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing").join("out.wav");
        assert!(write_wav(&path, 22050, &[1]).is_err());
        assert!(!dir.path().join("missing").exists());
    }
}
