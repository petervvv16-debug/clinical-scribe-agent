import os
import tempfile
import av
from faster_whisper import WhisperModel
_orig_av_open = av.open
def _patched_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _orig_av_open(*args, **kwargs)
av.open = _patched_av_open
_whisper_model = None

def get_whisper_model(model_size: str = "small"):
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _whisper_model

def transcribe_audio_bytes(audio_bytes: bytes, file_suffix: str = ".wav") -> str:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        model = get_whisper_model("small")
        segments, info = model.transcribe(
            tmp_path,
            language="zh",
            beam_size=5,
            vad_filter=True,
            initial_prompt="以下是中国医院门诊医生与患者的对话，包含症状主诉、体温血压查体、急性扁桃体炎、高血压、头孢克肟、布洛芬等医学术语。"
        )

        transcript_lines = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                transcript_lines.append(f"[{seg.start:05.1f}s - {seg.end:05.1f}s] {text}")

        return "\n".join(transcript_lines)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)