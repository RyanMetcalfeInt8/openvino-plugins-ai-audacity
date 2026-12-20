# FSMN-VAD

A voice activity detection (VAD) model, based on the official [funasr/fsmn-vad](https://huggingface.co/funasr/fsmn-vad) checkpoint.

This is a *supporting* model. It isn't an effect on its own. Instead, effects that can benefit from knowing where speech is (such as **Whisper Transcription**) use it to find the start / end of each speech segment, so that silence and non-speech audio can be skipped.

Unfortunately, a pre-converted OpenVINO version of this model is not yet available for download.

If you want to try converting it yourself, use the `genai-cli` export tool from [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) to export the `funasr/fsmn-vad` checkpoint. The exported folder (named `fsmn-vad-ov`) must contain `config.json`, `openvino_model.xml`, `openvino_model.bin` and `am.mvn`.

Place this folder in `openvino-models/voice_activity_detection/`, and restart Audacity. After this, the model should show up as 'Installed', and effects that support VAD will allow it to be enabled.
