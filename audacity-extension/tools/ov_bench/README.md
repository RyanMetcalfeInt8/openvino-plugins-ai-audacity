# ov_bench

Runs the OpenVINO AI effects from the command line, without Audacity. It loads the extension's native library
(`openvino_ai_effects`) and makes the same calls, with the same arguments, as the extension's JavaScript
(`audacity-extension/js/*.js`), so it exercises what ships: the model catalog, device handling and cache included.

It measures **speed** and writes the **outputs**. It does not measure accuracy; the output files are laid out so that
a separate harness (for example one comparing against the PyTorch models) can pick them up.

## Build

It is a target of the extension's CMake project and has no OpenVINO or Torch dependency of its own:

    cmake --build build --config Release --target ov_bench

`dev_install.bat` builds it as well. It lands in `build\audacity-extension\Release\ov_bench.exe`; the `ov_bench.bat`
in the repository root runs it with the dev defaults.

By default it loads the library from the installed dev extension
(`%LOCALAPPDATA%\Audacity\Audacity4Development\extensions\openvino-ai-effects-dev\platform\windows\x86_64`), where
the OpenVINO and Torch DLLs are next to it. Use `--library <path>` for another build. The models folder is `--models`
or `OPENVINO_AI_MODEL_ROOT`.

## Use

    ov_bench --list                                   devices, every effect's settings, installed models and voices
    ov_bench --effect music-separation --input wavs --model all --device GPU,CPU --out results
    ov_bench --effect speech-to-text --input talk.wav --model all --set language=en --set useVad=0
    ov_bench --effect super-resolution --input a.wav --vary steps=20,50 --vary seed=1,2 --repeat 3
    ov_bench --effect text-to-speech --input sentences/ --set voice=bf_emma --set language=en-gb

* `--input` is a file or a folder (repeatable). Effects take `.wav`, except text-to-speech, which takes `.txt`.
  Inputs are converted to what the effect gets from Audacity (rate and channels, e.g. 16 kHz mono for speech-to-text).
* `--model` is a list of model ids, or `all` (default) for every installed model. `--device` is a list, or `all`;
  the default is the first device, like the extension's dialogs.
* `--set name=value` sets an effect setting for every run; `--vary name=a,b,c` runs each value (all combinations).
  `--list` shows the settings of each effect with their defaults.
* `--repeat n` runs each combination n times. `--cache <folder>` turns the OpenVINO model cache on.
* A failing run is recorded and the batch goes on (`--stop-on-error` to stop). Exit code: 0 all ok, 1 a run failed,
  2 bad command line.

## Results

Under `--out` (default `ov_bench_results`):

    report.json, report.csv        one record per run, rewritten after every run
    <effect>/<model>/<device>[_vary...]/<input>.<output name>.wav     32-bit float WAV, e.g. fox.Vocals.wav
    <effect>/<model>/<device>/<input>.transcript.tsv                   speech-to-text: start, end, text

Per run: `create_ms` (starting the job), `first_progress_ms` (time until the job first reports progress, which is
mostly model loading and compiling), `run_ms` (the whole job), `input_seconds`/`output_seconds`, `realtime_factor`
(audio seconds per second of run time; for text-to-speech, the speech produced) and `peak_memory_mb` (peak working set
of the process so far, so it only grows over a batch; run models separately for per-model memory).

## One definition of the settings

The effects, their settings (names, types, defaults, ranges, choices) and how a job is started from them are defined once,
in the native library (`native/effects.cpp`, documented in `native/effects.h`). `ov_bench` asks for them with
`effects.describe` and starts jobs with `effects.start`, giving the settings by name, exactly as the extension's
JavaScript does (`js/common.js` builds its dialog parameters from the same description). There is nothing in this tool
to keep in step: a new setting or effect appears here, in `--list` and in `--set`, as soon as the library has it.
`ov_bench --describe` prints the raw description (JSON).
