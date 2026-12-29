// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "demix/demix.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ov_demix
{
    namespace
    {
        // The same as torch.linspace (float).
        std::vector<float> linspace(double start, double end, int64_t steps)
        {
            std::vector<float> values(static_cast<size_t>(steps));
            if (steps == 1)
            {
                values[0] = static_cast<float>(start);
                return values;
            }
            const float s = static_cast<float>(start);
            const float e = static_cast<float>(end);
            const float step = (e - s) / static_cast<float>(steps - 1);
            const int64_t halfway = steps / 2;
            for (int64_t i = 0; i < steps; ++i)
            {
                values[static_cast<size_t>(i)] = (i < halfway) ? s + step * static_cast<float>(i)
                                                               : e - step * static_cast<float>(steps - i - 1);
            }
            return values;
        }

        // Fade-in and fade-out linear ramps on a window of ones.
        std::vector<float> getWindowingArray(int64_t window_size, int64_t fade_size)
        {
            const auto fadein = linspace(0.0, 1.0, fade_size);
            const auto fadeout = linspace(1.0, 0.0, fade_size);

            std::vector<float> window(static_cast<size_t>(window_size), 1.f);
            std::copy(fadein.begin(), fadein.end(), window.begin());
            std::copy(fadeout.begin(), fadeout.end(), window.end() - fade_size);
            return window;
        }

        // torch.nan_to_num(x, nan=0): NaN becomes 0, +-infinity the largest finite float.
        inline float nanToNum(float value)
        {
            if (std::isnan(value))
            {
                return 0.f;
            }
            if (std::isinf(value))
            {
                return value > 0 ? std::numeric_limits<float>::max() : std::numeric_limits<float>::lowest();
            }
            return value;
        }

        // A stereo signal as [2][samples]. A mono track is used for both channels.
        std::vector<float> makeStereoFromTrack(const AudioTrack& track)
        {
            if (!track.first)
            {
                throw std::runtime_error("makeStereoFromTrack: track.first (left, or mono channel) is not set!");
            }

            if (track.first->empty())
            {
                throw std::runtime_error("makeStereoFromTrack: track.first (left, or mono channel) has no samples!");
            }

            if (track.second && track.second->size() != track.first->size())
            {
                throw std::runtime_error("makeStereoFromTrack: mismatched number of samples between L & R channels");
            }

            const size_t n_samples = track.first->size();
            std::vector<float> output(2 * n_samples);
            std::memcpy(output.data(), track.first->data(), n_samples * sizeof(float));
            std::memcpy(output.data() + n_samples, (track.second ? track.second : track.first)->data(), n_samples * sizeof(float));
            return output;
        }

        // Pads each of the 'rows' rows of 'src' (length 'length') to left + length + right samples.
        // Reflect padding, like torch's, needs each padding to be smaller than the length.
        std::vector<float> pad(const std::vector<float>& src, int64_t rows, int64_t length, int64_t left, int64_t right,
            DemixModel::PadMode pad_mode)
        {
            if (pad_mode != DemixModel::PadMode::Reflect && pad_mode != DemixModel::PadMode::Constant0)
            {
                throw std::runtime_error("Unsupported pad mode: " + std::to_string((int)pad_mode));
            }
            if (pad_mode == DemixModel::PadMode::Reflect && (left >= length || right >= length))
            {
                throw std::runtime_error("Padding size should be less than the corresponding input dimension");
            }

            const int64_t out_length = left + length + right;
            std::vector<float> out(static_cast<size_t>(rows * out_length), 0.f);
            for (int64_t r = 0; r < rows; ++r)
            {
                const float* in = src.data() + r * length;
                float* dst = out.data() + r * out_length;
                std::copy(in, in + length, dst + left);
                if (pad_mode == DemixModel::PadMode::Reflect)
                {
                    for (int64_t i = 0; i < left; ++i)
                    {
                        dst[i] = in[left - i];
                    }
                    for (int64_t i = 0; i < right; ++i)
                    {
                        dst[left + length + i] = in[length - 2 - i];
                    }
                }
            }
            return out;
        }
    }

    // This function is a C++ port of the 'demix' function found within ZFTurbo's excellent 'Music-Source-Separation-Training' project.
    // Here's a link to the implementation that was ported: https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/a8a862231de29e6832a26c590e5c29f82f736f66/utils/model_utils.py#L15
    // Note that there are some minor tweaks...
    std::vector<AudioTrack> Demix(std::shared_ptr<DemixModel> model,
        const AudioTrack& track,
        const int n_overlap,
        ProgressUpdate fn,
        void* progress_update_user)
    {
        if (!model)
        {
            throw std::runtime_error("model is null!");
        }

        std::vector<float> mix = makeStereoFromTrack(track);

        const bool bMonoInput = !track.second;

        const int64_t chunk_size = model->chunk_size();
        const int64_t num_overlap = n_overlap;
        const int64_t fade_size = chunk_size / 10;
        const int64_t step = chunk_size / num_overlap;
        const int64_t border = chunk_size - step;
        const int64_t length_init = static_cast<int64_t>(track.first->size());
        int64_t length = length_init; // of the (padded) mix

        std::vector<float> windowing_array;

        const auto pad_mode = model->pad_mode();

        if (model->PadOuterAndCrossFade())
        {
            windowing_array = getWindowingArray(chunk_size, fade_size);
            if (length_init > 2 * border && border > 0)
            {
                mix = pad(mix, 2, length, border, border, pad_mode);
                length += 2 * border;
            }
        }

        const int64_t num_instruments = model->num_instruments();
        const size_t row_count = static_cast<size_t>(num_instruments * 2); // a stem's two channels

        std::vector<float> result(row_count * static_cast<size_t>(length), 0.f);
        std::vector<float> counter(row_count * static_cast<size_t>(length), 0.f);

        std::vector<float> x(row_count * static_cast<size_t>(chunk_size));

        int64_t i = 0;
        while (i < length)
        {
            // part = mix[:, i:i + chunk_size], padded on the right to chunk_size
            const int64_t chunk_len = std::min(chunk_size, length - i);
            auto part_pad_mode = pad_mode;
            if (pad_mode == DemixModel::PadMode::Reflect && chunk_len <= chunk_size / 2)
            {
                part_pad_mode = DemixModel::PadMode::Constant0;
            }
            std::vector<float> slice(static_cast<size_t>(2 * chunk_len));
            for (int c = 0; c < 2; ++c)
            {
                std::copy(mix.begin() + c * length + i, mix.begin() + c * length + i + chunk_len, slice.begin() + c * chunk_len);
            }
            const auto part = pad(slice, 2, chunk_len, 0, chunk_size - chunk_len, part_pad_mode);

            model->run(part.data(), x.data());

            const int64_t start = i;
            const int64_t seg_len = chunk_len;
            i += step;
            if (model->PadOuterAndCrossFade())
            {
                auto window = windowing_array;
                if (i - step == 0) //First audio chunk, no fadein
                {
                    std::fill(window.begin(), window.begin() + fade_size, 1.f);
                }
                else if (i >= length) // Last audio chunk, no fadeout
                {
                    std::fill(window.end() - fade_size, window.end(), 1.f);
                }

                //result[..., start:start + seg_len] += x[j, ..., :seg_len].cpu() * window[..., :seg_len]
                //counter[..., start:start + seg_len] += window[..., :seg_len]
                for (size_t row = 0; row < row_count; ++row)
                {
                    float* r = result.data() + row * length + start;
                    float* c = counter.data() + row * length + start;
                    const float* xs = x.data() + row * chunk_size;
                    for (int64_t j = 0; j < seg_len; ++j)
                    {
                        r[j] += xs[j] * window[j];
                        c[j] += window[j];
                    }
                }
            }
            else
            {
                //result[..., start:start + seg_len] += x[j, ..., :seg_len].cpu()
                //counter[..., start:start + seg_len] += 1.0
                for (size_t row = 0; row < row_count; ++row)
                {
                    float* r = result.data() + row * length + start;
                    float* c = counter.data() + row * length + start;
                    const float* xs = x.data() + row * chunk_size;
                    for (int64_t j = 0; j < seg_len; ++j)
                    {
                        r[j] += xs[j];
                        c[j] += 1.f;
                    }
                }
            }

            if (fn)
            {
                double perc_complete = (double)(i) / (double)length;
                if (!fn(perc_complete, progress_update_user))
                {
                    return {};
                }
            }
        }

        // estimated_sources = nan_to_num(result / counter), without the border that was added
        int64_t first = 0;
        int64_t count = length;
        if (model->PadOuterAndCrossFade() && length_init > 2 * border && border > 0)
        {
            first = border;
            count = length - 2 * border;
        }

        std::vector<AudioTrack> ret_tracks;
        for (int64_t instrument = 0; instrument < num_instruments; ++instrument)
        {
            AudioTrack out_track;
            for (int channel = 0; channel < (bMonoInput ? 1 : 2); ++channel)
            {
                const size_t row = static_cast<size_t>(instrument * 2 + channel);
                auto samples = std::make_shared<std::vector<float>>(static_cast<size_t>(count));
                const float* r = result.data() + row * length + first;
                const float* c = counter.data() + row * length + first;
                for (int64_t j = 0; j < count; ++j)
                {
                    (*samples)[static_cast<size_t>(j)] = nanToNum(r[j] / c[j]);
                }
                (channel == 0 ? out_track.first : out_track.second) = samples;
            }
            ret_tracks.emplace_back(out_track);
        }
        return ret_tracks;
    }

    void GenerateInstrumental(const AudioTrack& stem_track, AudioTrack& input_output)
    {
        if (!stem_track.first)
        {
            throw std::runtime_error("GenerateInstrumental: stem_track track is missing first channel");
        }

        if (!input_output.first)
        {
            throw std::runtime_error("GenerateInstrumental: input_output track is missing first channel");
        }

        if (stem_track.second && !input_output.second)
        {
            throw std::runtime_error("GenerateInstrumental: input_output track is missing second channel");
        }

        if (stem_track.first->empty())
        {
            throw std::runtime_error("GenerateInstrumental: No samples in stem track, first channel");
        }

        if (stem_track.first->size() != input_output.first->size())
        {
            throw std::runtime_error("GenerateInstrumental: mismatched number of samples in first channel");
        }

        {
            auto* pStem = stem_track.first->data();
            auto* pInputOutput = input_output.first->data();
            for (int i = 0; i < stem_track.first->size(); i++)
            {
                pInputOutput[i] = pInputOutput[i] - pStem[i];
            }
        }

        if (stem_track.second)
        {
            if (stem_track.second->empty())
            {
                throw std::runtime_error("GenerateInstrumental: No samples in stem track, second channel");
            }

            if (stem_track.second->size() != input_output.second->size())
            {
                throw std::runtime_error("GenerateInstrumental: mismatched number of samples in second channel");
            }

            auto* pStem = stem_track.second->data();
            auto* pInputOutput = input_output.second->data();
            for (int i = 0; i < stem_track.second->size(); i++)
            {
                pInputOutput[i] = pInputOutput[i] - pStem[i];
            }
        }
    }
}
