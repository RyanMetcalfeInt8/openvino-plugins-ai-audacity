// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <complex>

#include <demix/demix.h>
#include <dsp/stft.h>

namespace ov_demix
{
    class Apollo : public DemixModel
    {
    public:

        Apollo(const std::string& model_dir,
            const std::string& device,
            const std::string& cache_dir = "");

        void run(const float* mix, float* out) override;
        int64_t chunk_size() override { return _chunk_len; }
        int64_t num_instruments() override { return 1; }

        PadMode pad_mode() override { return ov_demix::DemixModel::PadMode::Reflect; }

    private:

        ov::InferRequest _forward_ir;

        int64_t _hop_len;
        int64_t _win_len;
        int64_t _chunk_len;

        std::unique_ptr<ov_dsp::Stft> _stft;
        std::vector<std::complex<float>> _spec;   // the spectrogram of the model's output
    };
}
