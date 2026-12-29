// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <complex>

#include <demix/demix.h>
#include <dsp/stft.h>

namespace ov_demix
{
    class MDX23C : public DemixModel
    {
    public:

       MDX23C(const std::string& model_dir,
              const std::string& device,
              const std::string& cache_dir = "");

        void run(const float* mix, float* out) override;
        int64_t chunk_size() override { return _chunk_len; }
        int64_t num_instruments() override { return _num_instruments; }

        PadMode pad_mode() override { return ov_demix::DemixModel::PadMode::Reflect; }

    private:

        ov::InferRequest _forward_ir;

        std::unique_ptr<ov_dsp::Stft> _stft;
        std::vector<std::complex<float>> _spec;   // the spectrograms in and out of the model

        int64_t _chunk_len = 523776;
        int64_t _num_instruments = 1;
    };
}
