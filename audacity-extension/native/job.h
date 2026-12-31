// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "audio.h"
#include "extension_api.h"
#include "native_object.h"
#include "utils/perf_log.h"

namespace openvino_audacity
{
class Job : public NativeObject
{
 public:
   Job();
   ~Job() override = default;

   virtual void run() = 0;

   // run() with the timing of the model loads that it did (see utils/perf_log.h). What the host calls.
   void runTimed();
   size_t loadCount() const;
   const std::string &loadName(size_t index) const;
   double loadMs(size_t index) const;

   double progress() const;
   void cancel();
   bool cancelled() const;

   size_t outputCount() const;
   const std::shared_ptr<AudioData> &output(size_t index) const;
   const std::string &outputName(size_t index) const;

   size_t textRangeCount() const;
   double textRangeStart(size_t index) const;
   double textRangeEnd(size_t index) const;
   const std::string &textRangeText(size_t index) const;

 protected:
   void setProgress(double value);
   void addOutput(std::string name, std::shared_ptr<AudioData> audio);
   void addTextRange(double start, double end, std::string text);

 private:
   struct Output
   {
      std::string name;
      std::shared_ptr<AudioData> audio;
   };

   struct TextRange
   {
      double start = 0.0;
      double end = 0.0;
      std::string text;
   };

   std::atomic<double> mProgress{0.0};
   std::atomic<bool> mCancelled{false};
   std::vector<Output> mOutputs;
   std::vector<TextRange> mTextRanges;
   std::vector<ov_perf::Event> mLoads;
};

int32_t dispatchJob(std::string_view call, const ext_value *args, uint32_t count, ext_value &result);
} // namespace openvino_audacity
