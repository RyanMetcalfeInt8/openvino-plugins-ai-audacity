// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "job.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dispatch.h"

namespace openvino_audacity
{
namespace
{
Job &jobArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return nativeObject<Job>(argument(args, count, index, EXT_VALUE_OBJECT).as_object, NativeObject::Kind::Job);
}
} // namespace

Job::Job() : NativeObject(Kind::Job) {}

void Job::runTimed()
{
   ov_perf::Reset();
   try
   {
      run();
   }
   catch (...)
   {
      mLoads = ov_perf::Take();
      throw;
   }
   mLoads = ov_perf::Take();
}

size_t Job::loadCount() const
{
   return mLoads.size();
}

const std::string &Job::loadName(size_t index) const
{
   return mLoads.at(index).name;
}

double Job::loadMs(size_t index) const
{
   return mLoads.at(index).ms;
}

double Job::progress() const
{
   return mProgress.load(std::memory_order_relaxed);
}

void Job::cancel()
{
   mCancelled.store(true, std::memory_order_relaxed);
}

bool Job::cancelled() const
{
   return mCancelled.load(std::memory_order_relaxed);
}

size_t Job::outputCount() const
{
   return mOutputs.size();
}

const std::shared_ptr<AudioData> &Job::output(size_t index) const
{
   return mOutputs.at(index).audio;
}

const std::string &Job::outputName(size_t index) const
{
   return mOutputs.at(index).name;
}

size_t Job::textRangeCount() const
{
   return mTextRanges.size();
}

double Job::textRangeStart(size_t index) const
{
   return mTextRanges.at(index).start;
}

double Job::textRangeEnd(size_t index) const
{
   return mTextRanges.at(index).end;
}

const std::string &Job::textRangeText(size_t index) const
{
   return mTextRanges.at(index).text;
}

void Job::setProgress(double value)
{
   mProgress.store(std::clamp(value, 0.0, 1.0), std::memory_order_relaxed);
}

void Job::addOutput(std::string name, std::shared_ptr<AudioData> audio)
{
   if (!audio)
   {
      throw std::invalid_argument("Invalid job output");
   }
   mOutputs.push_back({std::move(name), std::move(audio)});
}

void Job::addTextRange(double start, double end, std::string text)
{
   if (!std::isfinite(start) || !std::isfinite(end) || start < 0.0 || end < start)
   {
      throw std::invalid_argument("Invalid text range");
   }
   mTextRanges.push_back({start, end, std::move(text)});
}

int32_t dispatchJob(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (call == "object.destroy")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      delete static_cast<NativeObject *>(argument(args, count, 0, EXT_VALUE_OBJECT).as_object);
      returnNone(result);
      return EXT_STATUS_OK;
   }
   if (call == "job.run")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      jobArgument(args, count, 0).runTimed();
      returnNone(result);
      return EXT_STATUS_OK;
   }
   if (call == "job.progress")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, jobArgument(args, count, 0).progress());
      return EXT_STATUS_OK;
   }
   if (call == "job.cancel")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      jobArgument(args, count, 0).cancel();
      returnNone(result);
      return EXT_STATUS_OK;
   }
   if (call == "job.outputCount")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, static_cast<double>(jobArgument(args, count, 0).outputCount()));
      return EXT_STATUS_OK;
   }
   if (call == "job.output" || call == "job.outputName")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      auto &job = jobArgument(args, count, 0);
      const auto index = static_cast<size_t>(numberArgument(args, count, 1));
      if (index >= job.outputCount())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      if (call == "job.output")
      {
         returnObject(result, new NativeAudio(job.output(index)));
      }
      else
      {
         returnString(result, job.outputName(index));
      }
      return EXT_STATUS_OK;
   }
   if (call == "job.textRangeCount")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, static_cast<double>(jobArgument(args, count, 0).textRangeCount()));
      return EXT_STATUS_OK;
   }
   if (call == "job.textRangeStart" || call == "job.textRangeEnd" || call == "job.textRangeText")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      auto &job = jobArgument(args, count, 0);
      const auto index = static_cast<size_t>(numberArgument(args, count, 1));
      if (index >= job.textRangeCount())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      if (call == "job.textRangeStart")
      {
         returnNumber(result, job.textRangeStart(index));
      }
      else if (call == "job.textRangeEnd")
      {
         returnNumber(result, job.textRangeEnd(index));
      }
      else
      {
         returnString(result, job.textRangeText(index));
      }
      return EXT_STATUS_OK;
   }
   if (call == "job.loadCount")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, static_cast<double>(jobArgument(args, count, 0).loadCount()));
      return EXT_STATUS_OK;
   }
   if (call == "job.loadName" || call == "job.loadMs")
   {
      if (count != 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      auto &job = jobArgument(args, count, 0);
      const auto index = static_cast<size_t>(numberArgument(args, count, 1));
      if (index >= job.loadCount())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      if (call == "job.loadName")
      {
         returnString(result, job.loadName(index));
      }
      else
      {
         returnNumber(result, job.loadMs(index));
      }
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity
