// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

// Timing of the model loads (reading, reshaping and compiling a model for a device) of the thread that runs an effect, so
// that a run can be split into "loading the models" and "running them": on the NPU, and on the GPU without a compile cache,
// compiling can take much longer than the inference. Hosts that don't care don't have to do anything; the scopes cost a
// clock read each.

#pragma once

#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace ov_perf
{
   struct Event
   {
      std::string name;
      double ms = 0.0;
   };

   namespace detail
   {
      inline std::vector<Event>& Events()
      {
         thread_local std::vector<Event> events;
         return events;
      }
   }

   // Forgets the events of this thread.
   inline void Reset()
   {
      detail::Events().clear();
   }

   // The events of this thread since Reset(), in the order that they ended.
   inline std::vector<Event> Take()
   {
      return std::exchange(detail::Events(), {});
   }

   // Times the model load that is in progress in its scope, and records it when the scope ends (also if it throws).
   class LoadScope
   {
   public:
      explicit LoadScope(std::string name) : _name(std::move(name)), _start(std::chrono::steady_clock::now()) {}
      LoadScope(const LoadScope&) = delete;
      LoadScope& operator=(const LoadScope&) = delete;
      ~LoadScope()
      {
         const auto elapsed = std::chrono::steady_clock::now() - _start;
         detail::Events().push_back({ std::move(_name), std::chrono::duration<double, std::milli>(elapsed).count() });
      }

   private:
      std::string _name;
      std::chrono::steady_clock::time_point _start;
   };
}
