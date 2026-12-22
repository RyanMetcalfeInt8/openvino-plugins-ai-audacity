// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#include "dispatch.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include <openvino/openvino.hpp>

#include "audio.h"
#include "demix_job.h"
#include "job.h"
#include "model_catalog.h"
#include "noise_suppression.h"
#include "super_resolution.h"
#include "text_to_speech.h"
#include "speech_to_text.h"
#include "model_manager.h"

namespace openvino_audacity
{
namespace
{
thread_local std::string returnedString;

const std::vector<std::string> &availableDevices()
{
   static const std::vector<std::string> devices = []
   {
      ov::Core core;
      auto result = core.get_available_devices();
      result.erase(std::remove_if(result.begin(), result.end(),
                                  [](const std::string &device) { return device.find("GNA") != std::string::npos; }),
                   result.end());
      return result;
   }();
   return devices;
}
} // namespace

const ext_value &argument(const ext_value *args, uint32_t count, uint32_t index, uint32_t type)
{
   if (!args || index >= count || args[index].type != type)
   {
      throw std::invalid_argument("Invalid native call arguments");
   }
   return args[index];
}

std::string_view stringArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   const char *value = argument(args, count, index, EXT_VALUE_STRING).as_string;
   if (!value)
   {
      throw std::invalid_argument("Invalid string argument");
   }
   return value;
}

double numberArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   const double value = argument(args, count, index, EXT_VALUE_NUMBER).as_number;
   if (!std::isfinite(value))
   {
      throw std::invalid_argument("Invalid number argument");
   }
   return value;
}

bool boolArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   return argument(args, count, index, EXT_VALUE_BOOL).as_bool;
}

ext_buffer bufferArgument(const ext_value *args, uint32_t count, uint32_t index)
{
   const ext_buffer value = argument(args, count, index, EXT_VALUE_BUFFER).as_buffer;
   if (!value.data && value.size != 0)
   {
      throw std::invalid_argument("Invalid buffer argument");
   }
   return value;
}

void returnNone(ext_value &result)
{
   result = {};
   result.type = EXT_VALUE_NONE;
}

void returnBool(ext_value &result, bool value)
{
   result = {};
   result.type = EXT_VALUE_BOOL;
   result.as_bool = value;
}

void returnNumber(ext_value &result, double value)
{
   result = {};
   result.type = EXT_VALUE_NUMBER;
   result.as_number = value;
}

void returnString(ext_value &result, std::string value)
{
   returnedString = std::move(value);
   result = {};
   result.type = EXT_VALUE_STRING;
   result.as_string = returnedString.c_str();
}

void returnObject(ext_value &result, void *value)
{
   result = {};
   result.type = EXT_VALUE_OBJECT;
   result.as_object = value;
}

int32_t dispatch(std::string_view call, const ext_value *args, uint32_t count, ext_value &result)
{
   if (const int32_t status = dispatchAudio(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchJob(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchNoiseSuppression(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchDemixJob(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchSuperResolution(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchSpeechToText(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchModelManager(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (const int32_t status = dispatchTextToSpeech(call, args, count, result); status != EXT_STATUS_UNKNOWN_CALL)
   {
      return status;
   }
   if (call == "devices.count")
   {
      if (count != 0)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnNumber(result, static_cast<double>(availableDevices().size()));
      return EXT_STATUS_OK;
   }
   if (call == "devices.name")
   {
      if (count != 1)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto index = static_cast<size_t>(numberArgument(args, count, 0));
      if (index >= availableDevices().size())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, availableDevices()[index]);
      return EXT_STATUS_OK;
   }
   if (call == "models.count" || call == "models.token" || call == "models.name")
   {
      if (count < 2)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto models = installedModels(stringArgument(args, count, 0), stringArgument(args, count, 1));
      if (call == "models.count")
      {
         if (count != 2)
         {
            return EXT_STATUS_INVALID_ARGUMENT;
         }
         returnNumber(result, static_cast<double>(models.size()));
         return EXT_STATUS_OK;
      }
      if (count != 3)
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      const auto index = static_cast<size_t>(numberArgument(args, count, 2));
      if (index >= models.size())
      {
         return EXT_STATUS_INVALID_ARGUMENT;
      }
      returnString(result, std::string(call == "models.token" ? models[index].definition->token
                                                              : models[index].definition->name));
      return EXT_STATUS_OK;
   }
   return EXT_STATUS_UNKNOWN_CALL;
}
} // namespace openvino_audacity

EXT_EXPORT int32_t extension_dispatch_v0(const char *call, const ext_value *args, uint32_t arg_count, ext_value *result)
{
   if (!call || !result)
   {
      return EXT_STATUS_INVALID_ARGUMENT;
   }
   try
   {
      *result = {};
      return openvino_audacity::dispatch(call, args, arg_count, *result);
   }
   catch (const std::invalid_argument &error)
   {
      openvino_audacity::returnString(*result, error.what());
      return EXT_STATUS_INVALID_ARGUMENT;
   }
   catch (const std::exception &error)
   {
      openvino_audacity::returnString(*result, error.what());
      return EXT_STATUS_ERROR;
   }
   catch (...)
   {
      openvino_audacity::returnString(*result, "Native OpenVINO operation failed");
      return EXT_STATUS_ERROR;
   }
}
