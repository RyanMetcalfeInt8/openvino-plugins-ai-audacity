// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <stdexcept>

namespace openvino_audacity
{
class NativeObject
{
 public:
   enum class Kind
   {
      Audio,
      Job
   };

   explicit NativeObject(Kind kind) : mKind(kind) {}

   virtual ~NativeObject() = default;

   Kind kind() const
   {
      return mKind;
   }

 private:
   Kind mKind;
};

template <typename Object> Object &nativeObject(void *value, NativeObject::Kind kind)
{
   if (!value)
   {
      throw std::invalid_argument("Invalid native object");
   }
   auto &object = *static_cast<NativeObject *>(value);
   if (object.kind() != kind)
   {
      throw std::invalid_argument("Unexpected native object type");
   }
   return static_cast<Object &>(object);
}
} // namespace openvino_audacity
