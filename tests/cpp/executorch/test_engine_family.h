/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <NvInferVersion.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace executorch_test {
#ifdef TRT_MAJOR_RTX
inline constexpr const char* backend_name = "TensorRTRTXBackend";
#else
inline constexpr const char* backend_name = "TensorRTBackend";
#endif
// Runtime tests build real engines with the selected SDK. Match the envelope to
// that family; parser-only tests retain their explicit TR/RX corruption fixtures.
inline std::vector<std::uint8_t> engine_family_blob(std::vector<std::uint8_t> blob) {
#ifdef TRT_MAJOR_RTX
  std::uint32_t metadata_offset, metadata_size, engine_offset;
  std::memcpy(&metadata_offset, blob.data() + 4, sizeof(metadata_offset));
  std::memcpy(&metadata_size, blob.data() + 8, sizeof(metadata_size));
  std::memcpy(&engine_offset, blob.data() + 12, sizeof(engine_offset));
  std::string metadata(reinterpret_cast<const char*>(blob.data() + metadata_offset), metadata_size);
  if (metadata.find("\"engine_family\"") == std::string::npos) {
    metadata.insert(1, "\"engine_family\":\"tensorrt_rtx\",");
  }
  const auto new_metadata_size = static_cast<std::uint32_t>(metadata.size());
  const std::uint32_t new_engine_offset = (metadata_offset + new_metadata_size + 15u) / 16u * 16u;
  std::vector<std::uint8_t> result(new_engine_offset + blob.size() - engine_offset, 0);
  std::memcpy(result.data(), blob.data(), metadata_offset);
  result[0] = 'R';
  result[1] = 'X';
  std::memcpy(result.data() + 8, &new_metadata_size, sizeof(new_metadata_size));
  std::memcpy(result.data() + 12, &new_engine_offset, sizeof(new_engine_offset));
  std::memcpy(result.data() + metadata_offset, metadata.data(), metadata.size());
  std::memcpy(result.data() + new_engine_offset, blob.data() + engine_offset, blob.size() - engine_offset);
  return result;
#else
  return blob;
#endif
}

} // namespace executorch_test
