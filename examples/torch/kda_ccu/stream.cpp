// Copyright 2026 Huawei Technologies Co., Ltd
// SPDX-License-Identifier: Apache-2.0
#include <torch_npu/csrc/core/npu/NPUStream.h>
extern "C" void *drained_stream() {
  // Flush the Torch queue before posting the dependent ACL calls.
  return c10_npu::getCurrentNPUStream().stream(true);
}
