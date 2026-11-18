//===- ExpandMemIntrinsics.h - Expand memory intrinsics ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass expands memcmp() and bcmp() calls into optimally-sized loads and
// compares for the target.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H
#define LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class ExpandMemIntrinsicsPass
    : public OptionalPassInfoMixin<ExpandMemIntrinsicsPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H
