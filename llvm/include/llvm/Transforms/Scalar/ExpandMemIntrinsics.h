//===- ExpandMemIntrinsics.h - Expand memory intrinsics ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass expands memcmp() and bcmp() calls into optimally-sized loads and
// compares for the target, and expands memory intrinsics (llvm.memcpy,
// llvm.memmove, llvm.memset, their .inline variants and
// llvm.experimental.memset.pattern) into loops, inline code or library calls.
//
// PreISelIntrinsicLowering uses the same memory intrinsic expansion, limited
// to what instruction selection requires, so that IR which didn't go through
// this pass can still be compiled.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H
#define LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class AssumptionCache;
class Constant;
class GlobalVariable;
class IntrinsicInst;
class ModuleLibcallLoweringInfo;
class TargetTransformInfo;

class ExpandMemIntrinsicsPass
    : public OptionalPassInfoMixin<ExpandMemIntrinsicsPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);
};

/// Which memory intrinsic expansions expandMemIntrinsic performs.
enum class MemIntrinsicExpansion {
  /// Only the expansions instruction selection depends on: of intrinsics that
  /// can't be lowered to a library call, and that instruction selection can't
  /// lower to straight-line code because their length is not constant.
  Required,
  /// All expansions, including the ones done for performance.
  All,
};

/// Expand the memory intrinsic call \p II (llvm.memcpy, llvm.memcpy.inline,
/// llvm.memmove, llvm.memset, llvm.memset.inline or
/// llvm.experimental.memset.pattern) as selected by \p Kind, if needed.
/// Library call availability comes from \p ModuleLibcalls, for the subtarget of
/// \p TTI; nothing is expanded if \p TTI doesn't know the target.
///
/// \p AC, if given, is used to bound the length of variable-length memsets.
/// \p PatternGlobals, if given, caches the globals created for memset_pattern16
/// calls, so that calls with the same pattern can share them.
///
/// \returns true if \p II was expanded and erased.
LLVM_ABI bool expandMemIntrinsic(
    IntrinsicInst &II, MemIntrinsicExpansion Kind,
    const TargetTransformInfo &TTI,
    const ModuleLibcallLoweringInfo &ModuleLibcalls,
    AssumptionCache *AC = nullptr,
    DenseMap<Constant *, GlobalVariable *> *PatternGlobals = nullptr);

} // namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_EXPANDMEMINTRINSICS_H
