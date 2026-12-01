; Check -fpass-pipeline=, which replaces the default optimization pipeline with
; a textual one. Passes whose default-pipeline parameters depend on the
; optimization level, but which a textual pipeline cannot spell, are built for
; the -O level in effect.

; REQUIRES: x86-registered-target

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The textual pipeline replaces the default one.
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -fpass-pipeline='function(instcombine)' \
; RUN:   -fdebug-pass-manager -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=REPLACE
; REPLACE-NOT: Running pass: SROAPass
; REPLACE: Running pass: InstCombinePass
; REPLACE-NOT: Running pass: SROAPass

; Errors in the pipeline are diagnosed.
; RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -fpass-pipeline='function(no-such-pass)' \
; RUN:   -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=ERROR
; ERROR: error: invalid pass pipeline in '-fpass-pipeline=': unknown function pass 'no-such-pass'

; `inline` uses the inline parameters of the default pipeline for the -O level.
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 \
; RUN:   -Rpass=inline -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=INLINE-O3
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -fpass-pipeline='cgscc(inline)' \
; RUN:   -Rpass=inline -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=INLINE-O3
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fpass-pipeline='cgscc(inline)' \
; RUN:   -Rpass=inline -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=INLINE-O2
; INLINE-O3: remark: {{.*}}'callee' inlined into 'caller' with (cost={{.*}}, threshold=375)
; INLINE-O2: remark: {{.*}}'callee' inlined into 'caller' with (cost={{.*}}, threshold=337)

declare void @g(i32)

define void @callee(i32 %x) {
  call void @g(i32 %x)
  ret void
}

define void @caller(i32 %x) {
  call void @callee(i32 %x)
  ret void
}

; `loop-unroll-full` uses the optimization level, so -O3 selects the aggressive
; threshold. It also obeys -fno-unroll-loops, like the default pipeline.
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -fpass-pipeline='function(loop(loop-unroll-full))' \
; RUN:   -mllvm -unroll-threshold-default=0 -mllvm -unroll-threshold-aggressive=1000 \
; RUN:   -Rpass=loop-unroll -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=UNROLL --allow-empty
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -fpass-pipeline='function(loop(loop-unroll-full))' \
; RUN:   -mllvm -unroll-threshold-default=0 -mllvm -unroll-threshold-aggressive=1000 \
; RUN:   -Rpass=loop-unroll -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=NO-UNROLL --allow-empty
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -fno-unroll-loops -fpass-pipeline='function(loop(loop-unroll-full))' \
; RUN:   -mllvm -unroll-threshold-default=0 -mllvm -unroll-threshold-aggressive=1000 \
; RUN:   -Rpass=loop-unroll -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=NO-UNROLL --allow-empty
; UNROLL: remark: {{.*}}completely unrolled loop with 8 iterations
; NO-UNROLL-NOT: remark: completely unrolled

define void @unroll(ptr %p) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gep = getelementptr inbounds i32, ptr %p, i64 %i
  %v = load i32, ptr %gep, align 4
  %mul = mul i32 %v, %v
  store i32 %mul, ptr %gep, align 4
  %i.next = add nuw nsw i64 %i, 1
  %cond = icmp ult i64 %i.next, 8
  br i1 %cond, label %loop, label %exit

exit:
  ret void
}

; `extra-simple-loop-unswitch-passes` contains SimpleLoopUnswitch, which runs
; when IndVarSimplify asks for it. Upstream, the textual form is empty.
; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 \
; RUN:   -fpass-pipeline='function(loop(indvars,extra-simple-loop-unswitch-passes))' \
; RUN:   -fdebug-pass-manager -emit-llvm -o /dev/null -x ir %s 2>&1 | FileCheck %s --check-prefix=UNSWITCH
; UNSWITCH: Running pass: IndVarSimplifyPass on loop %loop in function read_only_loop_with_runtime_check
; UNSWITCH-NEXT: Running analysis: ShouldRunExtraSimpleLoopUnswitch on loop %loop in function read_only_loop_with_runtime_check
; UNSWITCH-NEXT: Running pass: SimpleLoopUnswitchPass on loop %loop in function read_only_loop_with_runtime_check

declare void @llvm.trap()

define i32 @read_only_loop_with_runtime_check(ptr %array, i32 %count, i32 %n) {
entry:
  %cmp.n = icmp eq i32 %n, 0
  br i1 %cmp.n, label %exit, label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %latch ]
  %sum = phi i32 [ 0, %entry ], [ %add, %latch ]
  %cmp.count = icmp uge i32 %i, %count
  br i1 %cmp.count, label %trap, label %latch

trap:
  call void @llvm.trap()
  unreachable

latch:
  %idxprom = zext i32 %i to i64
  %arrayidx = getelementptr inbounds i32, ptr %array, i64 %idxprom
  %v = load i32, ptr %arrayidx, align 4
  %add = add nsw i32 %sum, %v
  %inc = add nuw i32 %i, 1
  %cmp.inc = icmp ult i32 %inc, %n
  br i1 %cmp.inc, label %loop, label %exit.loopexit

exit.loopexit:
  br label %exit

exit:
  %r = phi i32 [ 0, %entry ], [ %add, %exit.loopexit ]
  ret i32 %r
}
