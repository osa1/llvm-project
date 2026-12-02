// REQUIRES: aarch64-registered-target

// The suffixes that make the names of new values unique (".1" below) must not
// depend on whether the module was just generated or was read from bitcode, so
// that -save-temps, -fembed-bitcode, and running opt and llc on clang's IR give
// the same names as a single clang invocation.

// In one process, and split before the optimizer as -save-temps does.
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=IR
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -emit-llvm-bc \
// RUN:   -disable-llvm-passes %s -o %t.bc
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -emit-llvm -x ir \
// RUN:   %t.bc -o - | FileCheck %s --check-prefix=IR

// In one process, and split before the code generator as -fembed-bitcode does.
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -S %s -o - \
// RUN:   | FileCheck %s --check-prefix=ASM
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -emit-llvm-bc %s \
// RUN:   -o %t.opt.bc
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 -disable-llvm-passes \
// RUN:   -S -x ir %t.opt.bc -o - | FileCheck %s --check-prefix=ASM

// IRGen makes three names unique.
// IR: @.str = private
// IR: @.str.1 = private
// IR: @.str.2 = private
const char *names(int i) {
  if (i == 0)
    return "zero";
  if (i == 1)
    return "one";
  return "many";
}

// The optimizer makes one name unique: two switch lookup tables.
// IR: @switch.table.tables = private
// IR: @switch.table.tables.1 = private
// ASM: .Lswitch.table.tables:
// ASM: .Lswitch.table.tables.1:
int tables(int a, int b) {
  int x, y;
  switch (a) {
  case 0: x = 5; break;
  case 1: x = 9; break;
  case 2: x = 2; break;
  case 3: x = 7; break;
  default: x = 0; break;
  }
  switch (b) {
  case 0: y = 13; break;
  case 1: y = 3; break;
  case 2: y = 21; break;
  case 3: y = 8; break;
  default: y = 1; break;
  }
  return x * y;
}

// The code generator makes one name unique: GlobalMerge merges the globals of
// each section into one.
// ASM: .L_MergedGlobals:
// ASM: .L_MergedGlobals.1:
static int a0 __attribute__((section("sec_a"))) = 1;
static int a1 __attribute__((section("sec_a"))) = 2;
static int b0 __attribute__((section("sec_b"))) = 3;
static int b1 __attribute__((section("sec_b"))) = 4;

void bump(int v) {
  a0 += v;
  a1 -= v;
  b0 += v;
  b1 -= v;
}
