// Check that -fpass-pipeline= is forwarded to -cc1.

// RUN: %clang -### -c -O3 '-fpass-pipeline=function(sroa),cgscc(inline)' %s 2>&1 | FileCheck %s
// CHECK: "-cc1"
// CHECK-SAME: "-fpass-pipeline=function(sroa),cgscc(inline)"

// The last one wins.
// RUN: %clang -### -c -O3 -fpass-pipeline=function(sroa) -fpass-pipeline=function(gvn) %s 2>&1 | FileCheck %s --check-prefix=LAST
// LAST-NOT: "-fpass-pipeline=function(sroa)"
// LAST: "-fpass-pipeline=function(gvn)"
// LAST-NOT: "-fpass-pipeline=function(sroa)"
