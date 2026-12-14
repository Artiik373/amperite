// amperite/sm86/kernels/cpu/fitq1_avx2_vnni.cpp - fitq1_avx2.cpp built for AVX-VNNI: the same integer sums, four u8 x s8
// products in one instruction.  Only called behind cpu_avxvnni_ok().
#define BASALT_FITQ_VNNI 1
#define BASALT_FITQ_EXPORT(name) name##_vnni
#include "fitq1_avx2.cpp"
