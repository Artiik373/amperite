// amperite/sm86/kernels/cpu/fitq_avx2_vnni.cpp - fitq_avx2.cpp's rows built for AVX-VNNI: the same integer sums, the
// multiply and add in one instruction.  Only called behind cpu_avxvnni_ok().
#define BASALT_FITQ_VNNI 1
#define BASALT_FITQ_EXPORT(name) name##_vnni
#include "fitq_avx2.cpp"
