#include "m5/m5_sampler.h"

#include <cstdio>
#include <string>

int main() {
    std::string report;
    const int fails = m5::m5_sampler_selftest(report);
    std::printf("%s", report.c_str());
    std::printf("m5_sampler_selftest failures=%d\n", fails);
    return fails ? 1 : 0;
}
