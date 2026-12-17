// amperite/tests/program/pretok_tekken_test.cpp - the Tekken split: numbers in groups of three counted from the run's end.
#include "basalt/program/pretok_o200k.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split(const std::string& text) {
    std::vector<size_t> ends;
    basalt::program::tokenizer::pretok_tekken(text.data(), text.size(), ends);
    std::vector<std::string> out;
    size_t b = 0;
    for (size_t e : ends) {
        out.push_back(text.substr(b, e - b));
        b = e;
    }
    return out;
}

int failures = 0;

void expect(const std::string& text, const std::vector<std::string>& want) {
    const auto got = split(text);
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n  got:", text.c_str());
    for (const auto& g : got) std::fprintf(stderr, " [%s]", g.c_str());
    std::fprintf(stderr, "\n");
}

}  // namespace

int main() {
    expect("1", {"1"});
    expect("12", {"12"});
    expect("123", {"123"});
    expect("1234", {"1", "234"});
    expect("12345", {"12", "345"});
    expect("1234567", {"1", "234", "567"});
    expect("a12345 b", {"a", "12", "345", " b"});
    expect("x=1000.50", {"x", "=", "1", "000", ".", "50"});
    expect("it's", {"it", "'s"});
    expect("Hello world", {"Hello", " world"});
    if (failures) return 1;
    std::printf("pretok_tekken_test: ok\n");
    return 0;
}
