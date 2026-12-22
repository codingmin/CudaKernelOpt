#include "common/Bench.h"

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"

namespace {

Args Parse(const std::vector<std::string>& tokens) {
  std::vector<char*> argv;
  std::string program = "bench";
  argv.push_back(program.data());
  for (const std::string& token : tokens) {
    argv.push_back(const_cast<char*>(token.data()));
  }
  argv.push_back(nullptr);
  return ParseArgs(static_cast<int>(argv.size()) - 1, argv.data());
}

}

TEST(ParseArgsTest, EmptyCommandLineUsesDefaults) {
  Args args = Parse({});
  EXPECT_EQ(args.kernels, "all");
  EXPECT_TRUE(args.sizes.empty());
  EXPECT_EQ(args.iters, 30);
  EXPECT_EQ(args.warmup, 5);
  EXPECT_FALSE(args.profile);
  EXPECT_FALSE(args.csv);
  EXPECT_TRUE(args.check);
  EXPECT_TRUE(args.opts.empty());
}

TEST(ParseArgsTest, ParsesKernelAndSizeLists) {
  Args args = Parse({"-k", "g0_naive,cublasSgemm", "-s", "1024,4096"});
  EXPECT_EQ(args.kernels, "g0_naive,cublasSgemm");
  ASSERT_EQ(args.sizes.size(), 2u);
  EXPECT_EQ(args.sizes[0], 1024L);
  EXPECT_EQ(args.sizes[1], 4096L);
}

TEST(ParseArgsTest, ParsesNumericAndFlagOptions) {
  Args args = Parse({"--iters", "7", "--warmup", "2", "--profile", "--csv", "--nocheck"});
  EXPECT_EQ(args.iters, 7);
  EXPECT_EQ(args.warmup, 2);
  EXPECT_TRUE(args.profile);
  EXPECT_TRUE(args.csv);
  EXPECT_FALSE(args.check);
}

TEST(ParseArgsTest, CollectsGenericOptionsInOrder) {
  Args args = Parse({"--m", "33", "--rounds", "3", "--mnk", "100"});
  ASSERT_EQ(args.opts.size(), 3u);
  EXPECT_EQ(args.opts[0].first, "--m");
  EXPECT_EQ(args.opts[0].second, "33");
  EXPECT_EQ(args.opts[2].first, "--mnk");
  EXPECT_EQ(OptInt(args, "--m", 0), 33);
  EXPECT_EQ(OptInt(args, "--missing", 9), 9);
  EXPECT_EQ(OptInt(args, "--mnk", 0), 100);
}

TEST(ParseArgsTest, OptionAtEndHasEmptyValue) {
  Args args = Parse({"-k"});
  EXPECT_EQ(args.kernels, "");
  Args generic = Parse({"--m"});
  ASSERT_EQ(generic.opts.size(), 1u);
  EXPECT_EQ(generic.opts[0].second, "");
  EXPECT_EQ(OptInt(generic, "--m", 9), 0);
}

TEST(ParseArgsTest, UnknownPositionalArgThrows) {
  EXPECT_THROW(Parse({"bogus"}), std::invalid_argument);
  EXPECT_THROW(Parse({"--csv", "extra"}), std::invalid_argument);
}

TEST(OptDoubleTest, ReadsValueOrDefault) {
  Args args = Parse({"--x", "2.5"});
  EXPECT_DOUBLE_EQ(OptDouble(args, "--x", 1.0), 2.5);
  EXPECT_DOUBLE_EQ(OptDouble(args, "--y", 1.0), 1.0);
}

TEST(KernelSelectedTest, AllSelectsAnyName) {
  Args args = Parse({"-k", "all"});
  EXPECT_TRUE(KernelSelected(args, "g0_naive"));
  EXPECT_TRUE(KernelSelected(args, ""));
}

TEST(KernelSelectedTest, MatchesExactNameInList) {
  Args args = Parse({"-k", "g0_naive,cublasSgemm"});
  EXPECT_TRUE(KernelSelected(args, "g0_naive"));
  EXPECT_TRUE(KernelSelected(args, "cublasSgemm"));
  EXPECT_FALSE(KernelSelected(args, "g0"));
  EXPECT_FALSE(KernelSelected(args, "cublas"));
}

TEST(KernelSelectedTest, SingleNameAndEmptySelection) {
  EXPECT_TRUE(KernelSelected(Parse({"-k", "g0_naive"}), "g0_naive"));
  EXPECT_FALSE(KernelSelected(Parse({"-k", "g0_naive"}), "cublasSgemm"));
  EXPECT_FALSE(KernelSelected(Parse({"-k", ""}), "g0_naive"));
}

TEST(FillRandomTest, ValuesStayInUnitRange) {
  std::vector<float> values(4096);
  FillRandom(values, 7);
  for (float value : values) {
    EXPECT_GE(value, -1.0f);
    EXPECT_LE(value, 1.0f);
  }
}

TEST(FillRandomTest, SameSeedIsDeterministicAndSeedsDiffer) {
  std::vector<float> first(256);
  std::vector<float> second(256);
  std::vector<float> other(256);
  FillRandom(first, 3);
  FillRandom(second, 3);
  FillRandom(other, 4);
  EXPECT_EQ(first, second);
  EXPECT_NE(first, other);
}

TEST(FillRandomTest, DefaultSeedAndEmptyVector) {
  std::vector<float> a(16);
  std::vector<float> b(16);
  FillRandom(a);
  FillRandom(b, 1);
  EXPECT_EQ(a, b);
  std::vector<float> empty;
  EXPECT_NO_THROW(FillRandom(empty));
  EXPECT_TRUE(empty.empty());
}

TEST(TimeLaunchTest, RejectsInvalidCounts) {
  auto noop = [] {};
  EXPECT_THROW(TimeLaunch(noop, 0, 0), std::invalid_argument);
  EXPECT_THROW(TimeLaunch(noop, -1, 1), std::invalid_argument);
}

TEST_F(GpuTest, TimeLaunchMeasuresNoOpLaunch) {
  int launches = 0;
  auto noop = [&] { ++launches; };
  Timing timing = TimeLaunch(noop, 2, 5);
  EXPECT_EQ(launches, 7);
  EXPECT_GE(timing.med_ms, timing.min_ms);
  EXPECT_GE(timing.mean_ms, 0.0);
}
