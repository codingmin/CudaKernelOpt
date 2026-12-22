#include "common/OpBench.h"

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"

namespace {

class FakeCase {
 public:
  std::vector<OpKernelDef> Kernels() const {
    return {
        {"a", [this] { ++m_launches[0]; }, 1e-5},
        {"b", [this] { ++m_launches[1]; }, 2e-5},
        {"cref", [this] { ++m_launches[2]; }, 0, true},
        {"copy", [this] { ++m_launches[3]; }, 0, true, false},
    };
  }
  void ClearOutput() const { ++m_clears; }
  bool Verify(const char* name, double tol) {
    m_last_name = name;
    m_last_tol = tol;
    return m_verify_ok;
  }
  double RelErr() const { return m_rel_err; }
  std::vector<OpMetric> Metric() const { return {{"GB/s", 1e3}, {"TFLOPS", 2e3}}; }

  mutable int m_clears = 0;
  mutable int m_launches[4] = {};
  bool m_verify_ok = true;
  double m_rel_err = 0.25;
  std::string m_last_name;
  double m_last_tol = 0;
};

Args MakeArgs(const std::string& kernels) {
  Args args;
  args.kernels = kernels;
  args.iters = 2;
  args.warmup = 1;
  return args;
}

std::vector<std::string> Names(const std::vector<const OpKernelDef*>& kernels) {
  std::vector<std::string> names;
  for (const OpKernelDef* def : kernels) {
    names.push_back(def->name);
  }
  return names;
}

}

TEST(OpKernelDefTest, DefaultsToleranceAndFlags) {
  OpKernelDef def{"x", [] {}};
  EXPECT_DOUBLE_EQ(def.tol, 2e-6);
  EXPECT_FALSE(def.is_ref);
  EXPECT_TRUE(def.check);
}

TEST(SelectOpKernelsTest, AllKeepsRegistryOrder) {
  FakeCase op;
  std::vector<OpKernelDef> kernels = op.Kernels();
  EXPECT_EQ(Names(SelectOpKernels(MakeArgs("all"), kernels)),
            std::vector<std::string>({"a", "b", "cref", "copy"}));
}

TEST(SelectOpKernelsTest, SubsetKeepsRegistryOrderAndDropsUnknown) {
  FakeCase op;
  std::vector<OpKernelDef> kernels = op.Kernels();
  EXPECT_EQ(Names(SelectOpKernels(MakeArgs("copy,a,zzz"), kernels)),
            std::vector<std::string>({"a", "copy"}));
}

TEST(SelectOpKernelsTest, EmptySelectionDropsEverything) {
  FakeCase op;
  std::vector<OpKernelDef> kernels = op.Kernels();
  EXPECT_TRUE(SelectOpKernels(MakeArgs(""), kernels).empty());
  EXPECT_TRUE(SelectOpKernels(Args{}, {}).empty());
}

TEST_F(GpuTest, OpBenchVerifyOpKernelsSkipsReferencesAndUncheckedEntries) {
  FakeCase op;
  std::vector<OpKernelDef> kernels = op.Kernels();
  std::vector<const OpKernelDef*> selected = SelectOpKernels(Args{}, kernels);
  std::vector<OpKernelResult> results;
  EXPECT_EQ(VerifyOpKernels(op, selected, results), 0);
  ASSERT_EQ(results.size(), 4u);
  EXPECT_EQ(op.m_clears, 2);
  EXPECT_EQ(op.m_launches[0], 1);
  EXPECT_EQ(op.m_launches[1], 1);
  EXPECT_EQ(op.m_launches[2], 0);
  EXPECT_EQ(op.m_launches[3], 0);
  EXPECT_EQ(op.m_last_name, "b");
  EXPECT_DOUBLE_EQ(op.m_last_tol, 2e-5);
  for (const OpKernelResult& result : results) {
    EXPECT_TRUE(result.ok);
  }
  EXPECT_DOUBLE_EQ(results[0].rel_err, op.m_rel_err);
  EXPECT_DOUBLE_EQ(results[2].rel_err, 0.0);
  EXPECT_DOUBLE_EQ(results[3].rel_err, 0.0);
}

TEST_F(GpuTest, OpBenchVerifyOpKernelsCountsBrokenKernel) {
  FakeCase op;
  op.m_verify_ok = false;
  std::vector<OpKernelDef> kernels = op.Kernels();
  std::vector<const OpKernelDef*> selected = SelectOpKernels(MakeArgs("a"), kernels);
  std::vector<OpKernelResult> results;
  EXPECT_EQ(VerifyOpKernels(op, selected, results), 1);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_FALSE(results[0].ok);
  EXPECT_DOUBLE_EQ(results[0].rel_err, op.m_rel_err);
  EXPECT_EQ(op.m_clears, 1);
}

TEST_F(GpuTest, OpBenchRunOpCaseVerifiesAndBenchesByDefault) {
  FakeCase op;
  Args args = MakeArgs("all");
  EXPECT_EQ(RunOpCase(op, "fake", "shape", args), 0);
  EXPECT_EQ(op.m_clears, 2);
  EXPECT_EQ(op.m_launches[0], 1 + args.warmup + args.iters);
  EXPECT_EQ(op.m_launches[1], 1 + args.warmup + args.iters);
  EXPECT_EQ(op.m_launches[2], args.warmup + args.iters);
  EXPECT_EQ(op.m_launches[3], args.warmup + args.iters);
}

TEST_F(GpuTest, OpBenchRunOpCaseReportsVerifyFailures) {
  FakeCase op;
  op.m_verify_ok = false;
  EXPECT_EQ(RunOpCase(op, "fake", "shape", MakeArgs("a,b")), 2);
}

TEST_F(GpuTest, OpBenchRunOpCaseNoCheckSkipsVerification) {
  FakeCase op;
  Args args = MakeArgs("all");
  args.check = false;
  EXPECT_EQ(RunOpCase(op, "fake", "shape", args), 0);
  EXPECT_EQ(op.m_clears, 0);
  EXPECT_EQ(op.m_launches[0], args.warmup + args.iters);
}

TEST_F(GpuTest, OpBenchRunOpCaseProfileLaunchesEachKernelOnce) {
  FakeCase op;
  Args args = MakeArgs("all");
  args.profile = true;
  EXPECT_EQ(RunOpCase(op, "fake", "shape", args), 0);
  EXPECT_EQ(op.m_clears, 2);
  for (int launches : op.m_launches) {
    EXPECT_EQ(launches, 1);
  }
}

TEST_F(GpuTest, OpBenchRunOpCaseRejectsInvalidIterationCounts) {
  FakeCase op;
  Args zero_iters = MakeArgs("a");
  zero_iters.iters = 0;
  EXPECT_THROW(RunOpCase(op, "fake", "shape", zero_iters), std::invalid_argument);
  Args zero_rounds = MakeArgs("a");
  zero_rounds.opts.emplace_back("--rounds", "0");
  EXPECT_THROW(RunOpCase(op, "fake", "shape", zero_rounds), std::invalid_argument);
}
