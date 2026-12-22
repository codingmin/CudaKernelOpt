#include "common/DeviceBuffer.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"

TEST_F(GpuTest, DefaultStateIsEmpty) {
  DeviceBuffer buffer;
  EXPECT_EQ(buffer.Get(), nullptr);
  EXPECT_EQ(buffer.Count(), 0u);
  EXPECT_EQ(buffer.Bytes(), 0u);
  EXPECT_TRUE(buffer.Download().empty());
  EXPECT_NO_THROW(buffer.FillNan());
  EXPECT_NO_THROW(buffer.Alloc(0));
  EXPECT_EQ(buffer.Get(), nullptr);
}

TEST_F(GpuTest, AllocSetsPointerCountAndBytes) {
  DeviceBuffer buffer;
  buffer.Alloc(65);
  EXPECT_NE(buffer.Get(), nullptr);
  EXPECT_EQ(buffer.Count(), 65u);
  EXPECT_EQ(buffer.Bytes(), 65u * sizeof(float));
  EXPECT_EQ(DeviceBuffer(7).Count(), 7u);
}

TEST_F(GpuTest, ReallocReplacesContentAndZeroFrees) {
  DeviceBuffer buffer(4);
  buffer.Upload({1.f, 2.f, 3.f, 4.f});
  buffer.Alloc(2);
  EXPECT_EQ(buffer.Count(), 2u);
  EXPECT_NO_THROW(buffer.Upload({5.f, 6.f}));
  buffer.Alloc(0);
  EXPECT_EQ(buffer.Get(), nullptr);
  EXPECT_EQ(buffer.Bytes(), 0u);
}

TEST_F(GpuTest, UploadDownloadRoundTrip) {
  DeviceBuffer buffer(4);
  buffer.Upload({1.f, -2.5f, 3.25f, 0.f});
  EXPECT_EQ(buffer.Download(), std::vector<float>({1.f, -2.5f, 3.25f, 0.f}));
}

TEST_F(GpuTest, UploadRejectsSizeMismatch) {
  DeviceBuffer buffer(2);
  EXPECT_THROW(buffer.Upload({1.f}), std::invalid_argument);
  EXPECT_THROW(buffer.Upload({1.f, 2.f, 3.f}), std::invalid_argument);
}

TEST_F(GpuTest, FillNanWritesNaNToWholeBuffer) {
  DeviceBuffer buffer(1024);
  buffer.FillNan();
  for (float value : buffer.Download()) {
    EXPECT_TRUE(std::isnan(value));
  }
}
