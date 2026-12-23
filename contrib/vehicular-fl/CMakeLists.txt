# SPDX-License-Identifier: GPL-2.0-only

build_lib(
  LIBNAME vehicular-fl
  SOURCE_FILES
    model/fl-application.cc
    model/fl-frame.cc
    model/fl-tcp-stream.cc
  HEADER_FILES
    model/fl-application.h
    model/fl-frame.h
    model/fl-tcp-stream.h
  LIBRARIES_TO_LINK
    ${libinternet}
    ${libpoint-to-point}
  TEST_SOURCES
    test/vehicular-fl-test-suite.cc
)
