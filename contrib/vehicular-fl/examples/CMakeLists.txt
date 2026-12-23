# SPDX-License-Identifier: GPL-2.0-only

if(UNIX)
  set(fl_nr_library)
  if(TARGET nr)
    set(fl_nr_library nr)
  endif()
  build_lib_example(
    NAME vehicular-fl-sim
    SOURCE_FILES
      vehicular-fl-sim.cc
      fl-ipc-backend.cc
      fl-radio.cc
    LIBRARIES_TO_LINK
      ${libapplications}
      ${libflow-monitor}
      ${liblte}
      ${libmobility}
      ${fl_nr_library}
  )
  if(TARGET vehicular-fl-sim AND TARGET nr)
    target_compile_definitions(vehicular-fl-sim PRIVATE NS3_VEHICULAR_FL_NR=1)
  endif()
endif()
