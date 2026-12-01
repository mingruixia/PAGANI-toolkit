# pagani_tool(<target> <output name> <unweighted|weighted> <sources...> [DEFS <definitions...>] [LIBS <libs...>])
function(pagani_tool target outname variant)
  cmake_parse_arguments(T "" "ROOT" "SOURCES;DEFS;LIBS" ${ARGN})
  if(NOT T_ROOT)
    set(T_ROOT ${PAGANI_PACKAGE_DIR})
  endif()
  add_executable(${target} ${T_SOURCES})
  target_link_libraries(${target} PRIVATE pagani_metrics pagani_construct ${T_LIBS})
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
  if(variant STREQUAL "weighted")
    target_compile_definitions(${target} PRIVATE PAGANI_WEIGHTED ${T_DEFS})
    set(outdir ${T_ROOT}/exefiles_weighted)
  else()
    target_compile_definitions(${target} PRIVATE ${T_DEFS})
    set(outdir ${T_ROOT}/exefiles)
  endif()
  set_target_properties(${target} PROPERTIES OUTPUT_NAME ${outname}
    RUNTIME_OUTPUT_DIRECTORY ${outdir}
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${outdir}
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${outdir}
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO ${outdir})
  if(WIN32)
    # Variant executables may share a basename, including case-only differences.
    # Give their MSVC import libraries and .exp files unique names to allow parallel linking.
    set_target_properties(${target} PROPERTIES ARCHIVE_OUTPUT_NAME ${target})
  endif()
  if(T_ROOT STREQUAL PAGANI_PACKAGE_DIR)
    if(variant STREQUAL "weighted")
      install(TARGETS ${target} RUNTIME DESTINATION exefiles_weighted)
    else()
      install(TARGETS ${target} RUNTIME DESTINATION exefiles)
    endif()
  endif()
endfunction()
set(PAGANI_APPS_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)

foreach(v unweighted weighted)
  pagani_tool(degree_${v}      Degree             ${v} SOURCES degree.cpp)
  pagani_tool(cp_${v}          Cp                 ${v} SOURCES clustering.cpp)
  pagani_tool(pc_${v}          PC_CPU             ${v} SOURCES participation.cpp)
  pagani_tool(louvain_${v}     Louvain_Modularity ${v} SOURCES modularity.cpp DEFS PAGANI_MODULARITY_TOOL="Louvain_Modularity")
  pagani_tool(smallworld_${v}  SmallWorldProperty ${v} SOURCES smallworld.cpp)
  pagani_tool(convertnii_${v}  ConvertNII         ${v} SOURCES convertnii.cpp)
  pagani_tool(maslov_${v}      Maslov             ${v} SOURCES maslov.cpp)
  pagani_tool(bfslp_${v}       BFS_MulCPU         ${v} SOURCES lp_cpu.cpp)
endforeach()
pagani_tool(newman_cpu_unweighted Newman_Modularity_CPU unweighted SOURCES modularity.cpp
            DEFS PAGANI_NEWMAN PAGANI_MODULARITY_TOOL="Newman_Modularity_CPU")
pagani_tool(newman_cpu_weighted   Newman_Modularity_CPU weighted   SOURCES modularity.cpp
            DEFS PAGANI_NEWMAN PAGANI_MODULARITY_TOOL="Newman_Modularity_CPU")

pagani_tool(local_efficiency LocalEfficiency unweighted SOURCES local_efficiency.cpp)
pagani_tool(local_efficiency_weighted LocalEfficiency weighted SOURCES local_efficiency.cpp)

foreach(v unweighted weighted)
  pagani_tool(assortativity_${v} Assortativity ${v} SOURCES assortativity.cpp)
  pagani_tool(rich_club_${v} RichClub ${v} SOURCES rich_club.cpp)
endforeach()

# The weighted betweenness CPU reference also runs without CUDA.
pagani_tool(cubc_weighted_cpu CUBC weighted SOURCES betweenness.cpp DEFS PAGANI_CPU_BACKEND)

# CPU-backend builds of the construction tools for the test-suite
if(PAGANI_BUILD_TESTS)
  foreach(v unweighted weighted)
    pagani_tool(test_cormat_${v}   CUCorMat   ${v} SOURCES cormat.cpp    DEFS PAGANI_CPU_BACKEND ROOT ${PAGANI_TESTBIN_DIR})
    pagani_tool(test_cormathr_${v} CUCorMatHr ${v} SOURCES cormat_hr.cpp DEFS PAGANI_CPU_BACKEND ROOT ${PAGANI_TESTBIN_DIR})
  endforeach()
  pagani_tool(test_bc CUBC unweighted SOURCES betweenness.cpp DEFS PAGANI_CPU_BACKEND ROOT ${PAGANI_TESTBIN_DIR})
  foreach(v unweighted weighted)
    pagani_tool(test_ec_${v} CUEC ${v} SOURCES eigenvector.cpp DEFS PAGANI_CPU_BACKEND ROOT ${PAGANI_TESTBIN_DIR})
  endforeach()
  pagani_tool(test_kendall CuCorMat-sca-kendall weighted SOURCES cormat_hr.cpp
              DEFS PAGANI_CPU_BACKEND PAGANI_KENDALL ROOT ${PAGANI_TESTBIN_DIR})
endif()
