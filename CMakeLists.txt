cmake_minimum_required(VERSION 3.20)
project(elastic_iso_staggered_r4_sdl LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 CACHE STRING "CUDA archs")

add_executable(elastic_iso src/main.cu)

# Avoid GCC AMX headers on some systems
target_compile_options(elastic_iso PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=-mno-amx-tile,-mno-amx-int8,-mno-amx-bf16>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -mno-amx-tile -mno-amx-int8 -mno-amx-bf16>
)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(SDL2 QUIET sdl2)
endif()

if(SDL2_FOUND)
  target_include_directories(elastic_iso PRIVATE ${SDL2_INCLUDE_DIRS})
  target_link_libraries(elastic_iso PRIVATE ${SDL2_LIBRARIES})
else()
  find_package(SDL2 REQUIRED)
  target_include_directories(elastic_iso PRIVATE ${SDL2_INCLUDE_DIRS})
  target_link_libraries(elastic_iso PRIVATE ${SDL2_LIBRARIES})
endif()
