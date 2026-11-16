cmake_minimum_required(VERSION 3.16)
project(albedo_g4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Geant4 REQUIRED)

file(GLOB sources CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.cc)
add_executable(albedo_g4 albedo_g4.cc ${sources})
target_include_directories(albedo_g4 PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(albedo_g4 PRIVATE ${Geant4_LIBRARIES})
target_compile_options(albedo_g4 PRIVATE -Wall -Wextra)
