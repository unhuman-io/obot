add_library(obot_test_main STATIC test_main.cpp)
target_include_directories(obot_test_main SYSTEM PUBLIC ${PROJECT_SOURCE_DIR}/third_party/doctest)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # doctest includes <ciso646>, which libstdc++ flags with a #warning in C++20.
  target_compile_options(obot_test_main PUBLIC -Wno-\#warnings)
endif()

function(obot_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE obot_rt obot_test_main obot_warnings)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

obot_test(test_can)
obot_test(test_ipc)
obot_test(test_drivers)
obot_test(test_setpoint_filter)
obot_test(test_config)
obot_test(test_runtime)
obot_test(test_feetech)

# The shipped robot configuration must load and fit its buses.
add_test(NAME config_obot3_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/obot3.toml)

add_test(NAME config_obot1_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/obot1.toml)

add_test(NAME config_obot1_base_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/obot1_base.toml)
add_test(NAME config_obot1_so101_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/obot1_so101.toml)
add_test(NAME config_tv_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/tv.toml)
add_test(NAME config_bench_wheel_check
         COMMAND obot-rtd --check --config ${PROJECT_SOURCE_DIR}/../config/bench_wheel.toml)

# The whole daemon, two seconds on built-in simulated actuators.
add_test(NAME daemon_sim_smoke
         COMMAND obot-rtd --sim --no-rt --duration 2 --shm-name obot_ctest_smoke
                 --config ${PROJECT_SOURCE_DIR}/../config/obot3.toml)
add_test(NAME daemon_sim_smoke_obot1
         COMMAND obot-rtd --sim --no-rt --duration 2 --shm-name obot_ctest_smoke1
                 --config ${PROJECT_SOURCE_DIR}/../config/obot1.toml)

add_test(NAME daemon_sim_smoke_obot1_so101
         COMMAND obot-rtd --sim --no-rt --duration 2 --shm-name obot_ctest_smoke_so101
                 --config ${PROJECT_SOURCE_DIR}/../config/obot1_so101.toml)

add_executable(test_nav test_nav.cpp)
target_link_libraries(test_nav PRIVATE obot_nav obot_test_main obot_warnings)
add_test(NAME test_nav COMMAND test_nav)
