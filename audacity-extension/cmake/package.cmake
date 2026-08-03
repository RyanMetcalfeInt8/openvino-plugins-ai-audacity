# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: GPL-3.0-only

file(REMOVE_RECURSE "${STAGE_DIR}")
file(REMOVE "${OUTPUT_FILE}")

execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --config "${CONFIG}" --prefix "${STAGE_DIR}"
    RESULT_VARIABLE install_result)
if(NOT install_result EQUAL 0)
    message(FATAL_ERROR "Could not stage the extension")
endif()

file(GLOB_RECURSE staged_files LIST_DIRECTORIES false "${STAGE_DIR}/*")
foreach(staged_file IN LISTS staged_files)
    if(IS_SYMLINK "${staged_file}")
        file(REAL_PATH "${staged_file}" resolved_file)
        file(REMOVE "${staged_file}")
        file(COPY_FILE "${resolved_file}" "${staged_file}")
    endif()
endforeach()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E tar cf "${OUTPUT_FILE}" --format=zip .
    WORKING_DIRECTORY "${STAGE_DIR}"
    RESULT_VARIABLE archive_result)
if(NOT archive_result EQUAL 0)
    message(FATAL_ERROR "Could not create the extension package")
endif()
