#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

export SCRIPT_HELPERS_DIR="$SCRIPT_PARENT_DIR/win-arm64-test-helpers"

test_vec_all_types() {
    local torch_lib_dir
    torch_lib_dir=$(cd test && python -c "from pathlib import Path; import torch._C; print(Path(torch._C.__file__).parent / 'lib')")
    torch_lib_dir=$(cygpath -u "$torch_lib_dir")
    local package_dir
    package_dir=$(cygpath -u "$PYTORCH_FINAL_PACKAGE_DIR")
    local test_filter
    test_filter='NeonDtypes/*.*:NeonIntegers/*.*:NeonInt64.*:NeonUint8.*:ReciprocalReducedFloat/*.*:Nan/*.OrNanIf:VecConvertTests8Bit/*.ToFloat'
    mkdir -p test/test-reports/vec_test_all_types_DEFAULT
    PATH="$torch_lib_dir:$PATH" "$package_dir/build/bin/vec_test_all_types_DEFAULT.exe" \
        --gtest_filter="$test_filter" \
        --gtest_output=xml:test/test-reports/vec_test_all_types_DEFAULT/results.xml
}

run_tests() {
    if [[ "$TEST_CONFIG" == "openreg" ]]; then
        "$SCRIPT_HELPERS_DIR"/test_openreg.bat
        return
    fi

    test_vec_all_types
    "$SCRIPT_HELPERS_DIR"/test_python_shard.bat
    if [[ $NUM_TEST_SHARDS -eq 1 || "${SHARD_NUMBER}" == 1 ]]; then
        "$SCRIPT_PARENT_DIR"/win-test-helpers/test_libtorch.bat
    fi
    if [[ $NUM_TEST_SHARDS -eq 1 || "${SHARD_NUMBER}" == 2 ]]; then
        "$SCRIPT_PARENT_DIR"/win-test-helpers/test_custom_script_ops.bat
        "$SCRIPT_PARENT_DIR"/win-test-helpers/test_custom_backend.bat
    fi
}

run_tests
echo "TEST PASSED"
