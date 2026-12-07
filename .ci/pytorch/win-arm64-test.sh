#!/bin/bash
set -ex -o pipefail

SCRIPT_PARENT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
# shellcheck source=./common.sh
source "$SCRIPT_PARENT_DIR/common.sh"

export SCRIPT_HELPERS_DIR="$SCRIPT_PARENT_DIR/win-arm64-test-helpers"

run_tests() {
    if [[ "$TEST_CONFIG" == "openreg" ]]; then
        "$SCRIPT_HELPERS_DIR"/test_openreg.bat
        return
    fi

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
