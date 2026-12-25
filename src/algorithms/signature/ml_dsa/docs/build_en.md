# Build and Test

English | [简体中文](build.md)

This component builds from its own directory. Host tests do not need an NPU. A device build needs CANN 9.1 and targets `dav-3510`.

Run the commands below from `src/algorithms/signature/ml_dsa`.

## Host Tests

```bash
cmake -S . -B build/host -DCANN_BUILD_DEVICE=OFF -DCANN_BUILD_TESTS=ON
cmake --build build/host -j
ctest --test-dir build/host --output-on-failure
```

## Device Build and Test

Run these commands from the component directory:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cmake -S . -B build/device \
  -DCANN_BUILD_DEVICE=ON \
  -DCANN_BUILD_TESTS=ON \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build build/device -j
ctest --test-dir build/device --output-on-failure
```

Device test binaries:

- `test_ml_dsa_device`: KeyGen, Sign, and Verify functional checks
- `test_ml_dsa_kat`: NIST ACVP vectors for every external pure KeyGen, Sign, and Verify case of this ABI
- `test_ml_dsa_latency`: Verify latency distributions for 44/65/87, covering a valid signature, a modified `c~`, a `z` norm failure, and a hint-count failure
- `ml_dsa_batch_example`: call example
