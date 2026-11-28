# Pico deployment and validation

This prototype uses the original Raspberry Pi Pico (RP2040, non-W) and a host PC with microphone. No microphone is attached to the Pico. The committed `cpp_side/model_params.hpp` contains the trained weights and normalization parameters. This guide adds a build configuration for the existing firmware; a full target build and hardware smoke test are still required.

## Build prerequisites

Install the [Pico SDK](https://github.com/raspberrypi/pico-sdk), CMake, a supported build tool such as Ninja, and an ARM embedded toolchain (`arm-none-eabi-gcc`). Follow the SDK's installation instructions and initialize its submodules if using a Git checkout. On Windows, use an environment with these tools on PATH (for example the Pico SDK extension/toolchain environment).

From the repository root, set the SDK path to its actual installation location:

```powershell
$env:PICO_SDK_PATH = "D:\path\to\pico-sdk"
cmake -S . -B build -G Ninja -DPICO_BOARD=pico
cmake --build build
```

Omit `-G Ninja` if using another configured compatible generator. A clean `build` directory is required if switching generators. To avoid a permanent environment variable, pass `-DPICO_SDK_PATH=<actual SDK path>` to CMake instead.

Hold BOOTSEL while connecting the Pico, then copy `build/edge_sound_classifier.uf2` to the RPI-RP2 drive. Reconnect in normal mode. The Pico W needs a different LED driver, so it is intentionally excluded from this build configuration.

## Serial smoke test

With the Python environment activated, list detected ports:

```bash
python -m serial.tools.list_ports
```

Choose the correct port and open a serial terminal at 115200 baud. Send `PING` followed by a newline; expected response is `PONG`. Send `RESET` followed by a newline; expected response is `# FSM reset`. Close the serial terminal before running the live host, since only one application should own the port. Edit `COM_PORT` at the top of `Python_side/simulation_tool/simulation.py` and start it from the root.

## Feature and output contract

- Input: 33 comma-separated decimal floats, newline terminated, in the feature order documented in the README and source.
- Output: `probs: ... | active: ... | top=...` with class labels in header order (`baby`, `doorbell`, `other`, `smoke_alarm`).
- Thresholds (on / off): baby 0.75 / 0.55; doorbell 0.75 / 0.55; smoke_alarm 0.85 / 0.65; other 0.70 / 0.50.
- Activation requires three above-on-threshold messages; a probability below the off threshold resets the corresponding state. In-band values preserve state and the count. The other class is logged but does not activate the LED.

## Known limitations and next validation steps

The parser is a prototype, not a strict validation boundary: it can accept extra trailing fields and does not explicitly reject non-finite floats. The serial timeout clears the LED but does not clear FSM counters, and the RESET command does not immediately write the LED output. The host can process the same overlapping window repeatedly and does not synchronize the shared audio buffer explicitly. These should be addressed before using the system outside demonstrations.

Before claiming hardware reliability, test serial parsing, reconnect/reset behavior, LED transitions, distinct-window handling, and latency under real microphone input. Independently validate on recording-source-disjoint data. Do not use this prototype as a primary or backup life-safety alarm or baby monitor.
