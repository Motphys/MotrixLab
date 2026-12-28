# Motrix Deploy Piper

`motrix-deploy-piper` provides the AgileX Piper SocketCAN hardware backend.
It adapts the Piper SDK and CAN transport to MotrixLab's deployment
`RobotInterface`.

## Install

From the workspace root, install the Piper hardware extra:

```bash
uv sync --locked --extra cuda --extra piper
source .venv/bin/activate
```

The `piper` extra installs the pinned `pyAgxArm` revision from GitHub.

## CAN and safety

Identify the adapter for the intended arm with `ip -brief link show type can`.
For an inactive interface named `can0`:

```bash
sudo ip link set can0 up type can bitrate 1000000
ip -details link show can0
```

See the [AgileX CAN setup guide](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/can_user.md)
for multiple adapters.

Before confirming control, clear the workspace, secure the arm as needed for
motor disable, and have an independent emergency stop ready. Setting
`confirm_control` to true authorizes motor enable and motion. Exit cleanup
requests a firmware stop and motor disable. Verify the motor state on the
device before approaching the arm.

## Run

Validate a Piper Reach artifact in simulation first:

```bash
mxlab deploy task=piper-reach/sim artifact=artifacts/piper-reach.deploy
```

Run the same artifact on a Piper arm with:

```bash
mxlab deploy task=piper-reach/hardware artifact=artifacts/piper-reach.deploy \
  runtime.transport.can_name=can0 runtime.confirm_control=true
```

VLA policy clients, camera configuration, and LeRobot protocol handling belong
to the external VLA project that runs the policy. This package only provides
the Piper hardware adapter used by those clients.
