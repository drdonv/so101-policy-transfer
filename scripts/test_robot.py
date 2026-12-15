
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

# Your follower USB port from the traceback
PORT = "/dev/tty.usbmodem5B610370621"

# SO-101 follower gripper
GRIPPER_ID = 6
BAUDRATE = 1_000_000

bus = FeetechMotorsBus(
    port=PORT,
    motors={
        "gripper": Motor(
            GRIPPER_ID,
            "sts3215",
            MotorNormMode.RANGE_0_100,
        )
    },
)


def main():
    print("Connecting to follower controller...")

    # Skip the initial ID-6 check so we can
    # diagnose communication with the servos.
    bus.connect(handshake=False)
    bus.set_baudrate(BAUDRATE)

    print("\nScanning motor IDs 1 through 6...")

    found = {}

    for motor_id in range(1, 7):
        model = bus.ping(motor_id, num_retry=1)

        if model is not None:
            found[motor_id] = model
            print(f"ID {motor_id}: Found model {model}")
        else:
            print(f"ID {motor_id}: No response")

    print("\nDetected motors:", found)

    if GRIPPER_ID not in found:
        print("\nERROR: Gripper ID 6 not detected.")
        print("Check power, cable, or motor ID.")
        print("No movement commands were sent.")
        return

    if found[GRIPPER_ID] != 777:
        print("Unexpected motor model.")
        print("Stopping without moving.")
        return

    print("\nGripper motor detected!")

    start = int(
        bus.read(
            "Present_Position",
            "gripper",
            normalize=False,
            num_retry=2,
        )
    )

    print("Current raw position:", start)

    if not 0 <= start <= 4095:
        print("Unexpected position. Stopping.")
        return

    answer = input(
        "\nRemove gripper load, clear the area, "
        "then type MOVE to test: "
    )

    if answer.strip() != "MOVE":
        print("Movement skipped.")
        return

    # Small movement of 20 encoder counts.
    direction = 1 if start <= 3995 else -1
    target = start + direction * 500

    print("Target raw position:", target)

    try:
        # Prevent a jump to a stale goal.
        bus.write(
            "Goal_Position",
            "gripper",
            start,
            normalize=False,
        )

        bus.enable_torque("gripper")

        bus.write(
            "Goal_Position",
            "gripper",
            target,
            normalize=False,
        )

        time.sleep(0.75)

        end = bus.read(
            "Present_Position",
            "gripper",
            normalize=False,
        )

        print("Final raw position:", end)
        print("Position change:", int(end) - start)

        if abs(int(end) - start) >= 5:
            print("SUCCESS: Gripper motor moved.")
        else:
            print("Motor did not move appreciably.")
            print("Check for an overload or fault.")

    finally:
        try:
            bus.disable_torque("gripper")
        except Exception as exc:
            print("Could not disable torque:", exc)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nTEST FAILED:")
        print(type(exc).__name__, str(exc))
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        print("\nTest finished.")
