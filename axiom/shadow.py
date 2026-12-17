"""Read-only observer, intentionally contains no publisher or write method."""

from dataclasses import dataclass

import numpy as np

from .policy import act, load
from .robot import Arm, mj


@dataclass
class Guard:
    n: int
    stop: str = ""
    last: float | None = None

    def check(self, q, v, a, stamp, now):
        if self.stop:
            raise RuntimeError(self.stop)
        if (
            not np.isfinite([stamp, now]).all()
            or not 0 <= now - stamp <= 0.15
            or (self.last is not None and not 0 < stamp - self.last <= 0.15)
        ):
            self.stop = "timeout"
        elif any(
            np.shape(x) != (self.n,) or not np.isfinite(x).all() for x in (q, v, a)
        ):
            self.stop = "invalid"
        elif (
            np.max(abs(np.asarray(v))) > 6
            or np.max(abs(np.asarray(a))) > 1
            or np.max(abs(np.asarray(q))) > 2.75
            or np.max(abs(np.asarray(q) + 0.16 * np.asarray(a))) > 2.75
        ):
            self.stop = "bounds"
        if self.stop:
            raise RuntimeError(self.stop)
        self.last = stamp
        return np.asarray(q) + 0.16 * np.asarray(a)

    def estop(self):
        self.stop = "estop"

    def tick(self, now):
        if self.last is not None and (
            not np.isfinite(now) or not 0 <= now - self.last <= 0.15
        ):
            self.stop = "watchdog"
        return self.stop


class Shadow:
    def __init__(self, n):
        self.env = Arm(n)
        self.env.reset(seed=1000)
        self.model = load()
        self.guard = Guard(n)

    def observe(self, q, v, stamp, now):
        e = self.env
        if len(q) != e.n or len(v) != e.n or not np.isfinite([*q, *v]).all():
            self.guard.stop = "bad encoder"
            raise RuntimeError(self.guard.stop)
        e.d.qpos[:] = q
        e.d.qvel[:] = v
        mj.mj_forward(e.m, e.d)
        a = act(self.model, e.obs())
        target = self.guard.check(q, v, a, stamp, now)
        e.prev = a
        return target


def mock():
    observer = Shadow(3)
    sim = Arm()
    sim.reset(seed=1000)
    for i in range(60):
        q = sim.d.qpos.copy()
        target = observer.observe(q, sim.d.qvel, i * 0.08, i * 0.08 + 0.001)
        _, _, done, end, info = sim.step(np.clip((target - q) / 0.16, -1, 1))
        if done or end:
            break
    return info, observer.guard.tick(i * 0.08 + 0.2)


def ros():
    import rclpy
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = rclpy.create_node("axiom_shadow")
    observer = Shadow(3)

    def now():
        return node.get_clock().now().nanoseconds / 1e9

    def callback(msg):
        if list(msg.name) != ["j0", "j1", "j2"]:
            observer.guard.estop()
            return
        stamp = msg.header.stamp
        try:
            node.get_logger().info(
                str(
                    observer.observe(
                        msg.position,
                        msg.velocity,
                        stamp.sec + stamp.nanosec / 1e9,
                        now(),
                    )
                )
            )
        except RuntimeError as ex:
            node.get_logger().error(str(ex))

    node.create_subscription(JointState, "/joint_states", callback, 10)
    node.create_timer(0.04, lambda: observer.guard.tick(now()))
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    print(mock())
