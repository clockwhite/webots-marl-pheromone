"""E-puck 执行端控制器。

职责非常单一：
  1. 把 8 路距离传感器 ps0..ps7 的原始读数打包成一行文本，发回 Supervisor；
  2. 从自己的接收通道取出 Supervisor 下发的 [左轮, 右轮] 归一化速度并执行。

策略、奖励、训练全部在 supervisor_manager 里完成，这里不做任何决策。
"""

from controller import Robot

NUM_SONAR = 8
MAX_WHEEL_VELOCITY = 7.536  # rad/s，E-puck v2 的电机 maxVelocity


class EpuckController:
    def __init__(self):
        self.robot = Robot()
        self.name = self.robot.getName()
        # 世界里的 DEF 名是 e-puck0..e-puck4，最后一位就是编号
        self.robot_id = int(self.name[-1])
        self.timestep = int(self.robot.getBasicTimeStep())

        # 电机：位置模式改为速度模式
        self.left_motor = self.robot.getDevice("left wheel motor")
        self.right_motor = self.robot.getDevice("right wheel motor")
        for motor in (self.left_motor, self.right_motor):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)

        # 8 路红外距离传感器
        self.sonar = []
        for i in range(NUM_SONAR):
            sensor = self.robot.getDevice(f"ps{i}")
            sensor.enable(self.timestep)
            self.sonar.append(sensor)

        # 通信：通道号直接用机器人编号，避免依赖 world 里是否有显式字段
        self.emitter = self.robot.getDevice("emitter")
        self.receiver = self.robot.getDevice("receiver")
        self.emitter.setChannel(self.robot_id)
        self.receiver.setChannel(self.robot_id)
        self.receiver.enable(self.timestep)

    def apply_action(self, values):
        if len(values) < 2:
            return
        left = max(-1.0, min(1.0, values[0])) * MAX_WHEEL_VELOCITY
        right = max(-1.0, min(1.0, values[1])) * MAX_WHEEL_VELOCITY
        self.left_motor.setVelocity(left)
        self.right_motor.setVelocity(right)

    def send_observations(self):
        message = ",".join(f"{sensor.getValue():.1f}" for sensor in self.sonar)
        self.emitter.send(message.encode("utf-8"))

    def run(self):
        while self.robot.step(self.timestep) != -1:
            # 取最新一帧动作；队列里可能积压多帧，只执行最后一帧
            latest = None
            while self.receiver.getQueueLength() > 0:
                latest = self.receiver.getString()
                self.receiver.nextPacket()
            if latest is not None:
                try:
                    self.apply_action([float(v) for v in latest.split(",")])
                except ValueError:
                    pass
            self.send_observations()


if __name__ == "__main__":
    EpuckController().run()
