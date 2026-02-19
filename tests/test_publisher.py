"""Simple ROS2 publisher node to test rclpy via ros-python-wheels."""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TestPublisher(Node):
    def __init__(self):
        super().__init__("test_publisher")
        self.publisher = self.create_publisher(String, "test_topic", 10)
        self.timer = self.create_timer(1.0, self.timer_callback)
        self.count = 0
        self.get_logger().info("Publisher node started")

    def timer_callback(self):
        msg = String()
        msg.data = f"Hello from rclpy #{self.count}"
        self.publisher.publish(msg)
        self.get_logger().info(f"Published: '{msg.data}'")
        self.count += 1


def main():
    rclpy.init()
    node = TestPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
