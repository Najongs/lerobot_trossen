"""Simple ROS2 subscriber node to test rclpy via ros-python-wheels."""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TestSubscriber(Node):
    def __init__(self):
        super().__init__("test_subscriber")
        self.subscription = self.create_subscription(
            String, "test_topic", self.listener_callback, 10
        )
        self.get_logger().info("Subscriber node started, waiting for messages...")

    def listener_callback(self, msg: String):
        self.get_logger().info(f"Received: '{msg.data}'")


def main():
    rclpy.init()
    node = TestSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
