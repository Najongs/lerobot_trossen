import sys
import time

import pygame


def main():
    pygame.init()
    pygame.joystick.init()

    # window for keyboard input
    screen = pygame.display.set_mode((300, 100))
    pygame.display.set_caption("Teleop Test")

    # joystick
    # if pygame.joystick.get_count() == 0:
    #     print("No joystick detected.")
    #     pygame.quit()
    #     sys.exit(1)

    # joy = pygame.joystick.Joystick(0)
    # joy.init()

    joy = None
    if pygame.joystick.get_count() > 0:
        joy = pygame.joystick.Joystick(0)
        joy.init()

        print(f"Name: {joy.get_name()}")
        print(
            f"Axes: {joy.get_numaxes()}\tButtons: {joy.get_numbuttons()}\tHats: {joy.get_numhats()}")
        print("Press Ctrl+C to exit.\n")
    else:
        print("No joystick detected. Keyboard only.")

    print("Focus the pygame window. Press ESC or Ctrl+C to exit.\n")

    try:
        while True:
            # pygame.event.pump()

            # axes = [
            #     f"[{i}]{joy.get_axis(i):+.2f}" for i in range(joy.get_numaxes())]
            # btns = [f"[{i}]{joy.get_button(i)}" for i in range(
            #     joy.get_numbuttons())]
            # hats = [f"[{i}]{joy.get_hat(i)}" for i in range(joy.get_numhats())]

            # print(
            #     f"\rAxes: {' '.join(axes)}  Btns: {' '.join(btns)}  Hats: {' '.join(hats)}", end="", flush=True)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    break

            # keyboard
            arrows = []
            # fmt: off
            if keys[pygame.K_UP]:     arrows.append("UP")
            if keys[pygame.K_DOWN]:   arrows.append("DOWN")
            if keys[pygame.K_LEFT]:   arrows.append("LEFT")
            if keys[pygame.K_RIGHT]:  arrows.append("RIGHT")
            # fmt: on
            key_str = f"Keys: {'+'.join(arrows) if arrows else 'none':>10}"

            # joystick
            joy_str = ""
            if joy:
                axes = [
                    f"[{i}]{joy.get_axis(i):+.2f}" for i in range(joy.get_numaxes())]
                btns = [f"[{i}]{joy.get_button(i)}" for i in range(
                    joy.get_numbuttons())]
                hats = [f"[{i}]{joy.get_hat(i)}" for i in range(
                    joy.get_numhats())]
                joy_str = f" Axes: {' '.join(axes)} Buttons: {' '.join(btns)} Hats: {' '.join(hats)}"

            print(f"\r{key_str}{joy_str}", end="", flush=True)
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nDone.")

    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
