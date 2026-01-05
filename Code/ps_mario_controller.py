import pygame

class PSMarioController:
    def __init__(self):
        pygame.init()
        pygame.joystick.init()
        self.joy = None
        self._connect()

    def _connect(self):
        if pygame.joystick.get_count() == 0:
            self.joy = None
            return
        self.joy = pygame.joystick.Joystick(0)
        self.joy.init()
        print(f"Connected controller: {self.joy.get_name()}")

    def _check_connection(self):
        pygame.event.pump()

        if pygame.joystick.get_count() == 0:
            if self.joy is not None:
                print("Controller disconnected")
            self.joy = None
            return False

        if self.joy is None or not self.joy.get_init():
            try:
                self._connect()
            except pygame.error:
                self.joy = None
                return False

        return True

    def get_action(self):
        if not self._check_connection():
            return 0  # NOOP

        try:
            pygame.event.pump()

            x = self.joy.get_axis(0)   # left stick x
            jump = self.joy.get_button(0)     # X
            run  = self.joy.get_axis(5)     # R1
            down = self.joy.get_axis(1) > 0.5
            up   = self.joy.get_axis(1) < -0.5
            cheat_button_1 = self.joy.get_button(4)
            cheat_button_2 = self.joy.get_button(6)
            cheat_button_3 = self.joy.get_button(10)

            if (x > 0.5) and jump and (run > 0.5):
                return 4
            elif x > 0.5 and jump:
                return 2
            elif (x > 0.5) and (run > 0.5):
                return 3
            elif x > 0.5:
                return 1
            elif (x < -0.5) and jump and (run > 0.5):
                return 9
            elif x < -0.5 and jump:
                return 7
            elif (x < -0.5) and (run > 0.5):
                return 8
            elif x < -0.5:
                return 6
            elif jump:
                return 5
            elif down:
                return 10
            elif up:
                return 11
            elif cheat_button_1 and cheat_button_2 and cheat_button_3:
                return 998
            else:
                return 0

        except pygame.error:
            print("Controller read failed — reconnecting")
            self.joy = None
            return 0
