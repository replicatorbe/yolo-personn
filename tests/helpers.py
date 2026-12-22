from yolo_personn.models.domain import Box, Category, Detection


def det(category=Category.PERSON, x=100.0, y=100.0, w=40.0, h=80.0, conf=0.8, label=None):
    return Detection(category, label or str(category), conf, Box(x, y, x + w, y + h))


class FakeTransport:
    def __init__(self):
        self.messages = []

    def start(self): ...

    def stop(self): ...

    def send(self, message):
        self.messages.append(message)

    def on(self, suffix):
        return [m.payload for m in self.messages if m.topic.endswith(suffix)]
