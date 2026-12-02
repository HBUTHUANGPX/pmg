from concurrent.futures import Future
from types import SimpleNamespace

import torch

from motionbricks_rx.locomotion.planner import MotionFrames


class Executor:
    def __init__(self):
        self.jobs = []

    def submit(self, function, *args, **kwargs):
        future = Future()
        self.jobs.append((future, function, args, kwargs))
        return future

    def complete(self):
        future, function, args, kwargs = self.jobs.pop(0)
        future.set_result(function(*args, **kwargs))

    def shutdown(self, **kwargs):
        pass


class Generator:
    fps = 25
    history_frames = 8
    context_frames = 4
    frames = 52
    min_frames = 28
    max_frames = 96
    hold_when_idle = True
    scan_modes = ('full',)
    style_names = ('walk',)

    def __init__(self):
        self.histories = []

    def initial_motion(self):
        root = torch.zeros(8, 5)
        root[:, 3] = 1
        return MotionFrames(root, torch.zeros(8, 34))

    def generate(self, history, command, frames=52, scan_mode='full'):
        self.histories.append(history.copy())
        root = history.root[-1:].repeat(frames+1, 1)
        root[:, 0] += torch.arange(frames+1)
        return SimpleNamespace(frames=MotionFrames(root, history.body[-1:].repeat(frames+1, 1)),
                               root_path=root[:, :3], target_path=root[-4:, :3],
                               scan_points=None, metrics={'generation_s': .01})


def runtime():
    from md_pmg.smart_runtime import SmartRuntime
    generator, executor = Generator(), Executor()
    options = dict(scan_mode='full', replan_frames=4, speed=.3, max_speed=1., boost=1.5,
                   turn_rate=1., heartbeat_timeout=2., input_timeout=.35)
    instance = SmartRuntime(generator, options, executor=executor)
    instance.connect('test')
    instance.receive('test', {'type': 'claim'}, now=0.)
    instance.receive('test', {'type': 'pause', 'paused': False}, now=0.)
    return instance, executor


def test_replanning_reads_played_history_not_unplayed_prediction():
    rt, executor = runtime()
    rt.receive('test', {'type': 'keys', 'keys': ['KeyW']}, now=0.)
    rt.tick(now=.01)
    executor.complete()
    rt.tick(now=.02)
    for index in range(1, 5):
        rt.tick(now=.02+index/25)
    assert len(executor.jobs) == 1
    executor.complete()
    latest = rt.generator.histories[-1].root[:, 0]
    torch.testing.assert_close(latest, torch.tensor([0., 0., 0., 0., 1., 2., 3., 4.]))
    assert rt.current_frame().root[0, 0] == 4
    rt.close()


def test_idle_does_not_infer_and_reset_clears_played_history():
    rt, executor = runtime()
    for index in range(10):
        rt.tick(now=index/25)
    assert not executor.jobs
    rt.history = MotionFrames(torch.ones(8, 5), torch.ones(8, 34))
    rt.receive('test', {'type': 'reset'}, now=.5)
    torch.testing.assert_close(rt.history.root, rt.generator.initial_motion().root)
    rt.close()


def test_held_display_frame_updates_history_without_new_inference():
    rt, executor = runtime()
    root = torch.zeros(8, 5)
    root[:, 0] = torch.arange(8)
    rt.history = MotionFrames(root, torch.zeros(8, 34))
    rt.tick(now=0.)
    rt.tick(now=.4)
    assert not executor.jobs
    torch.testing.assert_close(rt.history.root, rt.initial.root.repeat(8, 1))
    rt.close()


def test_idle_history_keeps_fractional_time_between_irregular_updates():
    rt, executor = runtime()
    rt.history = MotionFrames(torch.ones(8, 5), torch.ones(8, 34))
    for index in range(16):
        rt.tick(now=index*.03)
    assert not executor.jobs
    torch.testing.assert_close(rt.history.root, rt.initial.root.repeat(8, 1))
    rt.close()
